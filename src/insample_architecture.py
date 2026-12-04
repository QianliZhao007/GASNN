"""Training and validation of shared score-network architectures.

The GAS state is log variance and the innovation score convention is
``psi(z) = -d log p(z) / dz``.  Consequently the unscaled state score is
``0.5 * (z * psi(z) - 1)``.  Neural densities are identified to mean zero and
unit variance inside :class:`src.joint_gas_nn.JointGasNN`.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import Tensor

from .gas import GasFitResult, GasModel, NeuralInnovation
from .joint_gas_nn import (
    JointGasNN,
    JointGasNNConfig,
    density_diagnostics_as_floats,
)
from .score_nn import (
    NegativeLogDensityDerivativeNN,
    ScoreNetworkConfig,
    boundary_penalized_score_matching_loss,
    evaluate_boundary_diagnostics,
)


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ArchitectureSpec:
    """One of the five admissible equal-width tanh MLP architectures."""

    key: str
    label: str
    hidden_size: int
    hidden_layers: int
    order: int

    @property
    def network_config(self) -> ScoreNetworkConfig:
        return ScoreNetworkConfig(
            hidden_size=self.hidden_size,
            hidden_layers=self.hidden_layers,
            odd_symmetry=False,
        )

    @property
    def hidden_widths(self) -> tuple[int, ...]:
        return (self.hidden_size,) * self.hidden_layers

    @property
    def depth(self) -> int:
        return self.hidden_layers


ARCHITECTURE_SPECS = (
    ArchitectureSpec("A1", "1-8-1", 8, 1, 1),
    ArchitectureSpec("A2", "1-16-1", 16, 1, 2),
    ArchitectureSpec("A3", "1-8-8-1", 8, 2, 3),
    ArchitectureSpec("A4", "1-16-16-1", 16, 2, 4),
    ArchitectureSpec("A5", "1-32-32-1", 32, 2, 5),
)
_ARCHITECTURES_BY_KEY = {spec.key: spec for spec in ARCHITECTURE_SPECS}
_ARCHITECTURES_BY_LABEL = {spec.label: spec for spec in ARCHITECTURE_SPECS}


def architecture_spec(value: str | ArchitectureSpec) -> ArchitectureSpec:
    """Resolve an architecture by its stable key or displayed layer label."""

    if isinstance(value, ArchitectureSpec):
        return value
    normalized = value.upper() if value.upper() in _ARCHITECTURES_BY_KEY else value

    try:
        return _ARCHITECTURES_BY_KEY[normalized]
    except KeyError:
        try:
            return _ARCHITECTURES_BY_LABEL[value]
        except KeyError as error:
            allowed = [spec.key for spec in ARCHITECTURE_SPECS]
            raise ValueError(f"unknown architecture {value!r}; expected one of {allowed}") from error


@dataclass(frozen=True)
class InSampleArchitectureConfig:
    """Fixed estimation protocol plus configurable validation budgets.

    The floors and bounds are numerical devices inherited from the current
    differentiable likelihood.  A checkpoint is valid only when none of their
    safeguard counters is hit.  Predictive validation uses the same maximum, interval,
    material-improvement tolerance, and patience for both training methods.
    The convergence fields apply only to training diagnostics.
    """

    learning_rate: float = 0.001
    nn_weight_decay: float = 0.0001
    gas_weight_decay: float = 0.0
    seed: int = 1234
    boundary: float = 40.0
    boundary_threshold: float = 0.01
    boundary_penalty_weight: float = 0.1
    integration_points: int = 40_001
    two_step_max_epochs: int = 1_000
    two_step_validation_every: int = 10
    # ``two_step_patience`` is measured in valid validation checks, not epochs.
    # ``two_step_min_improvement`` is a directional relative improvement in
    # validation mean NLL.
    two_step_patience: int = 10
    two_step_min_improvement: float = 1e-4
    one_step_max_epochs: int = 1_000
    one_step_validation_every: int = 10
    one_step_patience: int = 10
    one_step_min_improvement: float = 1e-4
    architecture_tie_tolerance: float = 1e-4
    final_two_step_epochs: int = 1_000
    final_one_step_epochs: int = 1_000
    convergence_check_every: int = 10
    convergence_relative_nll_tolerance: float = 1e-5
    convergence_consecutive_checks: int = 3
    joint_dtype: str = "float64"
    tail_rate_floor: float = 1e-8
    raw_variance_floor: float = 1e-12
    variance_floor: float = 1e-8
    variance_ceiling: float = 1e8
    # Numerical audit tolerance for quadrature-based mass, mean, and variance
    # checks of the identified density.  This is not a model component.
    identified_density_tolerance: float = 1e-5

    def __post_init__(self) -> None:
        if self.learning_rate <= 0 or not math.isfinite(self.learning_rate):
            raise ValueError("learning_rate must be positive and finite")
        if self.nn_weight_decay < 0 or not math.isfinite(self.nn_weight_decay):
            raise ValueError("nn_weight_decay must be nonnegative and finite")
        if self.gas_weight_decay != 0:
            raise ValueError("the empirical protocol requires zero GAS weight decay")
        if self.boundary <= 0 or not math.isfinite(self.boundary):
            raise ValueError("boundary must be positive and finite")
        if self.boundary_threshold <= 0 or not math.isfinite(
            self.boundary_threshold
        ):
            raise ValueError("boundary_threshold must be positive and finite")
        if self.boundary_penalty_weight <= 0 or not math.isfinite(
            self.boundary_penalty_weight
        ):
            raise ValueError("boundary_penalty_weight must be positive and finite")
        if self.integration_points < 1_001 or self.integration_points % 2 == 0:
            raise ValueError("integration_points must be an odd integer >= 1001")
        if min(
            self.two_step_max_epochs,
            self.two_step_validation_every,
            self.one_step_max_epochs,
            self.one_step_validation_every,
            self.final_two_step_epochs,
            self.final_one_step_epochs,
            self.convergence_check_every,
            self.convergence_consecutive_checks,
        ) < 1:
            raise ValueError("epoch and convergence counts must be positive")
        if (
            self.two_step_patience < 0
            or not math.isfinite(self.two_step_min_improvement)
            or not 0 <= self.two_step_min_improvement < 1
        ):
            raise ValueError(
                "two-step patience must be nonnegative and relative improvement "
                "must be finite in [0, 1)"
            )
        if (
            self.one_step_patience < 0
            or not math.isfinite(self.one_step_min_improvement)
            or not 0 <= self.one_step_min_improvement < 1
        ):
            raise ValueError(
                "one-step patience must be nonnegative and relative improvement "
                "must be finite in [0, 1)"
            )
        if (
            self.two_step_max_epochs != self.one_step_max_epochs
            or self.two_step_validation_every != self.one_step_validation_every
            or self.two_step_patience != self.one_step_patience
            or self.two_step_min_improvement != self.one_step_min_improvement
        ):
            raise ValueError(
                "predictive validation requires identical two-step and "
                "one-step maximum, interval, patience, and relative min-delta"
            )
        if (
            not math.isfinite(self.architecture_tie_tolerance)
            or self.architecture_tie_tolerance != 1e-4
        ):
            raise ValueError(
                "the predictive-validation architecture tie tolerance must be 1e-4"
            )
        if self.convergence_relative_nll_tolerance <= 0 or not math.isfinite(
            self.convergence_relative_nll_tolerance
        ):
            raise ValueError("convergence tolerance must be positive and finite")
        if self.joint_dtype not in {"float32", "float64"}:
            raise ValueError("joint_dtype must be float32 or float64")
        if not 0 < self.tail_rate_floor < self.boundary_threshold:
            raise ValueError("tail_rate_floor must lie below boundary_threshold")
        if self.raw_variance_floor <= 0:
            raise ValueError("raw_variance_floor must be positive")
        if not 0 < self.variance_floor < self.variance_ceiling:
            raise ValueError("variance bounds must satisfy 0 < floor < ceiling")
        if (
            not math.isfinite(self.identified_density_tolerance)
            or self.identified_density_tolerance <= 0
        ):
            raise ValueError("identified_density_tolerance must be positive and finite")

    @property
    def torch_joint_dtype(self) -> torch.dtype:
        return torch.float64 if self.joint_dtype == "float64" else torch.float32

    @property
    def two_step_patience_valid_checks(self) -> int:
        """Number of valid validation checks tolerated without improvement."""

        return self.two_step_patience

    @property
    def two_step_relative_min_delta(self) -> float:
        """Directional relative validation-NLL improvement threshold."""

        return self.two_step_min_improvement

    @property
    def two_step_nominal_patience_epochs(self) -> int:
        """Nominal patience horizon when every scheduled checkpoint is valid."""

        return self.two_step_patience * self.two_step_validation_every

    @property
    def predictive_validation_every(self) -> int:
        return self.two_step_validation_every

    @property
    def predictive_validation_patience(self) -> int:
        return self.two_step_patience

    @property
    def predictive_validation_relative_min_delta(self) -> float:
        return self.two_step_min_improvement

    @property
    def predictive_validation_nominal_patience_epochs(self) -> int:
        return self.predictive_validation_patience * self.predictive_validation_every

    @property
    def joint_config(self) -> JointGasNNConfig:
        return JointGasNNConfig(
            boundary=self.boundary,
            integration_points=self.integration_points,
            boundary_threshold=self.boundary_threshold,
            boundary_penalty_weight=self.boundary_penalty_weight,
            tail_rate_floor=self.tail_rate_floor,
            raw_variance_floor=self.raw_variance_floor,
            variance_floor=self.variance_floor,
            variance_ceiling=self.variance_ceiling,
        )


@dataclass
class TwoStepSelectionResult:
    spec: ArchitectureSpec
    model: NegativeLogDensityDerivativeNN
    selected_state: dict[str, Tensor]
    selected_epoch: int
    best_validation_raw_density_mean_nll: float
    selected_record: dict[str, Any]
    history: list[dict[str, Any]]
    training_seconds: float
    initialization_checksum: str
    termination_epoch: int | None = None
    termination_reason: str = "maximum_epochs"
    early_stopping_triggered: bool = False
    stopped_early: bool = False
    final_valid_checks_without_improvement: int = 0
    patience_reference_nll: float | None = None


@dataclass
class TwoStepRefitResult:
    spec: ArchitectureSpec
    model: NegativeLogDensityDerivativeNN
    epochs: int
    final_record: dict[str, Any]
    training_seconds: float
    initialization_checksum: str


@dataclass(frozen=True)
class WarmStartAudit:
    architecture: str
    same_architecture: bool
    shape_match: bool
    values_match: bool
    source_state_checksum: str
    joint_state_checksum: str
    maximum_absolute_score_parameter_difference: float
    gas_parameters_match: bool
    maximum_absolute_gas_parameter_difference: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def valid(self) -> bool:
        return bool(
            self.same_architecture
            and self.shape_match
            and self.values_match
            and self.gas_parameters_match
        )

    # Concise aliases retained for callers that display the audit directly.
    @property
    def source_checksum(self) -> str:
        return self.source_state_checksum

    @property
    def joint_checksum(self) -> str:
        return self.joint_state_checksum

    @property
    def maximum_score_absolute_difference(self) -> float:
        return self.maximum_absolute_score_parameter_difference

    @property
    def maximum_gas_absolute_difference(self) -> float:
        return self.maximum_absolute_gas_parameter_difference


@dataclass
class OneStepConvergenceResult:
    spec: ArchitectureSpec
    model: JointGasNN
    final_epoch: int
    convergence_reached: bool
    final_record: dict[str, Any]
    history: list[dict[str, Any]]
    runtime_seconds: float


@dataclass
class TwoStepPredictiveSelectionResult:
    """Strict-best two-step checkpoint under full GAS predictive validation."""

    spec: ArchitectureSpec
    model: NegativeLogDensityDerivativeNN
    gas_fit: GasFitResult
    selected_state: dict[str, Tensor]
    selected_epoch: int
    best_validation_predictive_total_nll: float
    best_validation_predictive_mean_nll: float
    selected_record: dict[str, Any]
    history: list[dict[str, Any]]
    nn_training_seconds: float
    checkpoint_gas_fitting_seconds: float
    checkpoint_validation_seconds: float
    runtime_seconds: float
    initialization_checksum: str
    termination_epoch: int
    termination_reason: str
    early_stopping_triggered: bool
    stopped_early: bool
    final_no_material_improvement_count: int
    patience_reference_nll: float | None


@dataclass
class OneStepPredictiveSelectionResult:
    """Strict-best one-step checkpoint under full GAS predictive validation."""

    spec: ArchitectureSpec
    model: JointGasNN
    selected_state: dict[str, Tensor]
    selected_epoch: int
    best_validation_predictive_total_nll: float
    best_validation_predictive_mean_nll: float
    selected_record: dict[str, Any]
    history: list[dict[str, Any]]
    optimization_seconds: float
    checkpoint_validation_seconds: float
    runtime_seconds: float
    termination_epoch: int
    termination_reason: str
    early_stopping_triggered: bool
    stopped_early: bool
    final_no_material_improvement_count: int
    patience_reference_nll: float | None


@dataclass(frozen=True)
class FrozenValidationResult:
    training_total_nll: float
    training_mean_nll: float
    validation_total_nll: float
    validation_mean_nll: float
    training_variance_bound_hit_count: int
    validation_variance_bound_hit_count: int
    path_finite: bool
    density_valid: bool


@dataclass(frozen=True)
class SharedArchitectureSelection:
    selected_architecture: str
    selected_architecture_id: str
    parameter_count: int
    selected_shared_validation_score: float
    best_two_step_architecture: str
    best_one_step_architecture: str
    method_specific_best_architectures_differ: bool
    tied_architectures: tuple[str, ...]
    tie_tolerance: float
    selected_spec: ArchitectureSpec
    best_two_step_spec: ArchitectureSpec
    best_one_step_spec: ArchitectureSpec
    rows: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConvergenceObservation:
    relative_nll_change: float
    convergence_pass: bool
    consecutive_pass_count: int
    convergence_reached: bool


@dataclass(frozen=True)
class TwoStepEarlyStoppingObservation:
    """Auditable state from one scheduled two-step validation check."""

    valid_validation_check: bool
    valid_validation_check_count: int
    relative_improvement_from_patience_reference: float
    material_validation_improvement: bool
    valid_checks_without_improvement: int
    patience_reference_nll: float | None
    early_stopping_triggered: bool


@dataclass(frozen=True)
class PredictiveValidationObservation:
    """State from one valid-or-invalid predictive validation checkpoint."""

    valid_validation_check: bool
    valid_validation_check_count: int
    relative_material_improvement: float
    material_improvement: bool
    no_material_improvement_count: int
    patience_reference_nll: float | None
    early_stopping_triggered: bool


class TwoStepEarlyStoppingTracker:
    """Track relative validation improvement over density-valid checks only.

    The patience reference moves only after a directional relative reduction
    greater than ``relative_min_delta``.  A strict best checkpoint is tracked
    separately by :func:`select_two_step_architecture`, so small improvements
    that do not reset patience remain eligible for final restoration.
    """

    def __init__(
        self,
        *,
        relative_min_delta: float,
        patience_valid_checks: int,
    ) -> None:
        if not math.isfinite(relative_min_delta) or not 0 <= relative_min_delta < 1:
            raise ValueError("relative_min_delta must be finite and lie in [0, 1)")
        if patience_valid_checks < 0:
            raise ValueError("patience_valid_checks must be nonnegative")
        self.relative_min_delta = float(relative_min_delta)
        self.patience_valid_checks = int(patience_valid_checks)
        self.patience_reference_nll: float | None = None
        self.valid_checks_without_improvement = 0
        self.valid_validation_check_count = 0

    def observe(
        self,
        mean_nll: float,
        *,
        valid: bool,
    ) -> TwoStepEarlyStoppingObservation:
        nll = float(mean_nll)
        if valid and not math.isfinite(nll):
            raise ValueError("a valid validation checkpoint must have finite mean NLL")

        relative_improvement = math.nan
        material_improvement = False
        if valid:
            self.valid_validation_check_count += 1
            if self.patience_reference_nll is None:
                self.patience_reference_nll = nll
                self.valid_checks_without_improvement = 0
                material_improvement = True
            else:
                relative_improvement = (
                    self.patience_reference_nll - nll
                ) / max(abs(self.patience_reference_nll), 1.0)
                material_improvement = bool(
                    relative_improvement > self.relative_min_delta
                )
                if material_improvement:
                    self.patience_reference_nll = nll
                    self.valid_checks_without_improvement = 0
                else:
                    self.valid_checks_without_improvement += 1

        triggered = bool(
            self.patience_valid_checks > 0
            and self.valid_checks_without_improvement
            >= self.patience_valid_checks
        )
        return TwoStepEarlyStoppingObservation(
            valid_validation_check=bool(valid),
            valid_validation_check_count=self.valid_validation_check_count,
            relative_improvement_from_patience_reference=relative_improvement,
            material_validation_improvement=material_improvement,
            valid_checks_without_improvement=self.valid_checks_without_improvement,
            patience_reference_nll=self.patience_reference_nll,
            early_stopping_triggered=triggered,
        )


class PredictiveValidationTracker:
    """Patience tracker for two-step and one-step predictive NLL.

    Strict-best checkpoint selection is intentionally external to this class.
    The material-improvement reference moves only after a directional relative
    improvement strictly greater than the configured tolerance.  Invalid
    checkpoints leave every counter and reference unchanged.
    """

    def __init__(
        self,
        *,
        relative_min_delta: float = 1e-4,
        patience_valid_checks: int = 10,
    ) -> None:
        self._tracker = TwoStepEarlyStoppingTracker(
            relative_min_delta=relative_min_delta,
            patience_valid_checks=patience_valid_checks,
        )

    @property
    def patience_reference_nll(self) -> float | None:
        return self._tracker.patience_reference_nll

    @property
    def no_material_improvement_count(self) -> int:
        return self._tracker.valid_checks_without_improvement

    @property
    def valid_validation_check_count(self) -> int:
        return self._tracker.valid_validation_check_count

    def observe(
        self,
        mean_nll: float,
        *,
        valid: bool,
    ) -> PredictiveValidationObservation:
        observation = self._tracker.observe(mean_nll, valid=valid)
        return PredictiveValidationObservation(
            valid_validation_check=observation.valid_validation_check,
            valid_validation_check_count=observation.valid_validation_check_count,
            relative_material_improvement=(
                observation.relative_improvement_from_patience_reference
            ),
            material_improvement=observation.material_validation_improvement,
            no_material_improvement_count=(
                observation.valid_checks_without_improvement
            ),
            patience_reference_nll=observation.patience_reference_nll,
            early_stopping_triggered=observation.early_stopping_triggered,
        )


class ConvergenceTracker:
    """Track consecutive relative NLL changes without a minimum epoch."""

    def __init__(
        self,
        tolerance: float,
        consecutive_checks: int | None = None,
        *,
        required_consecutive_checks: int | None = None,
    ) -> None:
        if consecutive_checks is None:
            consecutive_checks = required_consecutive_checks
        elif (
            required_consecutive_checks is not None
            and consecutive_checks != required_consecutive_checks
        ):
            raise ValueError("conflicting consecutive-check requirements")
        if tolerance <= 0 or not math.isfinite(tolerance):
            raise ValueError("tolerance must be positive and finite")
        if consecutive_checks is None or consecutive_checks < 1:
            raise ValueError("consecutive_checks must be positive")
        self.tolerance = float(tolerance)
        self.required_consecutive_checks = int(consecutive_checks)
        self.previous_nll: float | None = None
        self.consecutive_pass_count = 0

    def observe(self, mean_nll: float, *, valid: bool) -> ConvergenceObservation:
        relative_change = (
            math.nan
            if self.previous_nll is None
            else relative_nll_change(mean_nll, self.previous_nll)
        )
        passed = bool(
            valid
            and math.isfinite(relative_change)
            and relative_change < self.tolerance
        )
        self.consecutive_pass_count = (
            self.consecutive_pass_count + 1 if passed else 0
        )
        self.previous_nll = float(mean_nll)
        return ConvergenceObservation(
            relative_nll_change=relative_change,
            convergence_pass=passed,
            consecutive_pass_count=self.consecutive_pass_count,
            convergence_reached=(
                self.consecutive_pass_count >= self.required_consecutive_checks
            ),
        )


def relative_nll_change(current: float, previous: float | None) -> float:
    """Return the scale-stabilized checkpoint-to-checkpoint NLL change."""

    if previous is None:
        return math.nan
    current_value = float(current)
    previous_value = float(previous)
    if not math.isfinite(current_value) or not math.isfinite(previous_value):
        return math.inf
    return abs(current_value - previous_value) / max(abs(previous_value), 1.0)


def seed_torch(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def nn_parameter_count(model: torch.nn.Module) -> int:
    return int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )


def architecture_parameter_count(
    value: str | ArchitectureSpec,
) -> int:
    """Instantiate and count an architecture without advancing torch RNG state."""

    spec = architecture_spec(value)
    cpu_state = torch.random.get_rng_state().clone()
    cuda_states = (
        [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else None
    )
    try:
        model = NegativeLogDensityDerivativeNN(spec.network_config)
        return nn_parameter_count(model)
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def copy_state_dict(module: torch.nn.Module) -> dict[str, Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


def state_checksum(module: torch.nn.Module) -> str:
    """Hash state values after dtype-neutral float64 normalization.

    This lets an exact float32 two-step state compare equal to its lossless
    float64 warm-start copy while still including every name and shape.
    """

    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        normalized = value.detach().cpu().contiguous()
        if torch.is_floating_point(normalized):
            normalized = normalized.to(torch.float64)
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(normalized.shape)).encode("utf-8"))
        digest.update(normalized.numpy().tobytes())
    return digest.hexdigest()


def _l2_penalty(model: JointGasNN | NegativeLogDensityDerivativeNN, weight: float) -> float:
    score_model = model.score_model if isinstance(model, JointGasNN) else model
    squared = sum(
        float(parameter.detach().double().square().sum().cpu())
        for parameter in score_model.parameters()
    )
    return 0.5 * float(weight) * squared


def _raw_density_evaluation(
    model: NegativeLogDensityDerivativeNN,
    values: FloatArray,
    *,
    config: InSampleArchitectureConfig,
) -> dict[str, Any]:
    boundary = evaluate_boundary_diagnostics(
        model,
        boundary=config.boundary,
        threshold=config.boundary_threshold,
    )
    record: dict[str, Any] = {
        "psi_left": boundary.psi_left,
        "psi_right": boundary.psi_right,
        "penalty_left": boundary.penalty_left,
        "penalty_right": boundary.penalty_right,
        "unweighted_boundary_penalty": boundary.penalty_total_unweighted,
        "weighted_boundary_penalty": (
            config.boundary_penalty_weight * boundary.penalty_total_unweighted
        ),
        "boundary_valid": boundary.boundary_valid,
        "raw_C": math.nan,
        "raw_log_C": math.nan,
        "raw_m": math.nan,
        "raw_a2": math.nan,
        "raw_a": math.nan,
        "validation_raw_density_mean_nll": math.inf,
    }
    try:
        innovation = NeuralInnovation(
            model,
            integration_limit=config.boundary,
            integration_points=config.integration_points,
            standardize=False,
        )
        loglikelihood = np.fromiter(
            (innovation.logpdf_scalar(float(value)) for value in values),
            dtype=np.float64,
            count=len(values),
        )
        mean_nll = -float(np.mean(loglikelihood))
        record.update(
            {
                "raw_C": innovation.normalizer,
                "raw_log_C": innovation.log_normalizer,
                "raw_m": innovation.raw_mean,
                "raw_a2": innovation.raw_variance,
                "raw_a": innovation.raw_standard_deviation,
                "validation_raw_density_mean_nll": mean_nll,
            }
        )
    except (FloatingPointError, OverflowError, ValueError):
        pass
    record["density_valid"] = bool(
        record["boundary_valid"]
        and math.isfinite(float(record["validation_raw_density_mean_nll"]))
        and math.isfinite(float(record["raw_C"]))
        and float(record["raw_C"]) > 0
        and math.isfinite(float(record["raw_a2"]))
        and float(record["raw_a2"]) > 0
    )
    return record


def _two_step_checkpoint_record(
    model: NegativeLogDensityDerivativeNN,
    training_tensor: Tensor,
    validation_values: FloatArray,
    *,
    spec: ArchitectureSpec,
    epoch: int,
    config: InSampleArchitectureConfig,
) -> dict[str, Any]:
    model.eval()
    with torch.enable_grad():
        total, matching, _, _ = boundary_penalized_score_matching_loss(
            model,
            training_tensor,
            boundary=config.boundary,
            threshold=config.boundary_threshold,
            penalty_weight=config.boundary_penalty_weight,
        )
    density = _raw_density_evaluation(model, validation_values, config=config)
    l2 = _l2_penalty(model, config.nn_weight_decay)
    return {
        "stage": "selection_training",
        "architecture": spec.label,
        "nn_parameter_count": nn_parameter_count(model),
        "epoch": int(epoch),
        "training_score_matching_loss": float(matching.detach().cpu()),
        "training_total_objective": float(total.detach().cpu()),
        "nn_l2_penalty": l2,
        "effective_objective_including_l2": float(total.detach().cpu()) + l2,
        **density,
        "selected_epoch": False,
    }


def select_two_step_architecture(
    spec: ArchitectureSpec,
    standardized_training: FloatArray,
    standardized_validation: FloatArray,
    *,
    config: InSampleArchitectureConfig,
    device: torch.device,
) -> TwoStepSelectionResult:
    """Select the strict best boundary-valid raw-density checkpoint."""

    training = np.asarray(standardized_training, dtype=np.float64)
    validation = np.asarray(standardized_validation, dtype=np.float64)
    if training.ndim != 1 or validation.ndim != 1 or min(len(training), len(validation)) < 1:
        raise ValueError("standardized training and validation arrays must be nonempty vectors")
    if not np.all(np.isfinite(training)) or not np.all(np.isfinite(validation)):
        raise ValueError("standardized returns must be finite")

    seed_torch(config.seed)
    model = NegativeLogDensityDerivativeNN(spec.network_config).to(
        device=device, dtype=torch.float32
    )
    expected_counts = {"A1": 25, "A2": 49, "A3": 97, "A4": 321, "A5": 1_153}
    if nn_parameter_count(model) != expected_counts[spec.key]:
        raise AssertionError("programmatic NN parameter count differs from specification")
    initialization_checksum = state_checksum(model)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.nn_weight_decay,
    )
    training_tensor = torch.as_tensor(training, dtype=torch.float32, device=device)
    history: list[dict[str, Any]] = []
    best_state: dict[str, Tensor] | None = None
    best_record: dict[str, Any] | None = None
    best_nll = math.inf
    stopping_tracker = TwoStepEarlyStoppingTracker(
        relative_min_delta=config.two_step_relative_min_delta,
        patience_valid_checks=config.two_step_patience_valid_checks,
    )
    termination_reason = "maximum_epochs"
    early_stopping_triggered = False

    synchronize(device)
    started = time.perf_counter()
    for epoch in range(1, config.two_step_max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, _, _, _ = boundary_penalized_score_matching_loss(
            model,
            training_tensor,
            boundary=config.boundary,
            threshold=config.boundary_threshold,
            penalty_weight=config.boundary_penalty_weight,
        )
        if not torch.isfinite(total):
            raise FloatingPointError(f"non-finite two-step objective at epoch {epoch}")
        total.backward()
        _assert_finite_gradients(model, epoch)
        optimizer.step()

        should_check = (
            epoch % config.two_step_validation_every == 0
            or epoch == config.two_step_max_epochs
        )
        if not should_check:
            continue
        record = _two_step_checkpoint_record(
            model,
            training_tensor,
            validation,
            spec=spec,
            epoch=epoch,
            config=config,
        )
        nll = float(record["validation_raw_density_mean_nll"])
        density_valid = bool(record["density_valid"])
        strict_best_improvement = bool(density_valid and nll < best_nll)
        stopping_observation = stopping_tracker.observe(nll, valid=density_valid)
        record.update(asdict(stopping_observation))
        # Reaching the patience threshold on the final permitted epoch is a
        # diagnostic coincidence, not an early stop: the epoch cap is what
        # ended training.  Keep ``early_stopping_triggered`` reserved for a
        # termination that actually precedes the configured maximum.
        record["early_stopping_triggered"] = bool(
            stopping_observation.early_stopping_triggered
            and epoch < config.two_step_max_epochs
        )
        record["strict_best_validation_improvement"] = strict_best_improvement
        record["training_terminated"] = False
        record["termination_reason"] = None
        history.append(record)
        if strict_best_improvement:
            best_nll = nll
            best_state = copy_state_dict(model)
            best_record = dict(record)
        if record["early_stopping_triggered"]:
            early_stopping_triggered = True
            termination_reason = "validation_patience"
            break
    synchronize(device)
    runtime = time.perf_counter() - started
    if best_state is None or best_record is None:
        raise RuntimeError(
            f"{spec.label} produced no boundary-valid normalizable two-step checkpoint"
        )
    model.load_state_dict(best_state)
    model.eval()
    selected_epoch = int(best_record["epoch"])
    termination_epoch = int(history[-1]["epoch"])
    stopped_early = bool(
        early_stopping_triggered
        and termination_epoch < config.two_step_max_epochs
    )
    history[-1]["training_terminated"] = True
    history[-1]["termination_reason"] = termination_reason
    history[-1]["stopped_early"] = stopped_early
    for record in history:
        record["selected_epoch"] = int(record["epoch"]) == selected_epoch
    best_record = next(
        dict(record) for record in history if int(record["epoch"]) == selected_epoch
    )
    return TwoStepSelectionResult(
        spec=spec,
        model=model,
        selected_state=best_state,
        selected_epoch=selected_epoch,
        best_validation_raw_density_mean_nll=best_nll,
        selected_record=best_record,
        history=history,
        training_seconds=runtime,
        initialization_checksum=initialization_checksum,
        termination_epoch=termination_epoch,
        termination_reason=termination_reason,
        early_stopping_triggered=early_stopping_triggered,
        stopped_early=stopped_early,
        final_valid_checks_without_improvement=(
            stopping_tracker.valid_checks_without_improvement
        ),
        patience_reference_nll=stopping_tracker.patience_reference_nll,
    )


def _checkpoint_failure_reason(checks: Sequence[tuple[bool, str]]) -> str:
    """Join failed numerical checks into one stable, auditable reason."""

    failures = [reason for passed, reason in checks if not passed]
    return "" if not failures else "; ".join(failures)


def identified_density_quadrature_diagnostics(
    grid: FloatArray,
    logpdf_grid: FloatArray,
    *,
    left_score: float,
    right_score: float,
) -> dict[str, float]:
    """Numerically audit identified mass and moments including both tails.

    The density reconstruction is normalized analytically before this check.
    This independent exact-per-cell log-linear calculation is a numerical
    regression diagnostic for the interpolated density used by the likelihood;
    it does not alter that density or its GAS score.
    """

    values = np.asarray(grid, dtype=np.float64)
    logpdf = np.asarray(logpdf_grid, dtype=np.float64)
    if (
        values.ndim != 1
        or logpdf.shape != values.shape
        or len(values) < 3
        or not np.all(np.isfinite(values))
        or not np.all(np.diff(values) > 0)
        or not np.all(np.isfinite(logpdf))
        or not math.isfinite(left_score)
        or not math.isfinite(right_score)
        or left_score >= 0
        or right_score <= 0
    ):
        return {
            "identified_density_integral": math.nan,
            "identified_density_mean": math.nan,
            "identified_density_variance": math.nan,
        }
    density = np.exp(logpdf)
    grid_steps = np.diff(values)
    logpdf_steps = np.diff(logpdf)
    # For each interval the implemented likelihood linearly interpolates log
    # density, so density itself is exponential within the cell.  Integrating
    # that log-linear density (rather than reusing the construction's
    # trapezoidal density rule) makes this a genuinely independent check.
    series_threshold = 1e-3
    use_series = np.abs(logpdf_steps) < series_threshold
    phi_zero = np.empty_like(logpdf_steps)
    phi_one = np.empty_like(logpdf_steps)
    phi_two = np.empty_like(logpdf_steps)
    regular = ~use_series
    q_regular = logpdf_steps[regular]
    exp_q = np.exp(q_regular)
    phi_zero[regular] = np.expm1(q_regular) / q_regular
    phi_one[regular] = (
        exp_q * (q_regular - 1.0) + 1.0
    ) / np.square(q_regular)
    phi_two[regular] = (
        exp_q * (np.square(q_regular) - 2.0 * q_regular + 2.0) - 2.0
    ) / np.power(q_regular, 3)
    q_series = logpdf_steps[use_series]
    phi_zero[use_series] = 0.0
    phi_one[use_series] = 0.0
    phi_two[use_series] = 0.0
    series_term = np.ones_like(q_series)
    factorial = 1.0
    # Nine terms leave the omitted contribution far below float64 precision
    # at the named 1e-3 series threshold.
    for order in range(9):
        if order > 0:
            factorial *= order
            series_term *= q_series
        normalized_term = series_term / factorial
        phi_zero[use_series] += normalized_term / (order + 1)
        phi_one[use_series] += normalized_term / (order + 2)
        phi_two[use_series] += normalized_term / (order + 3)

    left_values = values[:-1]
    left_cell_density = density[:-1]
    cell_mass = left_cell_density * grid_steps * phi_zero
    cell_first = left_cell_density * (
        left_values * grid_steps * phi_zero
        + np.square(grid_steps) * phi_one
    )
    cell_second = left_cell_density * (
        np.square(left_values) * grid_steps * phi_zero
        + 2.0 * left_values * np.square(grid_steps) * phi_one
        + np.power(grid_steps, 3) * phi_two
    )
    left_rate = -float(left_score)
    right_rate = float(right_score)
    left_boundary = float(values[0])
    right_boundary = float(values[-1])
    left_density = float(density[0])
    right_density = float(density[-1])
    integral = float(
        np.sum(cell_mass)
        + left_density / left_rate
        + right_density / right_rate
    )
    first_moment = float(
        np.sum(cell_first)
        + left_density
        * (left_boundary / left_rate - 1.0 / left_rate**2)
        + right_density
        * (right_boundary / right_rate + 1.0 / right_rate**2)
    )
    second_moment = float(
        np.sum(cell_second)
        + left_density
        * (
            left_boundary**2 / left_rate
            - 2.0 * left_boundary / left_rate**2
            + 2.0 / left_rate**3
        )
        + right_density
        * (
            right_boundary**2 / right_rate
            + 2.0 * right_boundary / right_rate**2
            + 2.0 / right_rate**3
        )
    )
    if not math.isfinite(integral) or integral <= 0:
        return {
            "identified_density_integral": integral,
            "identified_density_mean": math.nan,
            "identified_density_variance": math.nan,
        }
    mean = first_moment / integral
    variance = second_moment / integral - mean * mean
    return {
        "identified_density_integral": integral,
        "identified_density_mean": mean,
        "identified_density_variance": variance,
    }


def _empty_two_step_predictive_record(
    *,
    spec: ArchitectureSpec,
    epoch: int,
) -> dict[str, Any]:
    """Return a two-step record for a failed checkpoint."""

    return {
        "stage": "candidate_two_step_predictive_validation",
        "architecture": spec.label,
        "nn_parameter_count": architecture_parameter_count(spec),
        "epoch": int(epoch),
        "train_score_matching_loss": math.nan,
        "train_boundary_penalty": math.nan,
        "train_weighted_boundary_penalty": math.nan,
        "train_total_objective": math.nan,
        "nn_l2_penalty": math.nan,
        "effective_objective_including_l2": math.nan,
        "raw_density_validation_mean_nll": math.nan,
        "validation_predictive_total_nll": math.nan,
        "validation_predictive_mean_nll": math.nan,
        "strict_best_so_far": math.nan,
        "strict_best_epoch_so_far": math.nan,
        "patience_reference_nll": math.nan,
        "relative_material_improvement": math.nan,
        "material_improvement": False,
        "no_material_improvement_count": 0,
        "valid_validation_check": False,
        "valid_validation_check_count": 0,
        "early_stopping_triggered": False,
        "checkpoint_valid": False,
        "invalid_reason": "checkpoint evaluation did not complete",
        "raw_C": math.nan,
        "raw_log_C": math.nan,
        "raw_mean_m": math.nan,
        "raw_variance_a2": math.nan,
        "raw_std_a": math.nan,
        "psi_left": math.nan,
        "psi_right": math.nan,
        "penalty_left": math.nan,
        "penalty_right": math.nan,
        "boundary_valid": False,
        "identified_density_integral": math.nan,
        "identified_density_mean": math.nan,
        "identified_density_variance": math.nan,
        "omega": math.nan,
        "alpha": math.nan,
        "beta": math.nan,
        "gas_optimizer_success": False,
        "gas_optimizer_message": "",
        "gas_optimizer_iterations": 0,
        "gas_optimizer_function_evaluations": 0,
        "gas_optimizer_gradient_evaluations": 0,
        "training_variance_bound_hits": 0,
        "validation_variance_bound_hits": 0,
        "tail_safeguard_hits": 0,
        "raw_variance_safeguard_hits": 0,
        "density_reconstruction_seconds": 0.0,
        "gas_fitting_seconds": 0.0,
        "validation_evaluation_seconds": 0.0,
        "checkpoint_runtime_seconds": 0.0,
        "selected_epoch": False,
        "training_terminated": False,
        "termination_reason": None,
    }


def _evaluate_two_step_predictive_checkpoint(
    model: NegativeLogDensityDerivativeNN,
    training_tensor: Tensor,
    standardized_validation: FloatArray,
    training_returns: FloatArray,
    validation_returns: FloatArray,
    *,
    spec: ArchitectureSpec,
    epoch: int,
    config: InSampleArchitectureConfig,
    gas_number_of_starts: int = 3,
) -> tuple[dict[str, Any], GasFitResult | None]:
    """Evaluate the complete two-step downstream predictive criterion.

    The neural density is reconstructed exactly once.  The GAS static
    parameters are fitted only on ``training_returns`` and the returned
    training filter is then continued through ``validation_returns`` without
    refitting or reinitializing its state.
    """

    record = _empty_two_step_predictive_record(spec=spec, epoch=epoch)
    checkpoint_started = time.perf_counter()
    density_started: float | None = None
    gas_started: float | None = None
    validation_started: float | None = None
    gas_fit: GasFitResult | None = None
    try:
        model.eval()
        with torch.enable_grad():
            total, matching, penalty_left, penalty_right = (
                boundary_penalized_score_matching_loss(
                    model,
                    training_tensor,
                    boundary=config.boundary,
                    threshold=config.boundary_threshold,
                    penalty_weight=config.boundary_penalty_weight,
                )
            )
        matching_value = float(matching.detach().cpu())
        left_penalty = float(penalty_left.detach().cpu())
        right_penalty = float(penalty_right.detach().cpu())
        boundary_penalty = left_penalty + right_penalty
        weighted_boundary_penalty = config.boundary_penalty_weight * boundary_penalty
        l2_penalty = _l2_penalty(model, config.nn_weight_decay)
        record.update(
            {
                "train_score_matching_loss": matching_value,
                "train_boundary_penalty": boundary_penalty,
                "train_weighted_boundary_penalty": weighted_boundary_penalty,
                "train_total_objective": float(total.detach().cpu()),
                "nn_l2_penalty": l2_penalty,
                "effective_objective_including_l2": (
                    float(total.detach().cpu()) + l2_penalty
                ),
            }
        )

        boundary = evaluate_boundary_diagnostics(
            model,
            boundary=config.boundary,
            threshold=config.boundary_threshold,
        )
        record.update(
            {
                "psi_left": boundary.psi_left,
                "psi_right": boundary.psi_right,
                "penalty_left": boundary.penalty_left,
                "penalty_right": boundary.penalty_right,
                "boundary_valid": boundary.boundary_valid,
            }
        )
        if not boundary.boundary_valid:
            raise ValueError("invalid neural boundary signs")

        density_started = time.perf_counter()
        innovation = NeuralInnovation(
            model,
            integration_limit=config.boundary,
            integration_points=config.integration_points,
            standardize=True,
        )
        record["density_reconstruction_seconds"] = (
            time.perf_counter() - density_started
        )
        raw_loglikelihood = np.fromiter(
            (
                innovation.raw_logpdf_scalar(float(value))
                for value in standardized_validation
            ),
            dtype=np.float64,
            count=len(standardized_validation),
        )
        identified_diagnostics = identified_density_quadrature_diagnostics(
            innovation.grid,
            innovation._logpdf_grid,
            left_score=innovation._left_score,
            right_score=innovation._right_score,
        )
        record.update(
            {
                "raw_density_validation_mean_nll": -float(
                    np.mean(raw_loglikelihood)
                ),
                "raw_C": innovation.normalizer,
                "raw_log_C": innovation.log_normalizer,
                "raw_mean_m": innovation.raw_mean,
                "raw_variance_a2": innovation.raw_variance,
                "raw_std_a": innovation.raw_standard_deviation,
                **identified_diagnostics,
            }
        )

        gas_model = GasModel(
            "neural",
            neural_innovation=innovation,
            variance_floor=config.variance_floor,
            variance_ceiling=config.variance_ceiling,
            standardize_neural_density=True,
        )
        gas_started = time.perf_counter()
        gas_fit = gas_model.fit(
            training_returns,
            number_of_starts=gas_number_of_starts,
        )
        record["gas_fitting_seconds"] = time.perf_counter() - gas_started
        record.update(
            {
                **gas_fit.parameters,
                "gas_optimizer_success": gas_fit.success,
                "gas_optimizer_message": gas_fit.message,
                "gas_optimizer_iterations": gas_fit.iterations,
                "gas_optimizer_function_evaluations": (
                    gas_fit.function_evaluations
                ),
                "gas_optimizer_gradient_evaluations": gas_fit.gradient_evaluations,
                "training_variance_bound_hits": gas_fit.variance_bound_hit_count,
            }
        )

        validation_started = time.perf_counter()
        forecast = gas_model.forecast_from_result(
            validation_returns,
            fitted_result=gas_fit,
        )
        record["validation_evaluation_seconds"] = (
            time.perf_counter() - validation_started
        )
        validation_total_nll = forecast.negative_loglikelihood
        validation_mean_nll = forecast.mean_negative_loglikelihood
        validation_variance_hits = forecast.variance_bound_hit_count
        record.update(
            {
                "validation_predictive_total_nll": validation_total_nll,
                "validation_predictive_mean_nll": validation_mean_nll,
                "validation_variance_bound_hits": validation_variance_hits,
            }
        )

        parameters_valid = bool(
            math.isfinite(float(gas_fit.parameters["omega"]))
            and math.isfinite(float(gas_fit.parameters["alpha"]))
            and float(gas_fit.parameters["alpha"]) > 0
            and math.isfinite(float(gas_fit.parameters["beta"]))
            and 0 < float(gas_fit.parameters["beta"]) < 0.999
        )
        failure_reason = _checkpoint_failure_reason(
            (
                (
                    math.isfinite(validation_total_nll)
                    and math.isfinite(validation_mean_nll),
                    "non-finite validation predictive likelihood",
                ),
                (
                    math.isfinite(float(innovation.normalizer))
                    and float(innovation.normalizer) > 0,
                    "raw density normalizer is not finite and positive",
                ),
                (
                    math.isfinite(float(innovation.raw_variance))
                    and float(innovation.raw_variance) > 0,
                    "raw density variance is not finite and positive",
                ),
                (bool(boundary.boundary_valid), "invalid neural boundary signs"),
                (
                    math.isfinite(
                        float(record["identified_density_integral"])
                    )
                    and abs(
                        float(record["identified_density_integral"]) - 1.0
                    )
                    <= config.identified_density_tolerance,
                    "identified density mass failed numerical verification",
                ),
                (
                    math.isfinite(float(record["identified_density_mean"]))
                    and abs(float(record["identified_density_mean"]))
                    <= config.identified_density_tolerance,
                    "identified density mean failed numerical verification",
                ),
                (
                    math.isfinite(
                        float(record["identified_density_variance"])
                    )
                    and abs(
                        float(record["identified_density_variance"]) - 1.0
                    )
                    <= config.identified_density_tolerance,
                    "identified density variance failed numerical verification",
                ),
                (parameters_valid, "invalid constrained GAS parameters"),
                (
                    gas_fit.variance_bound_hit_count == 0,
                    "training GAS variance bound was hit",
                ),
                (
                    validation_variance_hits == 0,
                    "validation GAS variance bound was hit",
                ),
                (
                    np.all(np.isfinite(gas_fit.conditional_variance))
                    and np.all(gas_fit.conditional_variance > 0)
                    and np.all(np.isfinite(forecast.conditional_variance))
                    and np.all(forecast.conditional_variance > 0),
                    "GAS conditional variance path is not finite and positive",
                ),
            )
        )
        record["checkpoint_valid"] = failure_reason == ""
        record["invalid_reason"] = failure_reason
    except (FloatingPointError, OverflowError, RuntimeError, ValueError) as error:
        record["checkpoint_valid"] = False
        record["invalid_reason"] = f"{type(error).__name__}: {error}"
        gas_fit = None
    finally:
        finished = time.perf_counter()
        for marker, field in (
            (density_started, "density_reconstruction_seconds"),
            (gas_started, "gas_fitting_seconds"),
            (validation_started, "validation_evaluation_seconds"),
        ):
            if marker is not None and float(record[field]) == 0.0:
                record[field] = finished - marker
        record["checkpoint_runtime_seconds"] = finished - checkpoint_started
    return record, gas_fit


def select_two_step_with_predictive_validation(
    spec: ArchitectureSpec,
    standardized_training: FloatArray,
    standardized_validation: FloatArray,
    training_returns: FloatArray,
    validation_returns: FloatArray,
    *,
    config: InSampleArchitectureConfig,
    device: torch.device,
    gas_number_of_starts: int = 3,
) -> TwoStepPredictiveSelectionResult:
    """Select a two-step NN checkpoint by complete GAS predictive NLL."""

    training = np.asarray(standardized_training, dtype=np.float64)
    validation = np.asarray(standardized_validation, dtype=np.float64)
    gas_training = np.asarray(training_returns, dtype=np.float64)
    gas_validation = np.asarray(validation_returns, dtype=np.float64)
    arrays = (training, validation, gas_training, gas_validation)
    if any(values.ndim != 1 or len(values) < 1 for values in arrays):
        raise ValueError("training and validation inputs must be nonempty vectors")
    if any(not np.all(np.isfinite(values)) for values in arrays):
        raise ValueError("training and validation inputs must be finite")
    if len(training) != len(gas_training) or len(validation) != len(gas_validation):
        raise ValueError("NN-standardized and GAS-return segment lengths must match")
    if len(training) < 2 or np.var(gas_training) <= 0:
        raise ValueError("training segment must contain variation")
    if gas_number_of_starts < 3:
        raise ValueError("predictive validation must retain the three canonical GAS starts")

    seed_torch(config.seed)
    model = NegativeLogDensityDerivativeNN(spec.network_config).to(
        device=device,
        dtype=torch.float32,
    )
    if nn_parameter_count(model) != architecture_parameter_count(spec):
        raise AssertionError("programmatic NN parameter count differs from specification")
    initialization_checksum = state_checksum(model)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.nn_weight_decay,
    )
    training_tensor = torch.as_tensor(training, dtype=torch.float32, device=device)
    tracker = PredictiveValidationTracker(
        relative_min_delta=config.predictive_validation_relative_min_delta,
        patience_valid_checks=config.predictive_validation_patience,
    )
    history: list[dict[str, Any]] = []
    best_state: dict[str, Tensor] | None = None
    best_gas_fit: GasFitResult | None = None
    best_nll = math.inf
    best_epoch: int | None = None
    optimization_seconds = 0.0
    checkpoint_gas_seconds = 0.0
    checkpoint_validation_seconds = 0.0
    termination_reason = "maximum_epochs"
    early_stopping_triggered = False

    synchronize(device)
    overall_started = time.perf_counter()
    for epoch in range(1, config.two_step_max_epochs + 1):
        optimization_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, _, _, _ = boundary_penalized_score_matching_loss(
            model,
            training_tensor,
            boundary=config.boundary,
            threshold=config.boundary_threshold,
            penalty_weight=config.boundary_penalty_weight,
        )
        if not torch.isfinite(total):
            raise FloatingPointError(f"non-finite two-step objective at epoch {epoch}")
        total.backward()
        _assert_finite_gradients(model, epoch)
        optimizer.step()
        synchronize(device)
        optimization_seconds += time.perf_counter() - optimization_started

        scheduled_checkpoint = bool(
            epoch % config.two_step_validation_every == 0
            or epoch == config.two_step_max_epochs
        )
        if not scheduled_checkpoint:
            continue
        record, gas_fit = _evaluate_two_step_predictive_checkpoint(
            model,
            training_tensor,
            validation,
            gas_training,
            gas_validation,
            spec=spec,
            epoch=epoch,
            config=config,
            gas_number_of_starts=gas_number_of_starts,
        )
        checkpoint_gas_seconds += float(record["gas_fitting_seconds"])
        checkpoint_validation_seconds += float(
            record["validation_evaluation_seconds"]
        )
        valid = bool(record["checkpoint_valid"] and gas_fit is not None)
        nll = float(record["validation_predictive_mean_nll"])
        strict_improvement = bool(valid and nll < best_nll)
        if strict_improvement:
            best_nll = nll
            best_epoch = epoch
            best_state = copy_state_dict(model)
            best_gas_fit = gas_fit
        observation = tracker.observe(nll, valid=valid)
        record.update(asdict(observation))
        record["strict_best_improvement"] = strict_improvement
        record["strict_best_so_far"] = (
            math.nan if best_epoch is None else float(best_nll)
        )
        record["strict_best_epoch_so_far"] = (
            math.nan if best_epoch is None else int(best_epoch)
        )
        record["early_stopping_triggered"] = bool(
            observation.early_stopping_triggered
            and epoch < config.two_step_max_epochs
        )
        history.append(record)
        if record["early_stopping_triggered"]:
            termination_reason = "validation_patience"
            early_stopping_triggered = True
            break

    synchronize(device)
    runtime_seconds = time.perf_counter() - overall_started
    if best_state is None or best_gas_fit is None or best_epoch is None:
        raise RuntimeError(
            f"{spec.label} produced no valid two-step predictive checkpoint"
        )
    model.load_state_dict(best_state)
    model.eval()
    termination_epoch = int(history[-1]["epoch"])
    stopped_early = bool(
        early_stopping_triggered and termination_epoch < config.two_step_max_epochs
    )
    history[-1]["training_terminated"] = True
    history[-1]["termination_reason"] = termination_reason
    history[-1]["stopped_early"] = stopped_early
    for item in history:
        item["selected_epoch"] = int(item["epoch"]) == best_epoch
    selected_record = next(
        dict(item) for item in history if int(item["epoch"]) == best_epoch
    )
    return TwoStepPredictiveSelectionResult(
        spec=spec,
        model=model,
        gas_fit=best_gas_fit,
        selected_state=best_state,
        selected_epoch=best_epoch,
        best_validation_predictive_total_nll=float(
            selected_record["validation_predictive_total_nll"]
        ),
        best_validation_predictive_mean_nll=best_nll,
        selected_record=selected_record,
        history=history,
        nn_training_seconds=optimization_seconds,
        checkpoint_gas_fitting_seconds=checkpoint_gas_seconds,
        checkpoint_validation_seconds=checkpoint_validation_seconds,
        runtime_seconds=runtime_seconds,
        initialization_checksum=initialization_checksum,
        termination_epoch=termination_epoch,
        termination_reason=termination_reason,
        early_stopping_triggered=early_stopping_triggered,
        stopped_early=stopped_early,
        final_no_material_improvement_count=(
            tracker.no_material_improvement_count
        ),
        patience_reference_nll=tracker.patience_reference_nll,
    )


def refit_two_step_score(
    spec: ArchitectureSpec,
    standardized_returns: FloatArray,
    *,
    epochs: int,
    config: InSampleArchitectureConfig,
    device: torch.device,
) -> TwoStepRefitResult:
    """Freshly refit one selected score architecture for exactly ``epochs``."""

    values = np.asarray(standardized_returns, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("standardized_returns must be a finite vector of length >= 2")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    seed_torch(config.seed)
    model = NegativeLogDensityDerivativeNN(spec.network_config).to(
        device=device, dtype=torch.float32
    )
    initialization_checksum = state_checksum(model)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.nn_weight_decay
    )
    tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
    synchronize(device)
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, _, _, _ = boundary_penalized_score_matching_loss(
            model,
            tensor,
            boundary=config.boundary,
            threshold=config.boundary_threshold,
            penalty_weight=config.boundary_penalty_weight,
        )
        if not torch.isfinite(total):
            raise FloatingPointError(f"non-finite two-step refit objective at epoch {epoch}")
        total.backward()
        _assert_finite_gradients(model, epoch)
        optimizer.step()
    synchronize(device)
    runtime = time.perf_counter() - started
    record = _two_step_checkpoint_record(
        model,
        tensor,
        values,
        spec=spec,
        epoch=epochs,
        config=config,
    )
    record["stage"] = "final_refit"
    record["selected_epoch"] = True
    model.eval()
    return TwoStepRefitResult(
        spec=spec,
        model=model,
        epochs=epochs,
        final_record=record,
        training_seconds=runtime,
        initialization_checksum=initialization_checksum,
    )


def _assert_finite_gradients(model: torch.nn.Module, epoch: int) -> None:
    invalid = [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is None or not torch.all(torch.isfinite(parameter.grad))
    ]
    if invalid:
        raise FloatingPointError(
            f"epoch {epoch} has missing or non-finite gradients: {invalid}"
        )


def make_warm_started_joint_model(
    spec: str | ArchitectureSpec,
    score_model: NegativeLogDensityDerivativeNN,
    gas_parameters: Mapping[str, float],
    *,
    config: InSampleArchitectureConfig,
    device: torch.device | None = None,
) -> tuple[JointGasNN, WarmStartAudit]:
    """Construct a same-architecture joint model and prove the warm start."""

    resolved_spec = architecture_spec(spec)
    if score_model.config != resolved_spec.network_config:
        raise ValueError("score model architecture differs from requested warm start")
    if device is None:
        device = next(score_model.parameters()).device
    score_copy = copy.deepcopy(score_model).to(
        device=device, dtype=config.torch_joint_dtype
    )
    model = JointGasNN(
        score_copy,
        initial_gas_parameters=gas_parameters,
        config=config.joint_config,
    ).to(device=device, dtype=config.torch_joint_dtype)

    source_state = score_model.state_dict()
    joint_state = model.score_model.state_dict()
    shape_match = source_state.keys() == joint_state.keys() and all(
        source_state[name].shape == joint_state[name].shape for name in source_state
    )
    differences = [
        float(
            torch.max(
                torch.abs(
                    source_state[name].detach().cpu().to(torch.float64)
                    - joint_state[name].detach().cpu().to(torch.float64)
                )
            )
        )
        for name in source_state
    ]
    maximum_score_difference = max(differences, default=0.0)
    values_match = shape_match and maximum_score_difference == 0.0
    transformed = model.constrained_parameters_as_floats()
    gas_differences = [
        abs(float(transformed[name]) - float(gas_parameters[name]))
        for name in ("omega", "alpha", "beta")
    ]
    maximum_gas_difference = max(gas_differences)
    gas_match = all(
        math.isclose(
            float(transformed[name]),
            float(gas_parameters[name]),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        for name in ("omega", "alpha", "beta")
    )
    audit = WarmStartAudit(
        architecture=resolved_spec.label,
        same_architecture=True,
        shape_match=shape_match,
        values_match=values_match,
        source_state_checksum=state_checksum(score_model),
        joint_state_checksum=state_checksum(model.score_model),
        maximum_absolute_score_parameter_difference=maximum_score_difference,
        gas_parameters_match=gas_match,
        maximum_absolute_gas_parameter_difference=maximum_gas_difference,
    )
    if not all((audit.shape_match, audit.values_match, audit.gas_parameters_match)):
        raise AssertionError("same-architecture warm-start audit failed")
    return model, audit


def _joint_optimizer(
    model: JointGasNN, config: InSampleArchitectureConfig
) -> torch.optim.Adam:
    return torch.optim.Adam(
        [
            {
                "params": list(model.score_model.parameters()),
                "lr": config.learning_rate,
                "weight_decay": config.nn_weight_decay,
            },
            {
                "params": list(model.gas_raw_parameters),
                "lr": config.learning_rate,
                "weight_decay": config.gas_weight_decay,
            },
        ]
    )


def _parameter_vector(model: torch.nn.Module) -> Tensor:
    return torch.cat(
        [parameter.detach().reshape(-1).cpu().double() for parameter in model.parameters()]
    )


def _post_step_gradient_norm(
    model: JointGasNN,
    returns: Tensor,
    *,
    initial_variance: float,
    config: InSampleArchitectureConfig,
) -> float:
    """Evaluate the effective Adam input-gradient norm at recorded parameters."""

    model.zero_grad(set_to_none=True)
    totals = model.likelihood_totals(returns, initial_variance=initial_variance)
    objective = (
        totals.data_mean_nll
        + config.boundary_penalty_weight * totals.density.boundary_penalty
    )
    if not torch.isfinite(objective):
        return math.nan
    objective.backward()
    squared = 0.0
    score_parameter_ids = {id(parameter) for parameter in model.score_model.parameters()}
    for parameter in model.parameters():
        if parameter.grad is None:
            return math.nan
        gradient = parameter.grad.detach().double()
        if id(parameter) in score_parameter_ids and config.nn_weight_decay:
            gradient = gradient + config.nn_weight_decay * parameter.detach().double()
        squared += float(gradient.square().sum().cpu())
    return math.sqrt(squared)


def _joint_checkpoint_record(
    model: JointGasNN,
    returns: Tensor,
    *,
    initial_variance: float,
    spec: ArchitectureSpec,
    stage: str,
    epoch: int,
    previous_parameter_vector: Tensor | None,
    previous_nll: float | None,
    config: InSampleArchitectureConfig,
) -> tuple[dict[str, Any], Tensor]:
    model.eval()
    with torch.no_grad():
        evaluation = model.evaluate(returns, initial_variance=initial_variance)
        density = density_diagnostics_as_floats(
            evaluation.density,
            boundary_threshold=config.boundary_threshold,
            boundary_penalty_weight=config.boundary_penalty_weight,
        )
        total_nll = -float(evaluation.loglikelihood_contributions.sum().detach().cpu())
        mean_nll = total_nll / int(returns.numel())
        variance_hits = int(evaluation.variance_bound_hits.sum().detach().cpu())
        path_finite = bool(
            torch.all(torch.isfinite(evaluation.log_variance)).detach().cpu()
            and torch.all(torch.isfinite(evaluation.conditional_variance)).detach().cpu()
            and torch.all(evaluation.conditional_variance > 0).detach().cpu()
            and torch.all(torch.isfinite(evaluation.loglikelihood_contributions)).detach().cpu()
        )
    parameters = model.constrained_parameters_as_floats()
    parameters_valid = bool(
        math.isfinite(parameters["omega"])
        and math.isfinite(parameters["alpha"])
        and parameters["alpha"] > 0
        and math.isfinite(parameters["beta"])
        and 0 < parameters["beta"] < 0.999
    )
    current_vector = _parameter_vector(model)
    parameter_change = (
        math.nan
        if previous_parameter_vector is None
        else float(torch.linalg.vector_norm(current_vector - previous_parameter_vector))
    )
    relative_parameter = (
        math.nan
        if previous_parameter_vector is None
        else parameter_change
        / max(float(torch.linalg.vector_norm(previous_parameter_vector)), 1.0)
    )
    relative_nll = (
        math.nan
        if previous_nll is None
        else relative_nll_change(mean_nll, previous_nll)
    )
    finite_c = math.isfinite(float(density["raw_C"])) and float(density["raw_C"]) > 0
    finite_variance = (
        math.isfinite(float(density["raw_variance_a2"]))
        and float(density["raw_variance_a2"]) > 0
    )
    valid = bool(
        math.isfinite(total_nll)
        and path_finite
        and parameters_valid
        and finite_c
        and finite_variance
        and bool(density["boundary_valid"])
        and int(density["tail_safeguard_hit_count"]) == 0
        and int(density["raw_variance_safeguard_hit_count"]) == 0
        and variance_hits == 0
    )
    l2 = _l2_penalty(model, config.nn_weight_decay)
    optimization_objective = mean_nll + float(density["weighted_boundary_penalty"])
    record: dict[str, Any] = {
        "stage": stage,
        "architecture": spec.label,
        "nn_parameter_count": nn_parameter_count(model.score_model),
        "epoch": int(epoch),
        "train_data_total_nll": total_nll,
        "train_data_mean_nll": mean_nll,
        "penalty_left": density["penalty_left"],
        "penalty_right": density["penalty_right"],
        "unweighted_boundary_penalty": density["unweighted_boundary_penalty"],
        "weighted_boundary_penalty": density["weighted_boundary_penalty"],
        "optimization_objective": optimization_objective,
        "nn_l2_penalty": l2,
        "effective_objective_including_l2": optimization_objective + l2,
        "relative_nll_change": relative_nll,
        "convergence_pass": False,
        "consecutive_pass_count": 0,
        "convergence_reached": False,
        **parameters,
        "raw_C": density["raw_C"],
        "raw_log_C": density["raw_log_C"],
        "raw_m": density["raw_mean_m"],
        "raw_a2": density["raw_variance_a2"],
        "raw_a": density["raw_std_a"],
        "psi_left": density["psi_left"],
        "psi_right": density["psi_right"],
        "boundary_valid": density["boundary_valid"],
        "gradient_norm": math.nan,
        "parameter_norm": float(torch.linalg.vector_norm(current_vector)),
        "parameter_change_norm": parameter_change,
        "relative_parameter_change": relative_parameter,
        "tail_safeguard_hit_count": density["tail_safeguard_hit_count"],
        "raw_variance_safeguard_hit_count": density[
            "raw_variance_safeguard_hit_count"
        ],
        "variance_bound_hit_count": variance_hits,
        "path_finite": path_finite,
        "gas_parameters_valid": parameters_valid,
        "validity_checks_passed": valid,
    }
    return record, current_vector


def train_one_step_to_convergence(
    model: JointGasNN,
    training_returns: FloatArray,
    *,
    spec: ArchitectureSpec,
    stage: str,
    config: InSampleArchitectureConfig,
    fixed_epochs: int | None = None,
) -> OneStepConvergenceResult:
    """Train until three valid relative training-data-NLL checks pass.

    Epoch zero is the baseline.  With the default ten-epoch check interval and
    three required comparisons, epoch 30 is the earliest possible stop.  No
    substantive epoch-50 minimum is present.
    """

    if fixed_epochs is not None and not 1 <= fixed_epochs <= config.one_step_max_epochs:
        raise ValueError(
            "fixed_epochs must be positive and no larger than one_step_max_epochs"
        )
    training_horizon = (
        config.one_step_max_epochs if fixed_epochs is None else int(fixed_epochs)
    )
    stop_when_converged = fixed_epochs is None
    returns = np.asarray(training_returns, dtype=np.float64)
    if returns.ndim != 1 or len(returns) < 2 or not np.all(np.isfinite(returns)):
        raise ValueError("training_returns must be a finite vector of length >= 2")
    if np.var(returns) <= 0:
        raise ValueError("training_returns must have positive variance")
    reference = next(model.score_model.parameters())
    device = reference.device
    tensor = torch.as_tensor(returns, dtype=reference.dtype, device=device)
    initial_variance = float(np.mean(np.square(returns)))
    optimizer = _joint_optimizer(model, config)
    tracker = ConvergenceTracker(
        tolerance=config.convergence_relative_nll_tolerance,
        consecutive_checks=config.convergence_consecutive_checks,
    )
    initial_record, previous_vector = _joint_checkpoint_record(
        model,
        tensor,
        initial_variance=initial_variance,
        spec=spec,
        stage=stage,
        epoch=0,
        previous_parameter_vector=None,
        previous_nll=None,
        config=config,
    )
    initial_observation = tracker.observe(
        float(initial_record["train_data_mean_nll"]),
        valid=bool(initial_record["validity_checks_passed"]),
    )
    initial_record.update(asdict(initial_observation))
    history = [initial_record]
    previous_nll = float(initial_record["train_data_mean_nll"])
    last_valid_state = (
        copy_state_dict(model)
        if bool(initial_record["validity_checks_passed"])
        else None
    )
    last_valid_epoch = 0 if last_valid_state is not None else None

    synchronize(device)
    started = time.perf_counter()
    for epoch in range(1, training_horizon + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = model.likelihood_totals(tensor, initial_variance=initial_variance)
        objective = (
            totals.data_mean_nll
            + config.boundary_penalty_weight * totals.density.boundary_penalty
        )
        if not torch.isfinite(objective):
            raise FloatingPointError(f"non-finite one-step objective at epoch {epoch}")
        objective.backward()
        _assert_finite_gradients(model, epoch)
        optimizer.step()
        if (
            epoch % config.convergence_check_every != 0
            and epoch != training_horizon
        ):
            continue

        record, current_vector = _joint_checkpoint_record(
            model,
            tensor,
            initial_variance=initial_variance,
            spec=spec,
            stage=stage,
            epoch=epoch,
            previous_parameter_vector=previous_vector,
            previous_nll=previous_nll,
            config=config,
        )
        observation = tracker.observe(
            float(record["train_data_mean_nll"]),
            valid=bool(record["validity_checks_passed"]),
        )
        record.update(asdict(observation))
        record["gradient_norm"] = _post_step_gradient_norm(
            model,
            tensor,
            initial_variance=initial_variance,
            config=config,
        )
        history.append(record)
        previous_vector = current_vector
        previous_nll = float(record["train_data_mean_nll"])
        if bool(record["validity_checks_passed"]):
            last_valid_state = copy_state_dict(model)
            last_valid_epoch = epoch
        if observation.convergence_reached and stop_when_converged:
            break
    final_record = history[-1]
    if not bool(final_record["validity_checks_passed"]):
        if fixed_epochs is not None:
            raise RuntimeError(
                f"{spec.label} fixed-horizon final checkpoint failed validity checks"
            )
        if last_valid_state is None or last_valid_epoch is None:
            raise RuntimeError(
                f"{spec.label} produced no valid one-step checkpoint"
            )
        invalid_epoch = int(final_record["epoch"])
        model.load_state_dict(last_valid_state)
        restored_record, restored_vector = _joint_checkpoint_record(
            model,
            tensor,
            initial_variance=initial_variance,
            spec=spec,
            stage=stage,
            epoch=invalid_epoch,
            previous_parameter_vector=previous_vector,
            previous_nll=previous_nll,
            config=config,
        )
        restored_observation = tracker.observe(
            float(restored_record["train_data_mean_nll"]),
            valid=bool(restored_record["validity_checks_passed"]),
        )
        restored_record.update(asdict(restored_observation))
        # Restoring a valid state is a failure-recovery action, never evidence
        # that the optimizer itself satisfied the convergence rule.
        restored_record["convergence_reached"] = False
        restored_record["restored_last_valid_checkpoint"] = True
        restored_record["restored_from_epoch"] = int(last_valid_epoch)
        restored_record["invalid_optimizer_checkpoint_epoch"] = invalid_epoch
        restored_record["gradient_norm"] = _post_step_gradient_norm(
            model,
            tensor,
            initial_variance=initial_variance,
            config=config,
        )
        history.append(restored_record)
        previous_vector = restored_vector
        final_record = restored_record
    synchronize(device)
    runtime = time.perf_counter() - started
    model.eval()
    return OneStepConvergenceResult(
        spec=spec,
        model=model,
        final_epoch=int(final_record["epoch"]),
        convergence_reached=bool(final_record["convergence_reached"]),
        final_record=final_record,
        history=history,
        runtime_seconds=runtime,
    )


def train_one_step_for_fixed_epochs(
    model: JointGasNN,
    training_returns: FloatArray,
    *,
    spec: ArchitectureSpec,
    stage: str,
    config: InSampleArchitectureConfig,
    epochs: int,
) -> OneStepConvergenceResult:
    """Refit for the selection-stage horizon without a new stopping decision."""

    return train_one_step_to_convergence(
        model,
        training_returns,
        spec=spec,
        stage=stage,
        config=config,
        fixed_epochs=epochs,
    )


def evaluate_frozen_validation(
    model: JointGasNN,
    training_returns: FloatArray,
    validation_returns: FloatArray,
    *,
    spec: ArchitectureSpec,
    config: InSampleArchitectureConfig,
) -> FrozenValidationResult:
    """Filter training then validation sequentially with all parameters frozen."""

    del spec  # The caller supplies it for an explicit same-architecture API audit.
    training = np.asarray(training_returns, dtype=np.float64)
    validation = np.asarray(validation_returns, dtype=np.float64)
    if training.ndim != 1 or validation.ndim != 1 or min(len(training), len(validation)) < 1:
        raise ValueError("training and validation returns must be nonempty vectors")
    reference = next(model.score_model.parameters())
    combined = torch.as_tensor(
        np.concatenate((training, validation)),
        dtype=reference.dtype,
        device=reference.device,
    )
    initial_variance = float(np.mean(np.square(training)))
    model.eval()
    with torch.no_grad():
        evaluation = model.evaluate(combined, initial_variance=initial_variance)
        density = density_diagnostics_as_floats(
            evaluation.density,
            boundary_threshold=config.boundary_threshold,
            boundary_penalty_weight=config.boundary_penalty_weight,
        )
        training_ll = evaluation.loglikelihood_contributions[: len(training)]
        validation_ll = evaluation.loglikelihood_contributions[len(training) :]
        training_total = -float(training_ll.sum().detach().cpu())
        validation_total = -float(validation_ll.sum().detach().cpu())
        training_hits = int(
            evaluation.variance_bound_hits[: len(training)].sum().detach().cpu()
        )
        validation_hits = int(
            evaluation.variance_bound_hits[len(training) :].sum().detach().cpu()
        )
        path_finite = bool(
            torch.all(torch.isfinite(evaluation.conditional_variance)).detach().cpu()
            and torch.all(evaluation.conditional_variance > 0).detach().cpu()
            and torch.all(torch.isfinite(evaluation.loglikelihood_contributions)).detach().cpu()
        )
    density_valid = bool(
        bool(density["boundary_valid"])
        and math.isfinite(float(density["raw_C"]))
        and float(density["raw_C"]) > 0
        and math.isfinite(float(density["raw_variance_a2"]))
        and float(density["raw_variance_a2"]) > 0
        and int(density["tail_safeguard_hit_count"]) == 0
        and int(density["raw_variance_safeguard_hit_count"]) == 0
    )
    return FrozenValidationResult(
        training_total_nll=training_total,
        training_mean_nll=training_total / len(training),
        validation_total_nll=validation_total,
        validation_mean_nll=validation_total / len(validation),
        training_variance_bound_hit_count=training_hits,
        validation_variance_bound_hit_count=validation_hits,
        path_finite=path_finite,
        density_valid=density_valid,
    )


def _empty_one_step_predictive_record(
    *,
    spec: ArchitectureSpec,
    epoch: int,
) -> dict[str, Any]:
    """Return a one-step record for a failed checkpoint."""

    return {
        "stage": "candidate_one_step_predictive_validation",
        "architecture": spec.label,
        "nn_parameter_count": architecture_parameter_count(spec),
        "epoch": int(epoch),
        "train_data_total_nll": math.nan,
        "train_data_mean_nll": math.nan,
        "train_boundary_penalty": math.nan,
        "train_weighted_boundary_penalty": math.nan,
        "train_total_objective": math.nan,
        "nn_l2_penalty": math.nan,
        "effective_objective_including_l2": math.nan,
        "validation_predictive_total_nll": math.nan,
        "validation_predictive_mean_nll": math.nan,
        "strict_best_so_far": math.nan,
        "strict_best_epoch_so_far": math.nan,
        "patience_reference_nll": math.nan,
        "relative_material_improvement": math.nan,
        "material_improvement": False,
        "no_material_improvement_count": 0,
        "valid_validation_check": False,
        "valid_validation_check_count": 0,
        "early_stopping_triggered": False,
        "checkpoint_valid": False,
        "invalid_reason": "checkpoint evaluation did not complete",
        "raw_C": math.nan,
        "raw_log_C": math.nan,
        "raw_mean_m": math.nan,
        "raw_variance_a2": math.nan,
        "raw_std_a": math.nan,
        "psi_left": math.nan,
        "psi_right": math.nan,
        "penalty_left": math.nan,
        "penalty_right": math.nan,
        "boundary_valid": False,
        "identified_density_integral": math.nan,
        "identified_density_mean": math.nan,
        "identified_density_variance": math.nan,
        "omega": math.nan,
        "alpha": math.nan,
        "beta": math.nan,
        "gradient_norm": math.nan,
        "parameter_norm": math.nan,
        "parameter_change_norm": math.nan,
        "relative_parameter_change": math.nan,
        "training_variance_bound_hits": 0,
        "validation_variance_bound_hits": 0,
        "tail_safeguard_hits": 0,
        "raw_variance_safeguard_hits": 0,
        "static_parameters_unchanged_during_validation": False,
        "static_parameter_checksum_before_validation": "",
        "static_parameter_checksum_after_validation": "",
        "validation_evaluation_seconds": 0.0,
        "checkpoint_runtime_seconds": 0.0,
        "selected_epoch": False,
        "training_terminated": False,
        "termination_reason": None,
    }


def _evaluate_one_step_predictive_checkpoint(
    model: JointGasNN,
    training_returns: FloatArray,
    validation_returns: FloatArray,
    *,
    spec: ArchitectureSpec,
    epoch: int,
    previous_parameter_vector: Tensor | None,
    gradient_norm: float,
    config: InSampleArchitectureConfig,
) -> tuple[dict[str, Any], Tensor]:
    """Freeze a joint candidate and evaluate one chronological validation path."""

    record = _empty_one_step_predictive_record(spec=spec, epoch=epoch)
    current_vector = _parameter_vector(model)
    checkpoint_started = time.perf_counter()
    validation_started: float | None = None
    try:
        training = np.asarray(training_returns, dtype=np.float64)
        validation = np.asarray(validation_returns, dtype=np.float64)
        reference = next(model.score_model.parameters())
        combined = torch.as_tensor(
            np.concatenate((training, validation)),
            dtype=reference.dtype,
            device=reference.device,
        )
        initial_variance = float(np.mean(np.square(training)))
        checksum_before = state_checksum(model)
        validation_started = time.perf_counter()
        model.eval()
        with torch.no_grad():
            evaluation = model.evaluate(
                combined,
                initial_variance=initial_variance,
            )
        synchronize(reference.device)
        validation_seconds = time.perf_counter() - validation_started
        checksum_after = state_checksum(model)
        static_parameters_unchanged = checksum_before == checksum_after

        density = density_diagnostics_as_floats(
            evaluation.density,
            boundary_threshold=config.boundary_threshold,
            boundary_penalty_weight=config.boundary_penalty_weight,
        )
        training_ll = evaluation.loglikelihood_contributions[: len(training)]
        validation_ll = evaluation.loglikelihood_contributions[len(training) :]
        training_total_nll = -float(training_ll.sum().detach().cpu())
        validation_total_nll = -float(validation_ll.sum().detach().cpu())
        training_mean_nll = training_total_nll / len(training)
        validation_mean_nll = validation_total_nll / len(validation)
        training_hits = int(
            evaluation.variance_bound_hits[: len(training)].sum().detach().cpu()
        )
        validation_hits = int(
            evaluation.variance_bound_hits[len(training) :].sum().detach().cpu()
        )
        conditional_variance = evaluation.conditional_variance.detach()
        path_finite_positive = bool(
            torch.all(torch.isfinite(conditional_variance)).cpu()
            and torch.all(conditional_variance > 0).cpu()
            and torch.all(
                torch.isfinite(evaluation.loglikelihood_contributions)
            ).cpu()
        )
        parameters = model.constrained_parameters_as_floats()
        parameters_valid = bool(
            math.isfinite(parameters["omega"])
            and math.isfinite(parameters["alpha"])
            and parameters["alpha"] > 0
            and math.isfinite(parameters["beta"])
            and 0 < parameters["beta"] < 0.999
        )
        parameter_change = (
            math.nan
            if previous_parameter_vector is None
            else float(
                torch.linalg.vector_norm(current_vector - previous_parameter_vector)
            )
        )
        relative_parameter_change = (
            math.nan
            if previous_parameter_vector is None
            else parameter_change
            / max(float(torch.linalg.vector_norm(previous_parameter_vector)), 1.0)
        )
        boundary_penalty = float(density["unweighted_boundary_penalty"])
        weighted_boundary_penalty = float(density["weighted_boundary_penalty"])
        l2_penalty = _l2_penalty(model, config.nn_weight_decay)
        raw_grid = evaluation.density.grid.detach().cpu().double().numpy()
        raw_logpdf_grid = (
            evaluation.density.raw_logpdf_grid.detach().cpu().double().numpy()
        )
        raw_mean = float(density["raw_mean_m"])
        raw_scale = float(density["raw_std_a"])
        identified_diagnostics = identified_density_quadrature_diagnostics(
            (raw_grid - raw_mean) / raw_scale,
            raw_logpdf_grid + math.log(raw_scale),
            left_score=raw_scale * float(density["psi_left"]),
            right_score=raw_scale * float(density["psi_right"]),
        )
        record.update(
            {
                "train_data_total_nll": training_total_nll,
                "train_data_mean_nll": training_mean_nll,
                "train_boundary_penalty": boundary_penalty,
                "train_weighted_boundary_penalty": weighted_boundary_penalty,
                "train_total_objective": (
                    training_mean_nll + weighted_boundary_penalty
                ),
                "nn_l2_penalty": l2_penalty,
                "effective_objective_including_l2": (
                    training_mean_nll + weighted_boundary_penalty + l2_penalty
                ),
                "validation_predictive_total_nll": validation_total_nll,
                "validation_predictive_mean_nll": validation_mean_nll,
                "raw_C": density["raw_C"],
                "raw_log_C": density["raw_log_C"],
                "raw_mean_m": density["raw_mean_m"],
                "raw_variance_a2": density["raw_variance_a2"],
                "raw_std_a": density["raw_std_a"],
                "psi_left": density["psi_left"],
                "psi_right": density["psi_right"],
                "penalty_left": density["penalty_left"],
                "penalty_right": density["penalty_right"],
                "boundary_valid": density["boundary_valid"],
                **identified_diagnostics,
                **parameters,
                "gradient_norm": float(gradient_norm),
                "parameter_norm": float(torch.linalg.vector_norm(current_vector)),
                "parameter_change_norm": parameter_change,
                "relative_parameter_change": relative_parameter_change,
                "training_variance_bound_hits": training_hits,
                "validation_variance_bound_hits": validation_hits,
                "tail_safeguard_hits": density["tail_safeguard_hit_count"],
                "raw_variance_safeguard_hits": density[
                    "raw_variance_safeguard_hit_count"
                ],
                "static_parameters_unchanged_during_validation": (
                    static_parameters_unchanged
                ),
                "static_parameter_checksum_before_validation": checksum_before,
                "static_parameter_checksum_after_validation": checksum_after,
                "validation_evaluation_seconds": validation_seconds,
            }
        )
        failure_reason = _checkpoint_failure_reason(
            (
                (
                    math.isfinite(validation_total_nll)
                    and math.isfinite(validation_mean_nll),
                    "non-finite validation predictive likelihood",
                ),
                (
                    math.isfinite(float(density["raw_C"]))
                    and float(density["raw_C"]) > 0,
                    "raw density normalizer is not finite and positive",
                ),
                (
                    math.isfinite(float(density["raw_variance_a2"]))
                    and float(density["raw_variance_a2"]) > 0,
                    "raw density variance is not finite and positive",
                ),
                (bool(density["boundary_valid"]), "invalid neural boundary signs"),
                (
                    math.isfinite(
                        float(record["identified_density_integral"])
                    )
                    and abs(
                        float(record["identified_density_integral"]) - 1.0
                    )
                    <= config.identified_density_tolerance,
                    "identified density mass failed numerical verification",
                ),
                (
                    math.isfinite(float(record["identified_density_mean"]))
                    and abs(float(record["identified_density_mean"]))
                    <= config.identified_density_tolerance,
                    "identified density mean failed numerical verification",
                ),
                (
                    math.isfinite(
                        float(record["identified_density_variance"])
                    )
                    and abs(
                        float(record["identified_density_variance"]) - 1.0
                    )
                    <= config.identified_density_tolerance,
                    "identified density variance failed numerical verification",
                ),
                (
                    int(density["tail_safeguard_hit_count"]) == 0,
                    "tail-rate safeguard was used",
                ),
                (
                    int(density["raw_variance_safeguard_hit_count"]) == 0,
                    "raw-variance safeguard was used",
                ),
                (parameters_valid, "invalid constrained GAS parameters"),
                (path_finite_positive, "conditional variance path is invalid"),
                (training_hits == 0, "training GAS variance bound was hit"),
                (validation_hits == 0, "validation GAS variance bound was hit"),
                (
                    static_parameters_unchanged,
                    "validation evaluation changed static parameters",
                ),
            )
        )
        record["checkpoint_valid"] = failure_reason == ""
        record["invalid_reason"] = failure_reason
    except (FloatingPointError, OverflowError, RuntimeError, ValueError) as error:
        record["checkpoint_valid"] = False
        record["invalid_reason"] = f"{type(error).__name__}: {error}"
    finally:
        finished = time.perf_counter()
        if (
            validation_started is not None
            and float(record["validation_evaluation_seconds"]) == 0.0
        ):
            record["validation_evaluation_seconds"] = (
                finished - validation_started
            )
        record["checkpoint_runtime_seconds"] = finished - checkpoint_started
    return record, current_vector


def select_one_step_with_predictive_validation(
    model: JointGasNN,
    training_returns: FloatArray,
    validation_returns: FloatArray,
    *,
    spec: ArchitectureSpec,
    config: InSampleArchitectureConfig,
    device: torch.device | None = None,
) -> OneStepPredictiveSelectionResult:
    """Select a joint NN/GAS checkpoint only by validation predictive NLL."""

    training = np.asarray(training_returns, dtype=np.float64)
    validation = np.asarray(validation_returns, dtype=np.float64)
    if (
        training.ndim != 1
        or validation.ndim != 1
        or len(training) < 2
        or len(validation) < 1
    ):
        raise ValueError("training and validation returns must be nonempty vectors")
    if not np.all(np.isfinite(training)) or not np.all(np.isfinite(validation)):
        raise ValueError("training and validation returns must be finite")
    if np.var(training) <= 0:
        raise ValueError("training returns must have positive variance")
    reference = next(model.score_model.parameters())
    if device is not None and reference.device.type != device.type:
        raise ValueError("joint warm start is not on the requested device")
    if model.score_model.config != spec.network_config:
        raise ValueError("joint model architecture differs from the candidate")

    training_tensor = torch.as_tensor(
        training,
        dtype=reference.dtype,
        device=reference.device,
    )
    initial_variance = float(np.mean(np.square(training)))
    optimizer = _joint_optimizer(model, config)  # deliberately fresh state
    tracker = PredictiveValidationTracker(
        relative_min_delta=config.predictive_validation_relative_min_delta,
        patience_valid_checks=config.predictive_validation_patience,
    )
    history: list[dict[str, Any]] = []
    best_state: dict[str, Tensor] | None = None
    best_epoch: int | None = None
    best_nll = math.inf
    previous_parameter_vector = _parameter_vector(model)
    optimization_seconds = 0.0
    validation_seconds = 0.0
    termination_reason = "maximum_epochs"
    early_stopping_triggered = False

    synchronize(reference.device)
    overall_started = time.perf_counter()
    for epoch in range(1, config.one_step_max_epochs + 1):
        optimization_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = model.likelihood_totals(
            training_tensor,
            initial_variance=initial_variance,
        )
        objective = (
            totals.data_mean_nll
            + config.boundary_penalty_weight * totals.density.boundary_penalty
        )
        if not torch.isfinite(objective):
            raise FloatingPointError(f"non-finite one-step objective at epoch {epoch}")
        objective.backward()
        _assert_finite_gradients(model, epoch)
        scheduled_checkpoint = bool(
            epoch % config.one_step_validation_every == 0
            or epoch == config.one_step_max_epochs
        )
        optimizer.step()
        checkpoint_gradient_norm = (
            _post_step_gradient_norm(
                model,
                training_tensor,
                initial_variance=initial_variance,
                config=config,
            )
            if scheduled_checkpoint
            else math.nan
        )
        synchronize(reference.device)
        optimization_seconds += time.perf_counter() - optimization_started

        if not scheduled_checkpoint:
            continue
        record, current_parameter_vector = _evaluate_one_step_predictive_checkpoint(
            model,
            training,
            validation,
            spec=spec,
            epoch=epoch,
            previous_parameter_vector=previous_parameter_vector,
            gradient_norm=checkpoint_gradient_norm,
            config=config,
        )
        validation_seconds += float(record["validation_evaluation_seconds"])
        valid = bool(record["checkpoint_valid"])
        nll = float(record["validation_predictive_mean_nll"])
        strict_improvement = bool(valid and nll < best_nll)
        if strict_improvement:
            best_nll = nll
            best_epoch = epoch
            best_state = copy_state_dict(model)
        observation = tracker.observe(nll, valid=valid)
        record.update(asdict(observation))
        record["strict_best_improvement"] = strict_improvement
        record["strict_best_so_far"] = (
            math.nan if best_epoch is None else float(best_nll)
        )
        record["strict_best_epoch_so_far"] = (
            math.nan if best_epoch is None else int(best_epoch)
        )
        record["optimizer_state_warm_started"] = False
        record["early_stopping_triggered"] = bool(
            observation.early_stopping_triggered
            and epoch < config.one_step_max_epochs
        )
        history.append(record)
        previous_parameter_vector = current_parameter_vector
        if record["early_stopping_triggered"]:
            termination_reason = "validation_patience"
            early_stopping_triggered = True
            break

    synchronize(reference.device)
    runtime_seconds = time.perf_counter() - overall_started
    if best_state is None or best_epoch is None:
        raise RuntimeError(
            f"{spec.label} produced no valid one-step predictive checkpoint"
        )
    model.load_state_dict(best_state)
    model.eval()
    termination_epoch = int(history[-1]["epoch"])
    stopped_early = bool(
        early_stopping_triggered and termination_epoch < config.one_step_max_epochs
    )
    history[-1]["training_terminated"] = True
    history[-1]["termination_reason"] = termination_reason
    history[-1]["stopped_early"] = stopped_early
    for item in history:
        item["selected_epoch"] = int(item["epoch"]) == best_epoch
    selected_record = next(
        dict(item) for item in history if int(item["epoch"]) == best_epoch
    )
    return OneStepPredictiveSelectionResult(
        spec=spec,
        model=model,
        selected_state=best_state,
        selected_epoch=best_epoch,
        best_validation_predictive_total_nll=float(
            selected_record["validation_predictive_total_nll"]
        ),
        best_validation_predictive_mean_nll=best_nll,
        selected_record=selected_record,
        history=history,
        optimization_seconds=optimization_seconds,
        checkpoint_validation_seconds=validation_seconds,
        runtime_seconds=runtime_seconds,
        termination_epoch=termination_epoch,
        termination_reason=termination_reason,
        early_stopping_triggered=early_stopping_triggered,
        stopped_early=stopped_early,
        final_no_material_improvement_count=(
            tracker.no_material_improvement_count
        ),
        patience_reference_nll=tracker.patience_reference_nll,
    )


def select_shared_architecture(
    rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    *,
    tie_tolerance: float = 1e-4,
) -> SharedArchitectureSelection:
    """Select one architecture from the two complete-GAS validation NLLs.

    Shorter input column aliases are converted to predictive NLL column names
    before scoring.
    """

    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if "two_step_best_validation_predictive_mean_nll" not in frame.columns:
        if "two_step_validation_mean_nll" in frame.columns:
            frame["two_step_best_validation_predictive_mean_nll"] = frame[
                "two_step_validation_mean_nll"
            ]
    if "one_step_best_validation_predictive_mean_nll" not in frame.columns:
        if "one_step_validation_mean_nll" in frame.columns:
            frame["one_step_best_validation_predictive_mean_nll"] = frame[
                "one_step_validation_mean_nll"
            ]
    required = {
        "architecture",
        "nn_parameter_count",
        "two_step_best_validation_predictive_mean_nll",
        "one_step_best_validation_predictive_mean_nll",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"architecture rows are missing columns: {sorted(missing)}")
    if not math.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("tie_tolerance must be finite and nonnegative")

    try:
        resolved = [architecture_spec(str(value)) for value in frame["architecture"]]
    except ValueError as error:
        raise ValueError("architecture rows contain an unknown candidate") from error
    keys = [spec.key for spec in resolved]
    expected_keys = [spec.key for spec in ARCHITECTURE_SPECS]
    if sorted(keys) != sorted(expected_keys) or len(keys) != len(set(keys)):
        raise ValueError("architecture rows must contain each exact A1--A5 candidate once")
    frame["architecture_id"] = [spec.key for spec in resolved]
    frame["architecture"] = [spec.label for spec in resolved]
    frame["candidate_order"] = [spec.order for spec in resolved]
    frame["hidden_depth"] = [spec.depth for spec in resolved]
    expected_counts = [architecture_parameter_count(spec) for spec in resolved]
    reported_counts = pd.to_numeric(frame["nn_parameter_count"], errors="coerce")
    if not np.array_equal(reported_counts.to_numpy(), np.asarray(expected_counts)):
        raise ValueError("a reported NN parameter count differs from the programmatic count")

    eligibility = np.isfinite(
        pd.to_numeric(
            frame["two_step_best_validation_predictive_mean_nll"],
            errors="coerce",
        )
    ) & np.isfinite(
        pd.to_numeric(
            frame["one_step_best_validation_predictive_mean_nll"],
            errors="coerce",
        )
    )
    if "candidate_status" in frame.columns:
        eligibility &= frame["candidate_status"].astype(str).str.lower().eq("success")
    if "two_step_boundary_valid" in frame.columns:
        eligibility &= frame["two_step_boundary_valid"].fillna(False).astype(bool)
    if "one_step_boundary_valid" in frame.columns:
        eligibility &= frame["one_step_boundary_valid"].fillna(False).astype(bool)
    eligible = frame.loc[eligibility].copy()
    if eligible.empty:
        raise RuntimeError("no architecture has two finite comparable validation NLLs")
    eligible["shared_validation_score"] = 0.5 * (
        eligible["two_step_best_validation_predictive_mean_nll"].astype(float)
        + eligible["one_step_best_validation_predictive_mean_nll"].astype(float)
    )
    minimum = float(eligible["shared_validation_score"].min())
    tied = eligible.loc[
        (eligible["shared_validation_score"] - minimum).abs() <= tie_tolerance
    ].sort_values(
        ["nn_parameter_count", "hidden_depth", "candidate_order"], kind="stable"
    )
    selected = tied.iloc[0]
    best_two = eligible.sort_values(
        ["two_step_best_validation_predictive_mean_nll", "candidate_order"],
        kind="stable",
    ).iloc[0]
    best_one = eligible.sort_values(
        ["one_step_best_validation_predictive_mean_nll", "candidate_order"],
        kind="stable",
    ).iloc[0]
    frame["shared_validation_score"] = 0.5 * (
        pd.to_numeric(
            frame["two_step_best_validation_predictive_mean_nll"],
            errors="coerce",
        )
        + pd.to_numeric(
            frame["one_step_best_validation_predictive_mean_nll"],
            errors="coerce",
        )
    )
    frame.loc[~eligibility, "shared_validation_score"] = math.nan
    frame["gap_from_best"] = frame["shared_validation_score"] - minimum
    frame["within_1e-4_architecture_tie"] = (
        frame["gap_from_best"].abs() <= tie_tolerance
    ) & eligibility
    frame["selected_shared_architecture"] = frame["architecture"].eq(
        str(selected["architecture"])
    )
    frame["tie_break_reason"] = "outside 1e-4 practical tie"
    frame.loc[~eligibility, "tie_break_reason"] = "candidate ineligible"
    frame.loc[
        frame["within_1e-4_architecture_tie"], "tie_break_reason"
    ] = "practical tie; not selected by parsimony rule"
    selection_reason = (
        "unique minimum shared validation score"
        if len(tied) == 1
        else "practical tie resolved by NN parameters, depth, then candidate order"
    )
    frame.loc[
        frame["selected_shared_architecture"], "tie_break_reason"
    ] = selection_reason
    selected_spec = architecture_spec(str(selected["architecture_id"]))
    best_two_spec = architecture_spec(str(best_two["architecture_id"]))
    best_one_spec = architecture_spec(str(best_one["architecture_id"]))
    return SharedArchitectureSelection(
        selected_architecture=str(selected["architecture"]),
        selected_architecture_id=str(selected["architecture_id"]),
        parameter_count=int(selected["nn_parameter_count"]),
        selected_shared_validation_score=float(selected["shared_validation_score"]),
        best_two_step_architecture=str(best_two["architecture"]),
        best_one_step_architecture=str(best_one["architecture"]),
        method_specific_best_architectures_differ=bool(
            best_two["architecture"] != best_one["architecture"]
        ),
        tied_architectures=tuple(tied["architecture"].astype(str)),
        tie_tolerance=float(tie_tolerance),
        selected_spec=selected_spec,
        best_two_step_spec=best_two_spec,
        best_one_step_spec=best_one_spec,
        rows=tuple(frame.to_dict(orient="records")),
    )


__all__ = [
    "ARCHITECTURE_SPECS",
    "ArchitectureSpec",
    "ConvergenceObservation",
    "ConvergenceTracker",
    "FrozenValidationResult",
    "InSampleArchitectureConfig",
    "OneStepConvergenceResult",
    "OneStepPredictiveSelectionResult",
    "PredictiveValidationObservation",
    "PredictiveValidationTracker",
    "SharedArchitectureSelection",
    "TwoStepEarlyStoppingObservation",
    "TwoStepEarlyStoppingTracker",
    "TwoStepPredictiveSelectionResult",
    "TwoStepRefitResult",
    "TwoStepSelectionResult",
    "WarmStartAudit",
    "architecture_parameter_count",
    "architecture_spec",
    "copy_state_dict",
    "evaluate_frozen_validation",
    "identified_density_quadrature_diagnostics",
    "make_warm_started_joint_model",
    "nn_parameter_count",
    "refit_two_step_score",
    "relative_nll_change",
    "seed_torch",
    "select_shared_architecture",
    "select_one_step_with_predictive_validation",
    "select_two_step_architecture",
    "select_two_step_with_predictive_validation",
    "state_checksum",
    "synchronize",
    "train_one_step_for_fixed_epochs",
    "train_one_step_to_convergence",
]
