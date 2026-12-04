"""Monte Carlo validation for GAS-NN models.

The simulated state is log conditional variance,

    f[t + 1] = omega + alpha * 0.5 * (z[t] * psi(z[t]) - 1) + beta * f[t],

where ``psi(z) = -d log p(z) / dz`` and no additional score scaling is
applied.  The module deliberately keeps simulation truth separate from model
inputs: neural estimators are trained on observed, chronologically split
returns, while the latent innovations are used only for recovery diagnostics.

The two one-step variants share one deterministic Adam trajectory.  The
fixed-horizon estimate is a snapshot immediately after update 50; the same
optimizer state then continues until the configured convergence rule or
maximum update budget is reached.  This provides a paired comparison without
duplicated computation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from scipy.integrate import trapezoid
from torch import Tensor

from .gas import GasFitResult, GasModel, NeuralInnovation
from .joint_gas_nn import (
    JointGasNN,
    JointGasNNConfig,
    density_diagnostics_as_floats,
    save_joint_gas_nn,
)
from .score_nn import (
    NegativeLogDensityDerivativeNN,
    ScoreNetworkConfig,
    boundary_penalized_score_matching_loss,
    evaluate_boundary_diagnostics,
    save_score_model,
)


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

DGP_ORDER = ("normal", "student_t")
MODEL_ORDER = (
    "GAS-Normal",
    "GAS-Student-t",
    "GAS-NN-two-step",
    "GAS-NN-one-step-fixed50",
    "GAS-NN-one-step-converged",
)
NEURAL_MODEL_ORDER = MODEL_ORDER[2:]
PARAMETRIC_MODELS = {
    "GAS-Normal": "normal",
    "GAS-Student-t": "student_t",
}


def _default_gas_options() -> dict[str, int | float]:
    return {
        "maxiter": 1_000,
        "ftol": 1e-10,
        "gtol": 1e-6,
        "maxls": 40,
    }


@dataclass(frozen=True)
class SimulationConfig:
    """Scientific, numerical, and execution settings for the simulation."""

    replications: int = 5
    dgps: tuple[str, ...] = DGP_ORDER
    fitting_mode: str = "frozen_protocol"
    base_simulation_seed: int = 20_260_903
    pilot_seed_offset: int = 1_000_000
    nn_seed: int = 1234

    omega_true: float = 0.0
    alpha_true: float = 0.20
    beta_true: float = 0.98
    nu_true: float = 7.0
    burn_in: int = 2_000
    sample_size: int = 6_629
    selection_training_size: int = 4_013
    validation_size: int = 1_259
    final_fit_size: int = 5_272
    test_size: int = 1_357
    estimate_mean: bool = False

    hidden_size: int = 32
    hidden_layers: int = 2
    odd_symmetry: bool = False
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    boundary: float = 40.0
    boundary_threshold: float = 0.01
    boundary_penalty_weight: float = 0.1
    integration_points: int = 40_001

    two_step_selection_max_epochs: int = 1_000
    joint_selection_max_epochs: int = 500
    validation_every: int = 10
    fixed_one_step_epochs: int = 50
    converged_min_epochs: int = 50
    converged_max_epochs: int = 500
    convergence_check_every: int = 10
    convergence_relative_nll_tolerance: float = 1e-5
    convergence_consecutive_checks: int = 3

    device: str = "auto"
    joint_dtype: str = "float64"
    gas_number_of_starts: int = 3
    gas_options: Mapping[str, int | float] = field(
        default_factory=_default_gas_options
    )
    variance_floor: float = 1e-8
    variance_ceiling: float = 1e8
    tail_rate_floor: float = 1e-8
    raw_variance_floor: float = 1e-12

    score_grid_min: float = -6.0
    score_grid_max: float = 6.0
    score_grid_points: int = 1_201
    identified_integral_tolerance: float = 2e-6
    identified_mean_tolerance: float = 2e-6
    identified_variance_tolerance: float = 2e-6
    canonical_mean_nll_crosscheck_tolerance: float = 1e-4
    canonical_log_variance_crosscheck_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        if self.replications < 1:
            raise ValueError("replications must be positive")
        if not self.dgps or any(dgp not in DGP_ORDER for dgp in self.dgps):
            raise ValueError("dgps must contain normal and/or student_t")
        if len(set(self.dgps)) != len(self.dgps):
            raise ValueError("dgps must not contain duplicates")
        if self.fitting_mode not in {"strict", "frozen_protocol"}:
            raise ValueError("fitting_mode must be strict or frozen_protocol")
        if self.alpha_true <= 0 or not math.isfinite(self.alpha_true):
            raise ValueError("alpha_true must be positive and finite")
        if not 0 < self.beta_true < 0.999:
            raise ValueError("beta_true must lie strictly between 0 and 0.999")
        if self.nu_true <= 2:
            raise ValueError("nu_true must exceed two for a finite variance")
        if self.burn_in < 0 or self.sample_size < 2:
            raise ValueError("burn_in must be nonnegative and sample_size >= 2")
        if self.selection_training_size + self.validation_size != self.final_fit_size:
            raise ValueError("training plus validation must equal final_fit_size")
        if self.final_fit_size + self.test_size != self.sample_size:
            raise ValueError("final fit plus test must equal sample_size")
        if self.hidden_size < 1 or self.hidden_layers < 1:
            raise ValueError("neural hidden sizes must be positive")
        if self.odd_symmetry:
            raise ValueError(
                "the primary simulation requires odd_symmetry=False; "
                "add a separate robustness design before enabling it"
            )
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid Adam learning rate or weight decay")
        if self.boundary <= 0 or self.boundary_threshold <= 0:
            raise ValueError("boundary and boundary_threshold must be positive")
        if self.boundary_penalty_weight <= 0:
            raise ValueError("boundary_penalty_weight must be positive")
        if self.integration_points < 1_001 or self.integration_points % 2 == 0:
            raise ValueError("integration_points must be an odd integer >= 1001")
        if min(
            self.two_step_selection_max_epochs,
            self.joint_selection_max_epochs,
            self.validation_every,
            self.fixed_one_step_epochs,
            self.converged_min_epochs,
            self.converged_max_epochs,
            self.convergence_check_every,
            self.convergence_consecutive_checks,
        ) < 1:
            raise ValueError("epoch and convergence counts must be positive")
        if self.fixed_one_step_epochs != 50:
            raise ValueError("the named fixed50 variant must use exactly 50 updates")
        if self.converged_min_epochs < self.fixed_one_step_epochs:
            raise ValueError("converged_min_epochs cannot be below 50")
        if self.converged_max_epochs < self.converged_min_epochs:
            raise ValueError("converged_max_epochs must be >= converged_min_epochs")
        if self.converged_max_epochs % self.convergence_check_every != 0:
            raise ValueError(
                "converged_max_epochs must be divisible by convergence_check_every"
            )
        if self.fixed_one_step_epochs % self.convergence_check_every != 0:
            raise ValueError(
                "fixed_one_step_epochs must be divisible by convergence_check_every"
            )
        if self.convergence_relative_nll_tolerance <= 0:
            raise ValueError("convergence tolerance must be positive")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda")
        if self.joint_dtype not in {"float32", "float64"}:
            raise ValueError("joint_dtype must be float32 or float64")
        if self.gas_number_of_starts < 1:
            raise ValueError("gas_number_of_starts must be positive")
        if not 0 < self.variance_floor < self.variance_ceiling:
            raise ValueError("variance bounds must satisfy 0 < floor < ceiling")
        if not 0 < self.tail_rate_floor < self.boundary_threshold:
            raise ValueError("tail_rate_floor must be below the boundary threshold")
        if self.raw_variance_floor <= 0:
            raise ValueError("raw_variance_floor must be positive")
        if not self.score_grid_min < self.score_grid_max:
            raise ValueError("score grid limits are invalid")
        if self.score_grid_points < 101:
            raise ValueError("score_grid_points must be at least 101")


@dataclass(frozen=True)
class SimulatedGasPath:
    """Retained observations and their known latent simulation truth."""

    dgp: str
    seed: int
    time_index: NDArray[np.int64]
    returns: FloatArray
    innovations: FloatArray
    density_scores: FloatArray
    gas_scores: FloatArray
    log_variance: FloatArray
    conditional_variance: FloatArray
    conditional_volatility: FloatArray
    burn_in: int


@dataclass
class ScoreSelectionResult:
    selected_epoch: int
    best_validation_mean_nll: float
    selected_state: dict[str, Tensor]
    selected_model: NegativeLogDensityDerivativeNN
    history: pd.DataFrame
    training_scale: float
    optimizer_success: bool


@dataclass
class JointSelectionResult:
    selected_epoch: int
    best_validation_mean_nll: float
    history: pd.DataFrame
    optimizer_success: bool


@dataclass(frozen=True)
class FrozenProtocol:
    dgp: str
    pilot_seed: int
    two_step_epochs: int
    two_step_validation_mean_nll: float
    one_step_selected_epoch: int
    one_step_validation_mean_nll: float
    selection_training_count: int
    validation_count: int


@dataclass
class TwoStepFit:
    score_model: NegativeLogDensityDerivativeNN
    gas_model: GasModel
    gas_result: GasFitResult
    selected_epoch: int
    standardization_scale: float
    score_matching_loss: float
    total_training_objective: float
    initialization_checksum: str
    boundary_valid: bool
    optimizer_success: bool
    training_seconds: float


@dataclass
class JointPairTrainingResult:
    initial_score_model: NegativeLogDensityDerivativeNN
    initial_gas_parameters: dict[str, float]
    joint_config: JointGasNNConfig
    initial_state_checksum: str
    fixed_state: dict[str, Tensor] | None
    converged_state: dict[str, Tensor] | None
    fixed_record: dict[str, Any] | None
    converged_record: dict[str, Any] | None
    history: pd.DataFrame
    fixed_runtime_seconds: float
    converged_runtime_seconds: float
    convergence_reached: bool
    convergence_error: str
    criterion_satisfied_at_50: bool


@dataclass
class ReplicationArtifacts:
    truth: pd.DataFrame
    results: pd.DataFrame
    neural_diagnostics: pd.DataFrame
    score_metrics: pd.DataFrame
    density_metrics: pd.DataFrame
    paths: pd.DataFrame
    score_grid: pd.DataFrame
    density_grid: pd.DataFrame
    convergence_history: pd.DataFrame
    selection_history: pd.DataFrame
    failures: pd.DataFrame


def resolve_device(requested: str) -> torch.device:
    """Resolve the configured device without silently changing a CUDA request."""

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


def torch_dtype(name: str) -> torch.dtype:
    return torch.float64 if name == "float64" else torch.float32


def seed_torch(seed: int) -> None:
    """Seed every fresh neural initialization used by the simulation."""

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _copy_state(module: torch.nn.Module) -> dict[str, Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


def _state_checksum(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def true_density_score(
    z: NDArray[np.floating[Any]] | Sequence[float] | float,
    dgp: str,
    *,
    nu: float = 7.0,
) -> FloatArray:
    """Return the repository-sign innovation density score for a DGP."""

    values = np.asarray(z, dtype=np.float64)
    if dgp == "normal":
        return np.asarray(values, dtype=np.float64)
    if dgp == "student_t":
        return np.asarray(
            (nu + 1.0) * values / (nu - 2.0 + np.square(values)),
            dtype=np.float64,
        )
    raise ValueError("dgp must be normal or student_t")


def true_log_density(
    z: NDArray[np.floating[Any]] | Sequence[float] | float,
    dgp: str,
    *,
    nu: float = 7.0,
) -> FloatArray:
    """Return the Normal or standardized Student-t log density."""

    values = np.asarray(z, dtype=np.float64)
    squared = np.square(values)
    if dgp == "normal":
        return np.asarray(-0.5 * (math.log(2.0 * math.pi) + squared))
    if dgp == "student_t":
        log_constant = (
            math.lgamma(0.5 * (nu + 1.0))
            - math.lgamma(0.5 * nu)
            - 0.5 * math.log(math.pi * (nu - 2.0))
        )
        return np.asarray(
            log_constant
            - 0.5 * (nu + 1.0) * np.log1p(squared / (nu - 2.0)),
            dtype=np.float64,
        )
    raise ValueError("dgp must be normal or student_t")


def simulate_gas_dgp(
    dgp: str,
    *,
    seed: int,
    omega: float = 0.0,
    alpha: float = 0.20,
    beta: float = 0.98,
    nu: float = 7.0,
    burn_in: int = 2_000,
    sample_size: int = 6_629,
) -> SimulatedGasPath:
    """Simulate and retain one canonical GAS path after an explicit burn-in."""

    if dgp not in DGP_ORDER:
        raise ValueError("dgp must be normal or student_t")
    if not math.isfinite(omega):
        raise ValueError("omega must be finite")
    if alpha <= 0 or not math.isfinite(alpha):
        raise ValueError("alpha must be positive and finite")
    if not 0 < beta < 1:
        raise ValueError("beta must be strictly between zero and one")
    if dgp == "student_t" and nu <= 2:
        raise ValueError("Student-t nu must exceed two")
    if burn_in < 0 or sample_size < 2:
        raise ValueError("invalid burn-in or retained sample size")

    total_size = burn_in + sample_size
    rng = np.random.default_rng(seed)
    if dgp == "normal":
        innovations = rng.standard_normal(total_size).astype(np.float64)
    else:
        innovations = (
            math.sqrt((nu - 2.0) / nu)
            * rng.standard_t(nu, size=total_size)
        ).astype(np.float64)

    density_scores = true_density_score(innovations, dgp, nu=nu)
    gas_scores = 0.5 * (innovations * density_scores - 1.0)
    log_variance = np.empty(total_size, dtype=np.float64)
    conditional_variance = np.empty(total_size, dtype=np.float64)
    returns = np.empty(total_size, dtype=np.float64)
    log_variance[0] = omega / (1.0 - beta)

    for time_index in range(total_size):
        conditional_variance[time_index] = math.exp(log_variance[time_index])
        returns[time_index] = (
            math.sqrt(conditional_variance[time_index])
            * innovations[time_index]
        )
        if time_index + 1 < total_size:
            log_variance[time_index + 1] = (
                omega
                + alpha * gas_scores[time_index]
                + beta * log_variance[time_index]
            )

    retained = slice(burn_in, total_size)
    arrays = (
        innovations[retained],
        density_scores[retained],
        gas_scores[retained],
        log_variance[retained],
        conditional_variance[retained],
        returns[retained],
    )
    if not all(np.all(np.isfinite(values)) for values in arrays):
        raise FloatingPointError("simulated truth contains a non-finite value")
    if not np.all(conditional_variance[retained] > 0):
        raise FloatingPointError("simulated conditional variance is not positive")

    return SimulatedGasPath(
        dgp=dgp,
        seed=int(seed),
        time_index=np.arange(1, sample_size + 1, dtype=np.int64),
        returns=np.asarray(returns[retained], dtype=np.float64),
        innovations=np.asarray(innovations[retained], dtype=np.float64),
        density_scores=np.asarray(density_scores[retained], dtype=np.float64),
        gas_scores=np.asarray(gas_scores[retained], dtype=np.float64),
        log_variance=np.asarray(log_variance[retained], dtype=np.float64),
        conditional_variance=np.asarray(
            conditional_variance[retained], dtype=np.float64
        ),
        conditional_volatility=np.sqrt(
            np.asarray(conditional_variance[retained], dtype=np.float64)
        ),
        burn_in=burn_in,
    )


def _model_mean_and_returns(
    path: SimulatedGasPath,
    config: SimulationConfig,
) -> dict[str, Any]:
    """Apply the common known-zero or optional fixed-mean convention."""

    train_end = config.selection_training_size
    fit_end = config.final_fit_size
    raw = path.returns
    selection_mean = float(np.mean(raw[:train_end])) if config.estimate_mean else 0.0
    final_mean = float(np.mean(raw[:fit_end])) if config.estimate_mean else 0.0
    return {
        "selection_mean": selection_mean,
        "final_mean": final_mean,
        "selection_training_returns": raw[:train_end] - selection_mean,
        "selection_validation_returns": raw[train_end:fit_end] - selection_mean,
        "final_fit_returns": raw[:fit_end] - final_mean,
        "test_returns": raw[fit_end:] - final_mean,
    }


def _rms(values: FloatArray) -> float:
    scale = float(np.sqrt(np.mean(np.square(values))))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("a positive finite full-sample scale is required")
    return scale


def _score_model(config: SimulationConfig, device: torch.device) -> NegativeLogDensityDerivativeNN:
    return NegativeLogDensityDerivativeNN(
        ScoreNetworkConfig(
            hidden_size=config.hidden_size,
            hidden_layers=config.hidden_layers,
            odd_symmetry=config.odd_symmetry,
        )
    ).to(device=device, dtype=torch.float32)


def _raw_density_mean_nll(
    model: NegativeLogDensityDerivativeNN,
    values: FloatArray,
    config: SimulationConfig,
) -> tuple[float, float, float]:
    """Evaluate the normalized raw density without affine identification."""

    try:
        innovation = NeuralInnovation(
            model,
            integration_limit=config.boundary,
            integration_points=config.integration_points,
            standardize=False,
        )
        contributions = np.fromiter(
            (-innovation.logpdf_scalar(float(value)) for value in values),
            dtype=np.float64,
            count=values.size,
        )
        mean_nll = float(np.mean(contributions))
        if not math.isfinite(mean_nll):
            return math.inf, math.nan, math.nan
        return mean_nll, innovation.raw_mean, innovation.raw_variance
    except (FloatingPointError, OverflowError, ValueError):
        return math.inf, math.nan, math.nan


def select_two_step_epoch(
    training_returns: FloatArray,
    validation_returns: FloatArray,
    *,
    config: SimulationConfig,
    device: torch.device,
) -> ScoreSelectionResult:
    """Select the strict lowest boundary-valid raw-density validation NLL."""

    training_scale = _rms(training_returns)
    standardized_training = training_returns / training_scale
    standardized_validation = validation_returns / training_scale
    seed_torch(config.nn_seed)
    model = _score_model(config, device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    training_tensor = torch.as_tensor(
        standardized_training,
        dtype=torch.float32,
        device=device,
    )
    history: list[dict[str, Any]] = []
    best_nll = math.inf
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None

    for epoch in range(1, config.two_step_selection_max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, matching_loss, _, _ = boundary_penalized_score_matching_loss(
            model,
            training_tensor,
            boundary=config.boundary,
            threshold=config.boundary_threshold,
            penalty_weight=config.boundary_penalty_weight,
        )
        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                f"non-finite two-step selection objective at epoch {epoch}"
            )
        total_loss.backward()
        _assert_finite_gradients(model, epoch)
        optimizer.step()

        if epoch % config.validation_every != 0 and epoch != config.two_step_selection_max_epochs:
            continue
        model.eval()
        diagnostics = evaluate_boundary_diagnostics(
            model,
            boundary=config.boundary,
            threshold=config.boundary_threshold,
        )
        validation_nll, raw_mean, raw_variance = _raw_density_mean_nll(
            model,
            standardized_validation,
            config,
        )
        record = {
            "epoch": epoch,
            "training_score_matching_loss": float(matching_loss.detach().cpu()),
            "training_total_objective": float(total_loss.detach().cpu()),
            "validation_raw_density_mean_nll": validation_nll,
            "raw_density_mean": raw_mean,
            "raw_density_variance": raw_variance,
            "psi_left": diagnostics.psi_left,
            "psi_right": diagnostics.psi_right,
            "penalty_left": diagnostics.penalty_left,
            "penalty_right": diagnostics.penalty_right,
            "weighted_boundary_penalty": (
                config.boundary_penalty_weight
                * diagnostics.penalty_total_unweighted
            ),
            "boundary_valid": diagnostics.boundary_valid,
        }
        history.append(record)
        if diagnostics.boundary_valid and validation_nll < best_nll:
            best_nll = validation_nll
            best_epoch = epoch
            best_state = _copy_state(model)

    if best_state is None:
        raise RuntimeError(
            "two-step selection produced no boundary-valid normalizable checkpoint"
        )
    model.load_state_dict(best_state)
    model.eval()
    return ScoreSelectionResult(
        selected_epoch=best_epoch,
        best_validation_mean_nll=best_nll,
        selected_state=best_state,
        selected_model=model,
        history=pd.DataFrame(history),
        training_scale=training_scale,
        optimizer_success=True,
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


def _joint_config(config: SimulationConfig) -> JointGasNNConfig:
    return JointGasNNConfig(
        boundary=config.boundary,
        integration_points=config.integration_points,
        boundary_threshold=config.boundary_threshold,
        boundary_penalty_weight=config.boundary_penalty_weight,
        tail_rate_floor=config.tail_rate_floor,
        raw_variance_floor=config.raw_variance_floor,
        variance_floor=config.variance_floor,
        variance_ceiling=config.variance_ceiling,
    )


def _make_joint_model(
    score_model: NegativeLogDensityDerivativeNN,
    gas_parameters: Mapping[str, float],
    *,
    config: SimulationConfig,
    device: torch.device,
) -> JointGasNN:
    score_copy = copy.deepcopy(score_model).to(
        device=device,
        dtype=torch_dtype(config.joint_dtype),
    )
    return JointGasNN(
        score_copy,
        initial_gas_parameters=gas_parameters,
        config=_joint_config(config),
    ).to(device=device, dtype=torch_dtype(config.joint_dtype))


def _joint_optimizer(
    model: JointGasNN,
    config: SimulationConfig,
) -> torch.optim.Adam:
    return torch.optim.Adam(
        [
            {
                "params": list(model.score_model.parameters()),
                "lr": config.learning_rate,
                "weight_decay": config.weight_decay,
            },
            {
                "params": list(model.gas_raw_parameters),
                "lr": config.learning_rate,
                "weight_decay": 0.0,
            },
        ]
    )


def _parameter_vector(model: torch.nn.Module) -> Tensor:
    return torch.cat(
        [parameter.detach().reshape(-1).cpu() for parameter in model.parameters()]
    )


def _gradient_norm(model: torch.nn.Module) -> float:
    squared_norm = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            squared_norm += float(
                torch.sum(parameter.grad.detach().double().square()).cpu()
            )
    return math.sqrt(squared_norm)


def _joint_checkpoint_record(
    model: JointGasNN,
    returns: Tensor,
    *,
    initial_variance: float,
    epoch: int,
    gradient_norm: float,
    previous_parameter_vector: Tensor | None,
    previous_nll: float | None,
    elapsed_seconds: float,
    config: SimulationConfig,
) -> tuple[dict[str, Any], Tensor]:
    model.eval()
    with torch.no_grad():
        evaluation = model.evaluate(returns, initial_variance=initial_variance)
        density = density_diagnostics_as_floats(
            evaluation.density,
            boundary_threshold=config.boundary_threshold,
            boundary_penalty_weight=config.boundary_penalty_weight,
        )
        data_total_nll = -float(
            evaluation.loglikelihood_contributions.sum().detach().cpu()
        )
        data_mean_nll = data_total_nll / int(returns.numel())
        variance_hits = int(evaluation.variance_bound_hits.sum().detach().cpu())
        path_finite = bool(
            torch.all(torch.isfinite(evaluation.log_variance)).detach().cpu()
            and torch.all(torch.isfinite(evaluation.conditional_variance)).detach().cpu()
            and torch.all(evaluation.conditional_variance > 0).detach().cpu()
        )
    current_vector = _parameter_vector(model)
    parameter_change = (
        math.nan
        if previous_parameter_vector is None
        else float(torch.linalg.vector_norm(current_vector - previous_parameter_vector))
    )
    parameter_norm = float(torch.linalg.vector_norm(current_vector))
    relative_parameter_change = (
        math.nan
        if previous_parameter_vector is None
        else parameter_change
        / max(float(torch.linalg.vector_norm(previous_parameter_vector)), 1.0)
    )
    relative_nll_change = (
        math.nan
        if previous_nll is None
        else abs(data_mean_nll - previous_nll) / max(abs(previous_nll), 1.0)
    )
    finite_c = math.isfinite(float(density["raw_C"])) and float(density["raw_C"]) > 0
    finite_raw_variance = (
        math.isfinite(float(density["raw_variance_a2"]))
        and float(density["raw_variance_a2"]) > 0
    )
    validity = bool(
        math.isfinite(data_total_nll)
        and path_finite
        and finite_c
        and finite_raw_variance
        and bool(density["boundary_valid"])
        and int(density["tail_safeguard_hit_count"]) == 0
        and int(density["raw_variance_safeguard_hit_count"]) == 0
        and variance_hits == 0
    )
    parameters = model.constrained_parameters_as_floats()
    record: dict[str, Any] = {
        "epoch": epoch,
        "data_total_nll": data_total_nll,
        "data_mean_nll": data_mean_nll,
        "penalty_left": density["penalty_left"],
        "penalty_right": density["penalty_right"],
        "weighted_boundary_penalty": density["weighted_boundary_penalty"],
        "optimization_objective": (
            data_mean_nll + float(density["weighted_boundary_penalty"])
        ),
        "raw_C": density["raw_C"],
        "raw_log_C": density["raw_log_C"],
        "raw_mean_m": density["raw_mean_m"],
        "raw_variance_a2": density["raw_variance_a2"],
        "raw_std_a": density["raw_std_a"],
        "psi_left": density["psi_left"],
        "psi_right": density["psi_right"],
        "boundary_valid": density["boundary_valid"],
        "tail_safeguard_hit_count": density["tail_safeguard_hit_count"],
        "raw_variance_safeguard_hit_count": density[
            "raw_variance_safeguard_hit_count"
        ],
        "variance_bound_hit_count": variance_hits,
        "finite_C": finite_c,
        "finite_raw_variance": finite_raw_variance,
        "path_finite": path_finite,
        "validity_checks_passed": validity,
        "gradient_norm": gradient_norm,
        "parameter_norm": parameter_norm,
        "parameter_change_norm": parameter_change,
        "relative_parameter_change": relative_parameter_change,
        "relative_nll_change": relative_nll_change,
        "elapsed_seconds": elapsed_seconds,
        **parameters,
    }
    return record, current_vector


def select_joint_epoch(
    score_model: NegativeLogDensityDerivativeNN,
    initial_gas_parameters: Mapping[str, float],
    training_returns: FloatArray,
    validation_returns: FloatArray,
    *,
    config: SimulationConfig,
    device: torch.device,
) -> JointSelectionResult:
    """Run current sequential validation and select strict data mean NLL."""

    model = _make_joint_model(
        score_model,
        initial_gas_parameters,
        config=config,
        device=device,
    )
    optimizer = _joint_optimizer(model, config)
    dtype = torch_dtype(config.joint_dtype)
    training_tensor = torch.as_tensor(training_returns, dtype=dtype, device=device)
    combined_tensor = torch.as_tensor(
        np.concatenate((training_returns, validation_returns)),
        dtype=dtype,
        device=device,
    )
    initial_variance = float(np.mean(np.square(training_returns)))
    history: list[dict[str, Any]] = []
    best_epoch = 0
    best_validation_nll = math.inf

    for epoch in range(1, config.joint_selection_max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = model.likelihood_totals(
            training_tensor,
            initial_variance=initial_variance,
        )
        weighted_penalty = (
            config.boundary_penalty_weight * totals.density.boundary_penalty
        )
        objective = totals.data_mean_nll + weighted_penalty
        if not torch.isfinite(objective):
            raise FloatingPointError(
                f"non-finite one-step selection objective at epoch {epoch}"
            )
        objective.backward()
        _assert_finite_gradients(model, epoch)
        optimizer.step()

        if epoch % config.validation_every != 0 and epoch != config.joint_selection_max_epochs:
            continue
        model.eval()
        with torch.no_grad():
            evaluation = model.evaluate(
                combined_tensor,
                initial_variance=initial_variance,
            )
            density = density_diagnostics_as_floats(
                evaluation.density,
                boundary_threshold=config.boundary_threshold,
                boundary_penalty_weight=config.boundary_penalty_weight,
            )
            train_ll = evaluation.loglikelihood_contributions[
                : config.selection_training_size
            ]
            validation_ll = evaluation.loglikelihood_contributions[
                config.selection_training_size :
            ]
            train_mean_nll = -float(train_ll.mean().detach().cpu())
            validation_mean_nll = -float(validation_ll.mean().detach().cpu())
            variance_hits = int(
                evaluation.variance_bound_hits.sum().detach().cpu()
            )
        valid = bool(
            math.isfinite(validation_mean_nll)
            and bool(density["boundary_valid"])
            and int(density["tail_safeguard_hit_count"]) == 0
            and int(density["raw_variance_safeguard_hit_count"]) == 0
            and variance_hits == 0
        )
        record = {
            "epoch": epoch,
            "training_data_mean_nll": train_mean_nll,
            "validation_data_mean_nll": validation_mean_nll,
            "weighted_boundary_penalty": density["weighted_boundary_penalty"],
            "boundary_valid": density["boundary_valid"],
            "tail_safeguard_hit_count": density["tail_safeguard_hit_count"],
            "raw_variance_safeguard_hit_count": density[
                "raw_variance_safeguard_hit_count"
            ],
            "variance_bound_hit_count": variance_hits,
            "validity_checks_passed": valid,
            **model.constrained_parameters_as_floats(),
        }
        history.append(record)
        if valid and validation_mean_nll < best_validation_nll:
            best_epoch = epoch
            best_validation_nll = validation_mean_nll

    if best_epoch == 0:
        raise RuntimeError(
            "one-step selection produced no density/GAS-valid validation checkpoint"
        )
    return JointSelectionResult(
        selected_epoch=best_epoch,
        best_validation_mean_nll=best_validation_nll,
        history=pd.DataFrame(history),
        optimizer_success=True,
    )


def fit_two_step_model(
    returns: FloatArray,
    *,
    selected_epoch: int,
    config: SimulationConfig,
    device: torch.device,
) -> TwoStepFit:
    """Reinitialize, refit on all pre-OOS data, and estimate GAS parameters."""

    standardization_scale = _rms(returns)
    standardized = returns / standardization_scale
    seed_torch(config.nn_seed)
    model = _score_model(config, device)
    initialization_checksum = _state_checksum(model)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    values = torch.as_tensor(standardized, dtype=torch.float32, device=device)

    _synchronize(device)
    started = time.perf_counter()
    for epoch in range(1, selected_epoch + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, matching_loss, _, _ = boundary_penalized_score_matching_loss(
            model,
            values,
            boundary=config.boundary,
            threshold=config.boundary_threshold,
            penalty_weight=config.boundary_penalty_weight,
        )
        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                f"non-finite final two-step objective at epoch {epoch}"
            )
        total_loss.backward()
        _assert_finite_gradients(model, epoch)
        optimizer.step()
    _synchronize(device)
    score_training_seconds = time.perf_counter() - started

    model.eval()
    with torch.enable_grad():
        final_total, final_matching, _, _ = boundary_penalized_score_matching_loss(
            model,
            values,
            boundary=config.boundary,
            threshold=config.boundary_threshold,
            penalty_weight=config.boundary_penalty_weight,
        )
    boundary = evaluate_boundary_diagnostics(
        model,
        boundary=config.boundary,
        threshold=config.boundary_threshold,
    )
    gas_model = GasModel(
        "neural",
        score_model=model,
        variance_floor=config.variance_floor,
        variance_ceiling=config.variance_ceiling,
        integration_limit=config.boundary,
        integration_points=config.integration_points,
        standardize_neural_density=True,
    )
    gas_started = time.perf_counter()
    gas_result = gas_model.fit(
        returns,
        number_of_starts=config.gas_number_of_starts,
        options=config.gas_options,
    )
    total_seconds = score_training_seconds + (time.perf_counter() - gas_started)
    return TwoStepFit(
        score_model=model,
        gas_model=gas_model,
        gas_result=gas_result,
        selected_epoch=selected_epoch,
        standardization_scale=standardization_scale,
        score_matching_loss=float(final_matching.detach().cpu()),
        total_training_objective=float(final_total.detach().cpu()),
        initialization_checksum=initialization_checksum,
        boundary_valid=boundary.boundary_valid,
        optimizer_success=True,
        training_seconds=total_seconds,
    )


def train_joint_pair(
    score_model: NegativeLogDensityDerivativeNN,
    initial_gas_parameters: Mapping[str, float],
    returns: FloatArray,
    *,
    config: SimulationConfig,
    device: torch.device,
) -> JointPairTrainingResult:
    """Train fixed50 and converged variants along one paired Adam trajectory."""

    model = _make_joint_model(
        score_model,
        initial_gas_parameters,
        config=config,
        device=device,
    )
    initial_checksum = _state_checksum(model)
    optimizer = _joint_optimizer(model, config)
    dtype = torch_dtype(config.joint_dtype)
    returns_tensor = torch.as_tensor(returns, dtype=dtype, device=device)
    initial_variance = float(np.mean(np.square(returns)))

    initial_record, previous_vector = _joint_checkpoint_record(
        model,
        returns_tensor,
        initial_variance=initial_variance,
        epoch=0,
        gradient_norm=math.nan,
        previous_parameter_vector=None,
        previous_nll=None,
        elapsed_seconds=0.0,
        config=config,
    )
    initial_record.update(
        {
            "convergence_check_passed": False,
            "consecutive_convergence_checks": 0,
            "convergence_triggered": False,
            "state_checksum": initial_checksum,
        }
    )
    history = [initial_record]
    previous_nll = float(initial_record["data_mean_nll"])
    consecutive_checks = 0
    fixed_state: dict[str, Tensor] | None = None
    fixed_record: dict[str, Any] | None = None
    fixed_runtime = math.nan
    converged_state: dict[str, Tensor] | None = None
    converged_record: dict[str, Any] | None = None
    convergence_reached = False
    convergence_error = ""
    criterion_satisfied_at_50 = False
    last_checkpoint_state = _copy_state(model)
    last_checkpoint_record = dict(initial_record)

    _synchronize(device)
    started = time.perf_counter()
    for epoch in range(1, config.converged_max_epochs + 1):
        try:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            totals = model.likelihood_totals(
                returns_tensor,
                initial_variance=initial_variance,
            )
            weighted_penalty = (
                config.boundary_penalty_weight * totals.density.boundary_penalty
            )
            objective = totals.data_mean_nll + weighted_penalty
            if not torch.isfinite(objective):
                raise FloatingPointError(
                    f"non-finite joint objective at epoch {epoch}"
                )
            objective.backward()
            _assert_finite_gradients(model, epoch)
            gradient_norm = _gradient_norm(model)
            optimizer.step()
        except Exception as error:  # preserve any valid prefix of the paired fit
            convergence_error = f"{type(error).__name__}: {error}"
            break

        should_check = (
            epoch % config.convergence_check_every == 0
            or epoch == config.fixed_one_step_epochs
            or epoch == config.converged_max_epochs
        )
        if not should_check:
            continue

        _synchronize(device)
        elapsed = time.perf_counter() - started
        try:
            record, current_vector = _joint_checkpoint_record(
                model,
                returns_tensor,
                initial_variance=initial_variance,
                epoch=epoch,
                gradient_norm=gradient_norm,
                previous_parameter_vector=previous_vector,
                previous_nll=previous_nll,
                elapsed_seconds=elapsed,
                config=config,
            )
        except Exception as error:
            convergence_error = f"{type(error).__name__}: {error}"
            break

        check_passed = bool(
            record["validity_checks_passed"]
            and math.isfinite(float(record["relative_nll_change"]))
            and float(record["relative_nll_change"])
            < config.convergence_relative_nll_tolerance
        )
        consecutive_checks = consecutive_checks + 1 if check_passed else 0
        convergence_triggered = bool(
            epoch >= config.converged_min_epochs
            and consecutive_checks >= config.convergence_consecutive_checks
        )
        state_checksum = _state_checksum(model)
        record.update(
            {
                "convergence_check_passed": check_passed,
                "consecutive_convergence_checks": consecutive_checks,
                "convergence_triggered": convergence_triggered,
                "state_checksum": state_checksum,
            }
        )
        history.append(record)
        last_checkpoint_state = _copy_state(model)
        last_checkpoint_record = dict(record)

        if epoch == config.fixed_one_step_epochs:
            fixed_state = _copy_state(model)
            fixed_record = dict(record)
            fixed_runtime = elapsed
            criterion_satisfied_at_50 = convergence_triggered

        previous_vector = current_vector
        previous_nll = float(record["data_mean_nll"])
        if convergence_triggered:
            convergence_reached = True
            converged_state = _copy_state(model)
            converged_record = dict(record)
            break

    _synchronize(device)
    total_runtime = time.perf_counter() - started
    if fixed_state is not None and converged_state is None:
        converged_state = last_checkpoint_state
        converged_record = last_checkpoint_record
    return JointPairTrainingResult(
        initial_score_model=copy.deepcopy(score_model).to(device="cpu"),
        initial_gas_parameters=dict(initial_gas_parameters),
        joint_config=_joint_config(config),
        initial_state_checksum=initial_checksum,
        fixed_state=fixed_state,
        converged_state=converged_state,
        fixed_record=fixed_record,
        converged_record=converged_record,
        history=pd.DataFrame(history),
        fixed_runtime_seconds=fixed_runtime,
        converged_runtime_seconds=total_runtime,
        convergence_reached=convergence_reached,
        convergence_error=convergence_error,
        criterion_satisfied_at_50=criterion_satisfied_at_50,
    )


def restore_joint_model(
    training: JointPairTrainingResult,
    state: Mapping[str, Tensor],
    *,
    config: SimulationConfig,
    device: torch.device,
) -> JointGasNN:
    """Rebuild one joint snapshot without relying on optimizer-side state."""

    model = _make_joint_model(
        training.initial_score_model,
        training.initial_gas_parameters,
        config=config,
        device=device,
    )
    model.load_state_dict(state)
    model.eval()
    return model


def density_moments(innovation: NeuralInnovation) -> dict[str, float]:
    """Integrate an innovation density including its analytical tails."""

    grid = innovation.grid
    density = np.exp(innovation._logpdf_grid)
    left_rate = -innovation._left_score
    right_rate = innovation._right_score
    left_mass = density[0] / left_rate
    right_mass = density[-1] / right_rate
    total_mass = trapezoid(density, grid) + left_mass + right_mass
    first_moment = (
        trapezoid(grid * density, grid)
        + density[0] * (grid[0] / left_rate - 1.0 / left_rate**2)
        + density[-1] * (grid[-1] / right_rate + 1.0 / right_rate**2)
    )
    second_moment = (
        trapezoid(np.square(grid) * density, grid)
        + density[0]
        * (
            grid[0] ** 2 / left_rate
            - 2.0 * grid[0] / left_rate**2
            + 2.0 / left_rate**3
        )
        + density[-1]
        * (
            grid[-1] ** 2 / right_rate
            + 2.0 * grid[-1] / right_rate**2
            + 2.0 / right_rate**3
        )
    )
    mean = first_moment / total_mass
    variance = second_moment / total_mass - mean**2
    return {
        "integral": float(total_mass),
        "mean": float(mean),
        "variance": float(variance),
    }


def neural_density_diagnostics(
    model_name: str,
    score_model: NegativeLogDensityDerivativeNN,
    *,
    dgp: str,
    replication_id: int,
    config: SimulationConfig,
    joint_record: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], NeuralInnovation]:
    """Compute independent raw and identified neural-density diagnostics."""

    raw = NeuralInnovation(
        score_model,
        integration_limit=config.boundary,
        integration_points=config.integration_points,
        standardize=False,
    )
    identified = NeuralInnovation(
        score_model,
        integration_limit=config.boundary,
        integration_points=config.integration_points,
        standardize=True,
    )
    psi_left, psi_right = (
        float(value)
        for value in raw.unstandardized_score(
            np.asarray([-config.boundary, config.boundary], dtype=np.float64)
        )
    )
    penalty_left = max(0.0, config.boundary_threshold + psi_left) ** 2
    penalty_right = max(0.0, config.boundary_threshold - psi_right) ** 2
    moments = density_moments(identified)
    tail_hits = int((joint_record or {}).get("tail_safeguard_hit_count", 0))
    raw_variance_hits = int(
        (joint_record or {}).get("raw_variance_safeguard_hit_count", 0)
    )
    row = {
        "dgp": dgp,
        "replication_id": replication_id,
        "model": model_name,
        "raw_density_C": raw.normalizer,
        "raw_density_log_C": raw.log_normalizer,
        "raw_density_mean_m": raw.raw_mean,
        "raw_density_variance_a2": raw.raw_variance,
        "raw_density_std_a": raw.raw_standard_deviation,
        "identification_m": identified.location,
        "identification_a": identified.scale,
        "psi_at_minus_B": psi_left,
        "psi_at_plus_B": psi_right,
        "penalty_left": penalty_left,
        "penalty_right": penalty_right,
        "unweighted_boundary_penalty": penalty_left + penalty_right,
        "weighted_boundary_penalty": config.boundary_penalty_weight
        * (penalty_left + penalty_right),
        "left_boundary_valid": psi_left <= -config.boundary_threshold,
        "right_boundary_valid": psi_right >= config.boundary_threshold,
        "boundary_valid": (
            psi_left <= -config.boundary_threshold
            and psi_right >= config.boundary_threshold
        ),
        "finite_C": math.isfinite(raw.normalizer) and raw.normalizer > 0,
        "finite_raw_variance": (
            math.isfinite(raw.raw_variance) and raw.raw_variance > 0
        ),
        "tail_safeguard_hit_count": tail_hits,
        "raw_variance_safeguard_hit_count": raw_variance_hits,
        "identified_density_integral": moments["integral"],
        "identified_density_mean": moments["mean"],
        "identified_density_variance": moments["variance"],
        "identified_integral_valid": np.isclose(
            moments["integral"],
            1.0,
            atol=config.identified_integral_tolerance,
            rtol=0.0,
        ),
        "identified_mean_valid": np.isclose(
            moments["mean"],
            0.0,
            atol=config.identified_mean_tolerance,
            rtol=0.0,
        ),
        "identified_variance_valid": np.isclose(
            moments["variance"],
            1.0,
            atol=config.identified_variance_tolerance,
            rtol=0.0,
        ),
    }
    row["identified_density_valid"] = bool(
        row["boundary_valid"]
        and row["finite_C"]
        and row["finite_raw_variance"]
        and tail_hits == 0
        and raw_variance_hits == 0
        and row["identified_integral_valid"]
        and row["identified_mean_valid"]
        and row["identified_variance_valid"]
    )
    return row, identified


def neural_recovery_metrics(
    model_name: str,
    innovation: NeuralInnovation,
    *,
    dgp: str,
    replication_id: int,
    config: SimulationConfig,
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compare an identified neural score and density with simulation truth."""

    grid = np.linspace(
        config.score_grid_min,
        config.score_grid_max,
        config.score_grid_points,
        dtype=np.float64,
    )
    psi_true = true_density_score(grid, dgp, nu=config.nu_true)
    psi_hat = innovation.score(grid)
    density_true = np.exp(true_log_density(grid, dgp, nu=config.nu_true))
    density_hat = np.fromiter(
        (math.exp(innovation.logpdf_scalar(float(value))) for value in grid),
        dtype=np.float64,
        count=grid.size,
    )
    score_error = psi_hat - psi_true
    density_error = density_hat - density_true
    score_row = {
        "dgp": dgp,
        "replication_id": replication_id,
        "model": model_name,
        "grid_min": config.score_grid_min,
        "grid_max": config.score_grid_max,
        "grid_points": config.score_grid_points,
        "score_mse": float(np.mean(np.square(score_error))),
        "score_max_abs_error": float(np.max(np.abs(score_error))),
        "score_integrated_squared_error": float(
            trapezoid(np.square(score_error), grid)
        ),
    }
    density_row = {
        "dgp": dgp,
        "replication_id": replication_id,
        "model": model_name,
        "grid_min": config.score_grid_min,
        "grid_max": config.score_grid_max,
        "grid_points": config.score_grid_points,
        "density_mse": float(np.mean(np.square(density_error))),
        "density_integrated_squared_error": float(
            trapezoid(np.square(density_error), grid)
        ),
    }
    score_grid = pd.DataFrame(
        {
            "dgp": dgp,
            "replication_id": replication_id,
            "z": grid,
            "model": model_name,
            "score": psi_hat,
            "true_score": psi_true,
        }
    )
    density_grid = pd.DataFrame(
        {
            "dgp": dgp,
            "replication_id": replication_id,
            "z": grid,
            "model": model_name,
            "density": density_hat,
            "true_density": density_true,
        }
    )
    return score_row, density_row, score_grid, density_grid


def canonical_joint_result(
    joint_model: JointGasNN,
    returns: FloatArray,
    *,
    config: SimulationConfig,
    device: torch.device,
) -> tuple[
    GasModel,
    GasFitResult,
    NegativeLogDensityDerivativeNN,
    dict[str, Any],
]:
    """Convert a joint snapshot to the canonical NumPy filter and cross-check it."""

    dtype = torch_dtype(config.joint_dtype)
    returns_tensor = torch.as_tensor(returns, dtype=dtype, device=device)
    initial_variance = float(np.mean(np.square(returns)))
    joint_model.eval()
    with torch.no_grad():
        joint_evaluation = joint_model.evaluate(
            returns_tensor,
            initial_variance=initial_variance,
        )
    score_copy = copy.deepcopy(joint_model.score_model).to(
        device="cpu", dtype=torch.float64
    )
    score_copy.eval()
    parameters = joint_model.constrained_parameters_as_floats()
    gas_model = GasModel(
        "neural",
        score_model=score_copy,
        variance_floor=config.variance_floor,
        variance_ceiling=config.variance_ceiling,
        integration_limit=config.boundary,
        integration_points=config.integration_points,
        standardize_neural_density=True,
    )
    result = gas_model.filter(returns, parameters=parameters)
    joint_f = joint_evaluation.log_variance.detach().cpu().numpy()
    joint_mean_nll = -float(
        joint_evaluation.loglikelihood_contributions.mean().detach().cpu()
    )
    canonical_mean_nll = result.negative_loglikelihood / len(returns)
    crosscheck = {
        "joint_data_mean_nll": joint_mean_nll,
        "canonical_data_mean_nll": canonical_mean_nll,
        "mean_nll_absolute_difference": abs(
            joint_mean_nll - canonical_mean_nll
        ),
        "log_variance_max_absolute_difference": float(
            np.max(np.abs(joint_f - result.log_variance))
        ),
    }
    crosscheck["crosscheck_passed"] = bool(
        crosscheck["mean_nll_absolute_difference"]
        <= config.canonical_mean_nll_crosscheck_tolerance
        and crosscheck["log_variance_max_absolute_difference"]
        <= config.canonical_log_variance_crosscheck_tolerance
    )
    return gas_model, result, score_copy, crosscheck


def _safe_correlation(left: FloatArray, right: FloatArray) -> float:
    if left.size != right.size or left.size < 2:
        return math.nan
    if np.std(left) <= 0 or np.std(right) <= 0:
        return math.nan
    return float(np.corrcoef(left, right)[0, 1])


def latent_recovery_metrics(
    estimated_variance: FloatArray,
    true_variance: FloatArray,
) -> dict[str, float]:
    """Evaluate volatility and variance paths against latent truth."""

    if estimated_variance.shape != true_variance.shape:
        raise ValueError("estimated and true variance paths must have equal shape")
    if not np.all(np.isfinite(estimated_variance)) or not np.all(
        estimated_variance > 0
    ):
        raise ValueError("estimated variances must be finite and positive")
    if not np.all(np.isfinite(true_variance)) or not np.all(true_variance > 0):
        raise ValueError("true variances must be finite and positive")
    estimated_volatility = np.sqrt(estimated_variance)
    true_volatility = np.sqrt(true_variance)
    volatility_error = estimated_volatility - true_volatility
    variance_error = estimated_variance - true_variance
    return {
        "volatility_rmse": float(np.sqrt(np.mean(np.square(volatility_error)))),
        "volatility_mae": float(np.mean(np.abs(volatility_error))),
        "volatility_correlation": _safe_correlation(
            estimated_volatility, true_volatility
        ),
        "variance_rmse": float(np.sqrt(np.mean(np.square(variance_error)))),
        "variance_mae": float(np.mean(np.abs(variance_error))),
        "variance_correlation": _safe_correlation(
            estimated_variance, true_variance
        ),
        "variance_qlike": float(
            np.mean(np.log(estimated_variance) + true_variance / estimated_variance)
        ),
    }


def evaluate_fitted_model(
    model_name: str,
    gas_model: GasModel,
    fit_result: GasFitResult,
    simulated: SimulatedGasPath,
    model_returns: Mapping[str, Any],
    *,
    replication_id: int,
    dgp_seed: int,
    selected_epoch: int | None,
    final_epoch: int | None,
    optimizer_success: bool,
    optimizer_message: str,
    training_success: bool,
    runtime_seconds: float,
    convergence_reached: bool | None,
    failure_reason: str,
    config: SimulationConfig,
    extras: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate one fitted model in-sample and over the fixed-parameter OOS block."""

    fit_size = config.final_fit_size
    test_size = config.test_size
    if fit_result.log_variance.size != fit_size:
        raise AssertionError("fitted path does not contain exactly 5,272 states")
    forecast = gas_model.forecast_from_result(
        model_returns["test_returns"],
        fit_result,
    )
    if forecast.log_variance.size != test_size:
        raise AssertionError("forecast path does not contain exactly 1,357 states")

    in_sample = latent_recovery_metrics(
        fit_result.conditional_variance,
        simulated.conditional_variance[:fit_size],
    )
    out_of_sample = latent_recovery_metrics(
        forecast.conditional_variance,
        simulated.conditional_variance[fit_size:],
    )
    finite_nll = bool(
        math.isfinite(fit_result.negative_loglikelihood)
        and math.isfinite(forecast.negative_loglikelihood)
    )
    path_valid = bool(
        np.all(np.isfinite(fit_result.conditional_variance))
        and np.all(fit_result.conditional_variance > 0)
        and np.all(np.isfinite(forecast.conditional_variance))
        and np.all(forecast.conditional_variance > 0)
    )
    total_variance_hits = (
        fit_result.variance_bound_hit_count + forecast.variance_bound_hit_count
    )
    analysis_eligible = bool(
        optimizer_success
        and training_success
        and finite_nll
        and path_valid
        and total_variance_hits == 0
        and not failure_reason
    )
    parameters = fit_result.parameters
    omega_hat = float(parameters["omega"])
    alpha_hat = float(parameters["alpha"])
    beta_hat = float(parameters["beta"])
    nu_hat = float(parameters.get("degrees_of_freedom", math.nan))
    row: dict[str, Any] = {
        "dgp": simulated.dgp,
        "replication_id": replication_id,
        "dgp_seed": dgp_seed,
        "nn_seed": config.nn_seed,
        "fitting_mode": config.fitting_mode,
        "model": model_name,
        "omega_true": config.omega_true,
        "alpha_true": config.alpha_true,
        "beta_true": config.beta_true,
        "nu_true": config.nu_true if simulated.dgp == "student_t" else math.nan,
        "long_run_log_variance_true": config.omega_true
        / (1.0 - config.beta_true),
        "omega_hat": omega_hat,
        "alpha_hat": alpha_hat,
        "beta_hat": beta_hat,
        "nu_hat": nu_hat,
        "omega_error": omega_hat - config.omega_true,
        "alpha_error": alpha_hat - config.alpha_true,
        "beta_error": beta_hat - config.beta_true,
        "nu_error": (
            nu_hat - config.nu_true
            if simulated.dgp == "student_t" and model_name == "GAS-Student-t"
            else math.nan
        ),
        "long_run_log_variance_hat": omega_hat / (1.0 - beta_hat),
        "long_run_variance_hat": math.exp(omega_hat / (1.0 - beta_hat)),
        "n_fit": fit_size,
        "n_oos": test_size,
        "selected_epoch": selected_epoch,
        "final_epoch": final_epoch,
        "convergence_reached": convergence_reached,
        "data_total_nll": fit_result.negative_loglikelihood,
        "data_mean_nll": fit_result.negative_loglikelihood / fit_size,
        "oos_total_predictive_nll": forecast.negative_loglikelihood,
        "oos_mean_predictive_nll": forecast.mean_negative_loglikelihood,
        "optimizer_success": bool(optimizer_success),
        "optimizer_message": optimizer_message,
        "training_success": bool(training_success),
        "finite_nll": finite_nll,
        "path_valid": path_valid,
        "variance_bound_hit_count": fit_result.variance_bound_hit_count,
        "oos_variance_bound_hit_count": forecast.variance_bound_hit_count,
        "runtime_seconds": runtime_seconds,
        "failure_reason": failure_reason,
        "analysis_eligible": analysis_eligible,
        "selection_mean": model_returns["selection_mean"],
        "final_fit_mean": model_returns["final_mean"],
        "mean_treatment": (
            "estimated fixed sample means" if config.estimate_mean else "known zero"
        ),
        "residual_mean": float(np.mean(fit_result.standardized_residuals)),
        "residual_variance": float(np.var(fit_result.standardized_residuals)),
        "mean_gas_score": float(np.mean(fit_result.scores)),
        **{f"insample_{key}": value for key, value in in_sample.items()},
        **{f"oos_forecast_{key}": value for key, value in out_of_sample.items()},
    }
    if extras:
        row.update(extras)

    in_sample_paths = pd.DataFrame(
        {
            "dgp": simulated.dgp,
            "replication_id": replication_id,
            "model": model_name,
            "sample": "final_fit",
            "path_type": "filtered",
            "time_index": simulated.time_index[:fit_size],
            "simulated_return": simulated.returns[:fit_size],
            "model_return": model_returns["final_fit_returns"],
            "abs_simulated_return": np.abs(simulated.returns[:fit_size]),
            "true_f": simulated.log_variance[:fit_size],
            "true_variance": simulated.conditional_variance[:fit_size],
            "true_volatility": simulated.conditional_volatility[:fit_size],
            "estimated_f": fit_result.log_variance,
            "estimated_variance": fit_result.conditional_variance,
            "estimated_volatility": np.sqrt(fit_result.conditional_variance),
            "standardized_residual": fit_result.standardized_residuals,
            "gas_score": fit_result.scores,
            "predictive_loglikelihood": fit_result.loglikelihood_contributions,
            "predictive_nll": -fit_result.loglikelihood_contributions,
        }
    )
    forecast_paths = pd.DataFrame(
        {
            "dgp": simulated.dgp,
            "replication_id": replication_id,
            "model": model_name,
            "sample": "test",
            "path_type": "one_step_forecast",
            "time_index": simulated.time_index[fit_size:],
            "simulated_return": simulated.returns[fit_size:],
            "model_return": model_returns["test_returns"],
            "abs_simulated_return": np.abs(simulated.returns[fit_size:]),
            "true_f": simulated.log_variance[fit_size:],
            "true_variance": simulated.conditional_variance[fit_size:],
            "true_volatility": simulated.conditional_volatility[fit_size:],
            "estimated_f": forecast.log_variance,
            "estimated_variance": forecast.conditional_variance,
            "estimated_volatility": np.sqrt(forecast.conditional_variance),
            "standardized_residual": forecast.standardized_residuals,
            "gas_score": forecast.scores,
            "predictive_loglikelihood": forecast.loglikelihood_contributions,
            "predictive_nll": -forecast.loglikelihood_contributions,
        }
    )
    return row, pd.concat((in_sample_paths, forecast_paths), ignore_index=True)


def _failed_result_row(
    model_name: str,
    simulated: SimulatedGasPath,
    model_returns: Mapping[str, Any],
    *,
    replication_id: int,
    dgp_seed: int,
    config: SimulationConfig,
    reason: str,
    selected_epoch: int | None = None,
    final_epoch: int | None = None,
    runtime_seconds: float = math.nan,
) -> dict[str, Any]:
    return {
        "dgp": simulated.dgp,
        "replication_id": replication_id,
        "dgp_seed": dgp_seed,
        "nn_seed": config.nn_seed,
        "fitting_mode": config.fitting_mode,
        "model": model_name,
        "omega_true": config.omega_true,
        "alpha_true": config.alpha_true,
        "beta_true": config.beta_true,
        "nu_true": config.nu_true if simulated.dgp == "student_t" else math.nan,
        "long_run_log_variance_true": config.omega_true
        / (1.0 - config.beta_true),
        "n_fit": config.final_fit_size,
        "n_oos": config.test_size,
        "selected_epoch": selected_epoch,
        "final_epoch": final_epoch,
        "optimizer_success": False,
        "training_success": False,
        "finite_nll": False,
        "path_valid": False,
        "variance_bound_hit_count": math.nan,
        "oos_variance_bound_hit_count": math.nan,
        "runtime_seconds": runtime_seconds,
        "failure_reason": reason,
        "analysis_eligible": False,
        "selection_mean": model_returns["selection_mean"],
        "final_fit_mean": model_returns["final_mean"],
        "mean_treatment": (
            "estimated fixed sample means" if config.estimate_mean else "known zero"
        ),
    }


def calibrate_protocol(
    dgp: str,
    *,
    config: SimulationConfig,
    device: torch.device,
    seed: int,
) -> tuple[FrozenProtocol, pd.DataFrame, pd.DataFrame]:
    """Calibrate frozen epochs on a separate, excluded pilot simulation."""

    pilot = simulate_gas_dgp(
        dgp,
        seed=seed,
        omega=config.omega_true,
        alpha=config.alpha_true,
        beta=config.beta_true,
        nu=config.nu_true,
        burn_in=config.burn_in,
        sample_size=config.sample_size,
    )
    values = _model_mean_and_returns(pilot, config)
    score_selection = select_two_step_epoch(
        values["selection_training_returns"],
        values["selection_validation_returns"],
        config=config,
        device=device,
    )
    training_gas = GasModel(
        "neural",
        score_model=score_selection.selected_model,
        variance_floor=config.variance_floor,
        variance_ceiling=config.variance_ceiling,
        integration_limit=config.boundary,
        integration_points=config.integration_points,
        standardize_neural_density=True,
    )
    training_fit = training_gas.fit(
        values["selection_training_returns"],
        number_of_starts=config.gas_number_of_starts,
        options=config.gas_options,
    )
    joint_selection = select_joint_epoch(
        score_selection.selected_model,
        training_fit.parameters,
        values["selection_training_returns"],
        values["selection_validation_returns"],
        config=config,
        device=device,
    )
    protocol = FrozenProtocol(
        dgp=dgp,
        pilot_seed=seed,
        two_step_epochs=score_selection.selected_epoch,
        two_step_validation_mean_nll=score_selection.best_validation_mean_nll,
        one_step_selected_epoch=joint_selection.selected_epoch,
        one_step_validation_mean_nll=joint_selection.best_validation_mean_nll,
        selection_training_count=config.selection_training_size,
        validation_count=config.validation_size,
    )
    two_history = score_selection.history.assign(
        dgp=dgp,
        pilot_seed=seed,
        selected_epoch=score_selection.selected_epoch,
    )
    joint_history = joint_selection.history.assign(
        dgp=dgp,
        pilot_seed=seed,
        selected_epoch=joint_selection.selected_epoch,
    )
    return protocol, two_history, joint_history


def _protocol_for_replication(
    simulated: SimulatedGasPath,
    model_returns: Mapping[str, Any],
    *,
    config: SimulationConfig,
    device: torch.device,
    frozen_protocol: FrozenProtocol | None,
) -> tuple[FrozenProtocol, pd.DataFrame, pd.DataFrame]:
    if config.fitting_mode == "frozen_protocol":
        if frozen_protocol is None:
            raise ValueError("a frozen protocol is required in frozen_protocol mode")
        return frozen_protocol, pd.DataFrame(), pd.DataFrame()

    score_selection = select_two_step_epoch(
        model_returns["selection_training_returns"],
        model_returns["selection_validation_returns"],
        config=config,
        device=device,
    )
    training_gas = GasModel(
        "neural",
        score_model=score_selection.selected_model,
        variance_floor=config.variance_floor,
        variance_ceiling=config.variance_ceiling,
        integration_limit=config.boundary,
        integration_points=config.integration_points,
        standardize_neural_density=True,
    )
    training_fit = training_gas.fit(
        model_returns["selection_training_returns"],
        number_of_starts=config.gas_number_of_starts,
        options=config.gas_options,
    )
    joint_selection = select_joint_epoch(
        score_selection.selected_model,
        training_fit.parameters,
        model_returns["selection_training_returns"],
        model_returns["selection_validation_returns"],
        config=config,
        device=device,
    )
    protocol = FrozenProtocol(
        dgp=simulated.dgp,
        pilot_seed=simulated.seed,
        two_step_epochs=score_selection.selected_epoch,
        two_step_validation_mean_nll=score_selection.best_validation_mean_nll,
        one_step_selected_epoch=joint_selection.selected_epoch,
        one_step_validation_mean_nll=joint_selection.best_validation_mean_nll,
        selection_training_count=config.selection_training_size,
        validation_count=config.validation_size,
    )
    return protocol, score_selection.history, joint_selection.history


def _truth_frame(
    simulated: SimulatedGasPath,
    *,
    replication_id: int,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dgp": simulated.dgp,
            "replication_id": replication_id,
            "dgp_seed": simulated.seed,
            "time_index": simulated.time_index,
            "simulated_return": simulated.returns,
            "innovation_z": simulated.innovations,
            "true_density_score_psi": simulated.density_scores,
            "true_gas_score_s": simulated.gas_scores,
            "true_f": simulated.log_variance,
            "true_variance": simulated.conditional_variance,
            "true_volatility": simulated.conditional_volatility,
        }
    )


def _neural_training_failure_reason(
    diagnostic: Mapping[str, Any],
    *,
    crosscheck: Mapping[str, Any] | None = None,
    joint_record: Mapping[str, Any] | None = None,
) -> str:
    reasons: list[str] = []
    if not bool(diagnostic.get("boundary_valid", False)):
        reasons.append("boundary margin invalid")
    if not bool(diagnostic.get("finite_C", False)):
        reasons.append("raw density normalizer invalid")
    if not bool(diagnostic.get("finite_raw_variance", False)):
        reasons.append("raw density variance invalid")
    if not bool(diagnostic.get("identified_density_valid", False)):
        reasons.append("identified density moment check failed")
    if joint_record is not None and not bool(
        joint_record.get("validity_checks_passed", False)
    ):
        reasons.append("joint density/GAS validity checks failed")
    if crosscheck is not None and not bool(crosscheck.get("crosscheck_passed", False)):
        reasons.append("joint-to-canonical filter cross-check failed")
    return "; ".join(dict.fromkeys(reasons))


def run_replication(
    dgp: str,
    replication_id: int,
    *,
    config: SimulationConfig,
    device: torch.device,
    frozen_protocol: FrozenProtocol | None,
    checkpoint_dir: Path,
) -> ReplicationArtifacts:
    """Simulate and estimate all five model variants for one replication."""

    dgp_seed = config.base_simulation_seed + replication_id
    simulated = simulate_gas_dgp(
        dgp,
        seed=dgp_seed,
        omega=config.omega_true,
        alpha=config.alpha_true,
        beta=config.beta_true,
        nu=config.nu_true,
        burn_in=config.burn_in,
        sample_size=config.sample_size,
    )
    model_returns = _model_mean_and_returns(simulated, config)
    protocol, strict_two_history, strict_joint_history = _protocol_for_replication(
        simulated,
        model_returns,
        config=config,
        device=device,
        frozen_protocol=frozen_protocol,
    )

    result_rows: list[dict[str, Any]] = []
    path_frames: list[pd.DataFrame] = []
    diagnostic_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    density_rows: list[dict[str, Any]] = []
    score_grids: list[pd.DataFrame] = []
    density_grids: list[pd.DataFrame] = []
    convergence_frames: list[pd.DataFrame] = []
    replication_checkpoint_dir = (
        checkpoint_dir / dgp / f"replication_{replication_id:03d}"
    )
    replication_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for model_name, distribution in PARAMETRIC_MODELS.items():
        started = time.perf_counter()
        try:
            gas_model = GasModel(
                distribution,
                variance_floor=config.variance_floor,
                variance_ceiling=config.variance_ceiling,
            )
            gas_result = gas_model.fit(
                model_returns["final_fit_returns"],
                number_of_starts=config.gas_number_of_starts,
                options=config.gas_options,
            )
            runtime = time.perf_counter() - started
            row, paths = evaluate_fitted_model(
                model_name,
                gas_model,
                gas_result,
                simulated,
                model_returns,
                replication_id=replication_id,
                dgp_seed=dgp_seed,
                selected_epoch=None,
                final_epoch=None,
                optimizer_success=gas_result.success,
                optimizer_message=gas_result.message,
                training_success=True,
                runtime_seconds=runtime,
                convergence_reached=None,
                failure_reason=(
                    "" if gas_result.success else f"optimizer: {gas_result.message}"
                ),
                config=config,
                extras={
                    "optimizer_iterations": gas_result.iterations,
                    "optimizer_function_evaluations": gas_result.function_evaluations,
                    "protocol_two_step_selected_epoch": protocol.two_step_epochs,
                    "protocol_one_step_selected_epoch": protocol.one_step_selected_epoch,
                },
            )
            result_rows.append(row)
            path_frames.append(paths)
        except Exception as error:
            result_rows.append(
                _failed_result_row(
                    model_name,
                    simulated,
                    model_returns,
                    replication_id=replication_id,
                    dgp_seed=dgp_seed,
                    config=config,
                    reason=f"{type(error).__name__}: {error}",
                    runtime_seconds=time.perf_counter() - started,
                )
            )

    two_step: TwoStepFit | None = None
    two_step_started = time.perf_counter()
    try:
        two_step = fit_two_step_model(
            model_returns["final_fit_returns"],
            selected_epoch=protocol.two_step_epochs,
            config=config,
            device=device,
        )
        diagnostic, innovation = neural_density_diagnostics(
            "GAS-NN-two-step",
            two_step.score_model,
            dgp=dgp,
            replication_id=replication_id,
            config=config,
        )
        score_row, density_row, score_grid, density_grid = neural_recovery_metrics(
            "GAS-NN-two-step",
            innovation,
            dgp=dgp,
            replication_id=replication_id,
            config=config,
        )
        training_failure = _neural_training_failure_reason(diagnostic)
        row, paths = evaluate_fitted_model(
            "GAS-NN-two-step",
            two_step.gas_model,
            two_step.gas_result,
            simulated,
            model_returns,
            replication_id=replication_id,
            dgp_seed=dgp_seed,
            selected_epoch=protocol.two_step_epochs,
            final_epoch=protocol.two_step_epochs,
            optimizer_success=two_step.gas_result.success,
            optimizer_message=two_step.gas_result.message,
            training_success=not training_failure,
            runtime_seconds=two_step.training_seconds,
            convergence_reached=None,
            failure_reason=(
                training_failure
                or (
                    ""
                    if two_step.gas_result.success
                    else f"optimizer: {two_step.gas_result.message}"
                )
            ),
            config=config,
            extras={
                "score_matching_loss": two_step.score_matching_loss,
                "two_step_training_objective": two_step.total_training_objective,
                "nn_standardization_scale": two_step.standardization_scale,
                "initialization_checksum": two_step.initialization_checksum,
                "protocol_two_step_selected_epoch": protocol.two_step_epochs,
                "protocol_one_step_selected_epoch": protocol.one_step_selected_epoch,
                **diagnostic,
                **score_row,
                **density_row,
            },
        )
        result_rows.append(row)
        path_frames.append(paths)
        diagnostic_rows.append(diagnostic)
        score_rows.append(score_row)
        density_rows.append(density_row)
        score_grids.append(score_grid)
        density_grids.append(density_grid)
        save_score_model(
            two_step.score_model,
            replication_checkpoint_dir / "gas_nn_two_step.pt",
            metadata={
                "dgp": dgp,
                "replication_id": replication_id,
                "dgp_seed": dgp_seed,
                "nn_seed": config.nn_seed,
                "fitting_mode": config.fitting_mode,
                "selected_epoch": protocol.two_step_epochs,
                "standardization_scale": two_step.standardization_scale,
                "mean_treatment": (
                    "estimated fixed sample means"
                    if config.estimate_mean
                    else "known zero"
                ),
                "training": {
                    "optimizer": "Adam",
                    "learning_rate": config.learning_rate,
                    "weight_decay": config.weight_decay,
                    "full_batch": True,
                    "shuffle": False,
                    "boundary": config.boundary,
                    "boundary_threshold": config.boundary_threshold,
                    "boundary_penalty_weight": config.boundary_penalty_weight,
                },
            },
        )
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        result_rows.append(
            _failed_result_row(
                "GAS-NN-two-step",
                simulated,
                model_returns,
                replication_id=replication_id,
                dgp_seed=dgp_seed,
                config=config,
                reason=failure,
                selected_epoch=protocol.two_step_epochs,
                runtime_seconds=time.perf_counter() - two_step_started,
            )
        )

    if two_step is None:
        for model_name in MODEL_ORDER[3:]:
            result_rows.append(
                _failed_result_row(
                    model_name,
                    simulated,
                    model_returns,
                    replication_id=replication_id,
                    dgp_seed=dgp_seed,
                    config=config,
                    reason="two-step initialization unavailable",
                    selected_epoch=protocol.one_step_selected_epoch,
                )
            )
    else:
        pair = train_joint_pair(
            two_step.score_model,
            two_step.gas_result.parameters,
            model_returns["final_fit_returns"],
            config=config,
            device=device,
        )
        if not pair.history.empty:
            convergence_frames.append(
                pair.history.assign(
                    dgp=dgp,
                    replication_id=replication_id,
                    dgp_seed=dgp_seed,
                    model="GAS-NN-one-step-converged",
                    history_type="final_joint_training",
                    fixed50_snapshot_epoch=config.fixed_one_step_epochs,
                )
            )

        variants = (
            (
                "GAS-NN-one-step-fixed50",
                pair.fixed_state,
                pair.fixed_record,
                pair.fixed_runtime_seconds,
                None,
            ),
            (
                "GAS-NN-one-step-converged",
                pair.converged_state,
                pair.converged_record,
                pair.converged_runtime_seconds,
                pair.convergence_reached,
            ),
        )
        for model_name, state, training_record, runtime, converged in variants:
            if state is None or training_record is None:
                reason = pair.convergence_error or "joint training snapshot unavailable"
                result_rows.append(
                    _failed_result_row(
                        model_name,
                        simulated,
                        model_returns,
                        replication_id=replication_id,
                        dgp_seed=dgp_seed,
                        config=config,
                        reason=reason,
                        selected_epoch=protocol.one_step_selected_epoch,
                        final_epoch=(
                            config.fixed_one_step_epochs
                            if model_name.endswith("fixed50")
                            else None
                        ),
                        runtime_seconds=runtime,
                    )
                )
                continue
            try:
                joint_model = restore_joint_model(
                    pair,
                    state,
                    config=config,
                    device=device,
                )
                gas_model, gas_result, score_copy, crosscheck = canonical_joint_result(
                    joint_model,
                    model_returns["final_fit_returns"],
                    config=config,
                    device=device,
                )
                diagnostic, innovation = neural_density_diagnostics(
                    model_name,
                    score_copy,
                    dgp=dgp,
                    replication_id=replication_id,
                    config=config,
                    joint_record=training_record,
                )
                score_row, density_row, score_grid, density_grid = (
                    neural_recovery_metrics(
                        model_name,
                        innovation,
                        dgp=dgp,
                        replication_id=replication_id,
                        config=config,
                    )
                )
                training_failure = _neural_training_failure_reason(
                    diagnostic,
                    crosscheck=crosscheck,
                    joint_record=training_record,
                )
                if model_name.endswith("converged") and pair.convergence_error:
                    training_failure = "; ".join(
                        item
                        for item in (training_failure, pair.convergence_error)
                        if item
                    )
                optimizer_success = bool(
                    state is not None
                    and (
                        model_name.endswith("fixed50")
                        or not pair.convergence_error
                    )
                )
                final_epoch = int(training_record["epoch"])
                message = (
                    "Adam completed exactly 50 full-batch updates"
                    if model_name.endswith("fixed50")
                    else (
                        "Adam convergence rule reached"
                        if pair.convergence_reached
                        else "Adam reached the maximum epoch budget without convergence"
                    )
                )
                row, paths = evaluate_fitted_model(
                    model_name,
                    gas_model,
                    gas_result,
                    simulated,
                    model_returns,
                    replication_id=replication_id,
                    dgp_seed=dgp_seed,
                    selected_epoch=protocol.one_step_selected_epoch,
                    final_epoch=final_epoch,
                    optimizer_success=optimizer_success,
                    optimizer_message=message,
                    training_success=not training_failure,
                    runtime_seconds=runtime,
                    convergence_reached=converged,
                    failure_reason=training_failure,
                    config=config,
                    extras={
                        "training_data_total_nll": training_record[
                            "data_total_nll"
                        ],
                        "training_data_mean_nll": training_record[
                            "data_mean_nll"
                        ],
                        "optimization_objective": training_record[
                            "optimization_objective"
                        ],
                        "gradient_norm": training_record["gradient_norm"],
                        "parameter_change_norm": training_record[
                            "parameter_change_norm"
                        ],
                        "relative_nll_change": training_record[
                            "relative_nll_change"
                        ],
                        "criterion_satisfied_at_50": (
                            pair.criterion_satisfied_at_50
                            if model_name.endswith("fixed50")
                            else math.nan
                        ),
                        "initialization_checksum": pair.initial_state_checksum,
                        "paired_initialization_equal": True,
                        "epoch_50_state_checksum": (
                            pair.fixed_record.get("state_checksum", "")
                            if pair.fixed_record
                            else ""
                        ),
                        "protocol_two_step_selected_epoch": protocol.two_step_epochs,
                        "protocol_one_step_selected_epoch": protocol.one_step_selected_epoch,
                        "canonical_mean_nll_crosscheck_difference": crosscheck[
                            "mean_nll_absolute_difference"
                        ],
                        "canonical_log_variance_crosscheck_max_difference": crosscheck[
                            "log_variance_max_absolute_difference"
                        ],
                        "canonical_crosscheck_passed": crosscheck[
                            "crosscheck_passed"
                        ],
                        **diagnostic,
                        **score_row,
                        **density_row,
                    },
                )
                result_rows.append(row)
                path_frames.append(paths)
                diagnostic_rows.append(diagnostic)
                score_rows.append(score_row)
                density_rows.append(density_row)
                score_grids.append(score_grid)
                density_grids.append(density_grid)
                save_joint_gas_nn(
                    joint_model,
                    replication_checkpoint_dir
                    / (
                        "gas_nn_one_step_fixed50.pt"
                        if model_name.endswith("fixed50")
                        else "gas_nn_one_step_converged.pt"
                    ),
                    metadata={
                        "dgp": dgp,
                        "replication_id": replication_id,
                        "dgp_seed": dgp_seed,
                        "nn_seed": config.nn_seed,
                        "fitting_mode": config.fitting_mode,
                        "protocol_selected_epoch": protocol.one_step_selected_epoch,
                        "final_epoch": final_epoch,
                        "convergence_reached": converged,
                        "paired_initialization_checksum": pair.initial_state_checksum,
                        "epoch_50_state_checksum": (
                            pair.fixed_record.get("state_checksum", "")
                            if pair.fixed_record
                            else ""
                        ),
                        "training_record": training_record,
                    },
                )
            except Exception as error:
                result_rows.append(
                    _failed_result_row(
                        model_name,
                        simulated,
                        model_returns,
                        replication_id=replication_id,
                        dgp_seed=dgp_seed,
                        config=config,
                        reason=f"{type(error).__name__}: {error}",
                        selected_epoch=protocol.one_step_selected_epoch,
                        final_epoch=int(training_record["epoch"]),
                        runtime_seconds=runtime,
                    )
                )

    result_frame = pd.DataFrame(result_rows)
    if len(result_frame) != len(MODEL_ORDER):
        raise AssertionError("a replication did not produce exactly five result rows")
    result_frame["model"] = pd.Categorical(
        result_frame["model"], categories=MODEL_ORDER, ordered=True
    )
    result_frame = result_frame.sort_values("model").reset_index(drop=True)
    result_frame["model"] = result_frame["model"].astype(str)

    failure_rows: list[dict[str, Any]] = []
    for row in result_frame.to_dict(orient="records"):
        if not bool(row.get("analysis_eligible", False)):
            failure_rows.append(
                {
                    "dgp": dgp,
                    "replication_id": replication_id,
                    "model": row["model"],
                    "failure_type": "fit_or_validity_failure",
                    "failure_reason": row.get("failure_reason", "unspecified failure"),
                    "analysis_excluded": True,
                }
            )
        convergence_value = row.get("convergence_reached")
        if (
            row["model"] == "GAS-NN-one-step-converged"
            and isinstance(convergence_value, (bool, np.bool_))
            and not bool(convergence_value)
        ):
            failure_rows.append(
                {
                    "dgp": dgp,
                    "replication_id": replication_id,
                    "model": row["model"],
                    "failure_type": "maximum_epochs_without_convergence",
                    "failure_reason": (
                        "explicit convergence rule was not reached; final valid "
                        "maximum-budget estimate retained"
                    ),
                    "analysis_excluded": not bool(
                        row.get("analysis_eligible", False)
                    ),
                }
            )

    selection_history_frames: list[pd.DataFrame] = []
    if not strict_two_history.empty:
        selection_history_frames.append(
            strict_two_history.assign(
                dgp=dgp,
                replication_id=replication_id,
                history_type="strict_two_step_selection",
            )
        )
    if not strict_joint_history.empty:
        selection_history_frames.append(
            strict_joint_history.assign(
                dgp=dgp,
                replication_id=replication_id,
                history_type="strict_one_step_selection",
            )
        )
    return ReplicationArtifacts(
        truth=_truth_frame(simulated, replication_id=replication_id),
        results=result_frame,
        neural_diagnostics=pd.DataFrame(diagnostic_rows),
        score_metrics=pd.DataFrame(score_rows),
        density_metrics=pd.DataFrame(density_rows),
        paths=(
            pd.concat(path_frames, ignore_index=True)
            if path_frames
            else pd.DataFrame()
        ),
        score_grid=(
            pd.concat(score_grids, ignore_index=True)
            if score_grids
            else pd.DataFrame()
        ),
        density_grid=(
            pd.concat(density_grids, ignore_index=True)
            if density_grids
            else pd.DataFrame()
        ),
        convergence_history=(
            pd.concat(convergence_frames, ignore_index=True, sort=False)
            if convergence_frames
            else pd.DataFrame()
        ),
        selection_history=(
            pd.concat(selection_history_frames, ignore_index=True, sort=False)
            if selection_history_frames
            else pd.DataFrame()
        ),
        failures=pd.DataFrame(
            failure_rows,
            columns=(
                "dgp",
                "replication_id",
                "model",
                "failure_type",
                "failure_reason",
                "analysis_excluded",
            ),
        ),
    )


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_ready(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _atomic_write_csv_gzip(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, compression="gzip")
    temporary.replace(path)


def _simulation_artifact_roots(
    output_dir: str | Path,
    checkpoint_dir: str | Path,
    figure_dir: str | Path,
) -> tuple[Path, Path, Path]:
    """Keep each category of simulation artifacts in a separate directory."""

    roots = (
        Path(output_dir).resolve(),
        Path(checkpoint_dir).resolve(),
        Path(figure_dir).resolve(),
    )
    for index, root in enumerate(roots):
        for other in roots[index + 1:]:
            if root == other or root in other.parents or other in root.parents:
                raise ValueError(
                    "output, checkpoint, and figure directories must be separate"
                )
    return roots


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1_048_576):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hashes(repository_root: Path) -> dict[str, str | None]:
    paths = (
        repository_root / "src" / "gas.py",
        repository_root / "src" / "score_nn.py",
        repository_root / "src" / "joint_gas_nn.py",
        repository_root / "src" / "gas_simulation.py",
        repository_root / "scripts" / "run_gas_nn_simulation.py",
    )
    return {
        str(path.relative_to(repository_root)): _sha256(path)
        for path in paths
    }


def _replication_directory(
    output_dir: Path,
    dgp: str,
    replication_id: int,
) -> Path:
    return output_dir / "replications" / dgp / f"replication_{replication_id:03d}"


def _ensure_frame_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    if not frame.empty:
        return frame
    return pd.DataFrame(columns=list(columns))


def validate_replication_artifacts(
    artifacts: ReplicationArtifacts,
    *,
    config: SimulationConfig,
) -> None:
    if len(artifacts.truth) != config.sample_size:
        raise AssertionError("retained truth path has the wrong observation count")
    if artifacts.truth["time_index"].iloc[0] != 1:
        raise AssertionError("retained simulation indexing exposes burn-in observations")
    if artifacts.results["model"].tolist() != list(MODEL_ORDER):
        raise AssertionError("result rows do not follow the required five-model order")
    if len(artifacts.results) != 5:
        raise AssertionError("each replication must contain five result rows")
    if artifacts.results[["dgp", "replication_id"]].drop_duplicates().shape[0] != 1:
        raise AssertionError("replication result identifiers are inconsistent")
    if not artifacts.paths.empty:
        for model_name, group in artifacts.paths.groupby("model", sort=False):
            if len(group) != config.sample_size:
                raise AssertionError(f"{model_name} path has the wrong length")
            if group.loc[group["sample"] == "final_fit"].shape[0] != config.final_fit_size:
                raise AssertionError(f"{model_name} final-fit path length is wrong")
            if group.loc[group["sample"] == "test"].shape[0] != config.test_size:
                raise AssertionError(f"{model_name} forecast path length is wrong")
            if not np.array_equal(
                group["simulated_return"].to_numpy(),
                artifacts.truth["simulated_return"].to_numpy(),
            ):
                raise AssertionError(f"{model_name} was not evaluated on the same data")
            if not np.all(np.isfinite(group["estimated_variance"])) or not np.all(
                group["estimated_variance"] > 0
            ):
                raise AssertionError(f"{model_name} contains an invalid variance path")
    one_step = artifacts.results.loc[
        artifacts.results["model"].isin(MODEL_ORDER[3:])
    ]
    if (
        len(one_step) == 2
        and "initialization_checksum" in one_step
        and one_step["initialization_checksum"].notna().all()
    ):
        if one_step["initialization_checksum"].nunique() != 1:
            raise AssertionError("paired one-step initializations are not identical")


def save_replication_artifacts(
    artifacts: ReplicationArtifacts,
    *,
    output_dir: Path,
    dgp: str,
    replication_id: int,
    config: SimulationConfig,
) -> None:
    validate_replication_artifacts(artifacts, config=config)
    directory = _replication_directory(output_dir, dgp, replication_id)
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_write_csv_gzip(directory / "truth.csv.gz", artifacts.truth)
    _atomic_write_csv(directory / "replication_results.csv", artifacts.results)
    _atomic_write_csv(
        directory / "neural_density_diagnostics.csv",
        _ensure_frame_columns(
            artifacts.neural_diagnostics,
            ("dgp", "replication_id", "model"),
        ),
    )
    _atomic_write_csv(
        directory / "score_recovery.csv",
        _ensure_frame_columns(
            artifacts.score_metrics,
            ("dgp", "replication_id", "model", "score_mse"),
        ),
    )
    _atomic_write_csv(
        directory / "density_recovery.csv",
        _ensure_frame_columns(
            artifacts.density_metrics,
            ("dgp", "replication_id", "model", "density_mse"),
        ),
    )
    _atomic_write_csv_gzip(
        directory / "model_paths.csv.gz",
        _ensure_frame_columns(
            artifacts.paths,
            ("dgp", "replication_id", "model", "time_index"),
        ),
    )
    _atomic_write_csv(
        directory / "score_grid.csv",
        _ensure_frame_columns(
            artifacts.score_grid,
            ("dgp", "replication_id", "model", "z", "score", "true_score"),
        ),
    )
    _atomic_write_csv(
        directory / "density_grid.csv",
        _ensure_frame_columns(
            artifacts.density_grid,
            (
                "dgp",
                "replication_id",
                "model",
                "z",
                "density",
                "true_density",
            ),
        ),
    )
    _atomic_write_csv(
        directory / "one_step_convergence_history.csv",
        _ensure_frame_columns(
            artifacts.convergence_history,
            ("dgp", "replication_id", "model", "epoch"),
        ),
    )
    _atomic_write_csv(
        directory / "strict_selection_history.csv",
        _ensure_frame_columns(
            artifacts.selection_history,
            ("dgp", "replication_id", "history_type", "epoch"),
        ),
    )
    _atomic_write_csv(directory / "failures.csv", artifacts.failures)
    _atomic_write_json(
        directory / "complete.json",
        {
            "dgp": dgp,
            "replication_id": replication_id,
            "dgp_seed": config.base_simulation_seed + replication_id,
            "model_rows": len(artifacts.results),
            "truth_rows": len(artifacts.truth),
            "path_rows": len(artifacts.paths),
            "completed_unix_time": time.time(),
        },
    )


def load_replication_artifacts(
    *,
    output_dir: Path,
    dgp: str,
    replication_id: int,
) -> ReplicationArtifacts:
    directory = _replication_directory(output_dir, dgp, replication_id)
    if not (directory / "complete.json").is_file():
        raise FileNotFoundError(f"replication is incomplete: {directory}")
    return ReplicationArtifacts(
        truth=pd.read_csv(directory / "truth.csv.gz"),
        results=pd.read_csv(directory / "replication_results.csv"),
        neural_diagnostics=pd.read_csv(
            directory / "neural_density_diagnostics.csv"
        ),
        score_metrics=pd.read_csv(directory / "score_recovery.csv"),
        density_metrics=pd.read_csv(directory / "density_recovery.csv"),
        paths=pd.read_csv(directory / "model_paths.csv.gz"),
        score_grid=pd.read_csv(directory / "score_grid.csv"),
        density_grid=pd.read_csv(directory / "density_grid.csv"),
        convergence_history=pd.read_csv(
            directory / "one_step_convergence_history.csv"
        ),
        selection_history=pd.read_csv(directory / "strict_selection_history.csv"),
        failures=pd.read_csv(directory / "failures.csv"),
    )


def _eligible_values(
    group: pd.DataFrame,
    column: str,
) -> FloatArray:
    eligible = group.loc[group["analysis_eligible"].astype(bool), column]
    return eligible.to_numpy(dtype=np.float64)


def parameter_recovery_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (dgp, model), group in results.groupby(["dgp", "model"], sort=False):
        specifications = [
            ("omega", "omega_hat", "omega_true"),
            ("alpha", "alpha_hat", "alpha_true"),
            ("beta", "beta_hat", "beta_true"),
        ]
        if dgp == "student_t" and model == "GAS-Student-t":
            specifications.append(("nu", "nu_hat", "nu_true"))
        for parameter, estimate_column, truth_column in specifications:
            successful = group.loc[
                group["analysis_eligible"].astype(bool)
                & np.isfinite(group[estimate_column].astype(float))
            ]
            estimates = successful[estimate_column].to_numpy(dtype=np.float64)
            truth = float(group[truth_column].dropna().iloc[0])
            errors = estimates - truth
            rows.append(
                {
                    "dgp": dgp,
                    "model": model,
                    "parameter": parameter,
                    "true_value": truth,
                    "n_total": len(group),
                    "n_successful": len(estimates),
                    "failure_rate": 1.0 - len(estimates) / len(group),
                    "mean_estimate": (
                        float(np.mean(estimates)) if len(estimates) else math.nan
                    ),
                    "bias": float(np.mean(errors)) if len(errors) else math.nan,
                    "standard_deviation": (
                        float(np.std(estimates, ddof=1))
                        if len(estimates) > 1
                        else math.nan
                    ),
                    "rmse": (
                        float(np.sqrt(np.mean(np.square(errors))))
                        if len(errors)
                        else math.nan
                    ),
                    "median_estimate": (
                        float(np.median(estimates)) if len(estimates) else math.nan
                    ),
                    "median_absolute_error": (
                        float(np.median(np.abs(errors))) if len(errors) else math.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def _metric_summary(
    results: pd.DataFrame,
    metrics: Sequence[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (dgp, model), group in results.groupby(["dgp", "model"], sort=False):
        eligible = group.loc[group["analysis_eligible"].astype(bool)]
        row: dict[str, Any] = {
            "dgp": dgp,
            "model": model,
            "n_total": len(group),
            "n_successful": len(eligible),
            "failure_rate": 1.0 - len(eligible) / len(group),
        }
        for metric in metrics:
            values = eligible[metric].to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
            row[f"mean_{metric}"] = (
                float(np.mean(values)) if len(values) else math.nan
            )
            row[f"median_{metric}"] = (
                float(np.median(values)) if len(values) else math.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _neural_metric_summary(
    metric_frame: pd.DataFrame,
    results: pd.DataFrame,
    metrics: Sequence[str],
) -> pd.DataFrame:
    eligibility = results.loc[
        results["model"].isin(NEURAL_MODEL_ORDER),
        ["dgp", "replication_id", "model", "analysis_eligible"],
    ].copy()
    merged = eligibility.merge(
        metric_frame,
        on=["dgp", "replication_id", "model"],
        how="left",
        validate="one_to_one",
    )
    rows: list[dict[str, Any]] = []
    for (dgp, model), group in merged.groupby(["dgp", "model"], sort=False):
        eligible = group.loc[group["analysis_eligible"].fillna(False).astype(bool)]
        row: dict[str, Any] = {
            "dgp": dgp,
            "model": model,
            "n_total": len(group),
            "n_successful": len(eligible),
            "failure_rate": 1.0 - len(eligible) / len(group),
        }
        for metric in metrics:
            values = eligible[metric].to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
            row[f"mean_{metric}"] = (
                float(np.mean(values)) if len(values) else math.nan
            )
            row[f"median_{metric}"] = (
                float(np.median(values)) if len(values) else math.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def one_step_comparison(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = (
        "omega_error",
        "alpha_error",
        "beta_error",
        "insample_volatility_rmse",
        "insample_volatility_mae",
        "insample_volatility_correlation",
        "insample_variance_qlike",
        "score_mse",
        "density_integrated_squared_error",
        "oos_forecast_volatility_rmse",
        "oos_forecast_volatility_mae",
        "oos_forecast_volatility_correlation",
        "oos_forecast_variance_qlike",
        "oos_mean_predictive_nll",
        "runtime_seconds",
    )
    diagnostic_columns = (
        "omega_hat",
        "alpha_hat",
        "beta_hat",
        "final_epoch",
        "convergence_reached",
        "training_data_total_nll",
        "training_data_mean_nll",
        "optimization_objective",
        "raw_density_C",
        "raw_density_mean_m",
        "raw_density_variance_a2",
        "raw_density_std_a",
        "psi_at_minus_B",
        "psi_at_plus_B",
        "penalty_left",
        "penalty_right",
        "weighted_boundary_penalty",
        "boundary_valid",
        "identified_density_integral",
        "identified_density_mean",
        "identified_density_variance",
        "analysis_eligible",
    )
    fixed = results.loc[
        results["model"] == "GAS-NN-one-step-fixed50"
    ].set_index(["dgp", "replication_id"])
    converged = results.loc[
        results["model"] == "GAS-NN-one-step-converged"
    ].set_index(["dgp", "replication_id"])
    common = fixed.index.intersection(converged.index)
    rows: list[dict[str, Any]] = []
    for key in common:
        fixed_row = fixed.loc[key]
        converged_row = converged.loc[key]
        row: dict[str, Any] = {
            "dgp": key[0],
            "replication_id": key[1],
            "dgp_seed": fixed_row["dgp_seed"],
            "nn_seed": fixed_row["nn_seed"],
            "paired_analysis_eligible": bool(fixed_row["analysis_eligible"])
            and bool(converged_row["analysis_eligible"]),
            "initialization_checksum_equal": (
                fixed_row.get("initialization_checksum")
                == converged_row.get("initialization_checksum")
            ),
            "epoch_50_state_checksum_equal": (
                fixed_row.get("epoch_50_state_checksum")
                == converged_row.get("epoch_50_state_checksum")
            ),
        }
        for column in (*metrics, *diagnostic_columns):
            fixed_value = fixed_row.get(column, math.nan)
            converged_value = converged_row.get(column, math.nan)
            row[f"fixed50_{column}"] = fixed_value
            row[f"converged_{column}"] = converged_value
            if column in metrics:
                try:
                    row[f"fixed50_minus_converged_{column}"] = float(
                        fixed_value
                    ) - float(converged_value)
                except (TypeError, ValueError):
                    row[f"fixed50_minus_converged_{column}"] = math.nan
        row["converged_to_fixed50_runtime_ratio"] = (
            float(converged_row["runtime_seconds"])
            / float(fixed_row["runtime_seconds"])
            if float(fixed_row["runtime_seconds"]) > 0
            else math.nan
        )
        rows.append(row)
    comparison = pd.DataFrame(rows)

    summary_rows: list[dict[str, Any]] = []
    for dgp, group in comparison.groupby("dgp", sort=False):
        eligible = group.loc[group["paired_analysis_eligible"].astype(bool)]
        for metric in metrics:
            fixed_values = eligible[f"fixed50_{metric}"].to_numpy(dtype=np.float64)
            converged_values = eligible[f"converged_{metric}"].to_numpy(
                dtype=np.float64
            )
            differences = eligible[
                f"fixed50_minus_converged_{metric}"
            ].to_numpy(dtype=np.float64)
            finite = (
                np.isfinite(fixed_values)
                & np.isfinite(converged_values)
                & np.isfinite(differences)
            )
            fixed_values = fixed_values[finite]
            converged_values = converged_values[finite]
            differences = differences[finite]
            summary_rows.append(
                {
                    "dgp": dgp,
                    "metric": metric,
                    "n_total_pairs": len(group),
                    "n_eligible_pairs": len(differences),
                    "fixed50_mean": (
                        float(np.mean(fixed_values))
                        if len(fixed_values)
                        else math.nan
                    ),
                    "converged_mean": (
                        float(np.mean(converged_values))
                        if len(converged_values)
                        else math.nan
                    ),
                    "fixed50_root_mean_square": (
                        float(np.sqrt(np.mean(np.square(fixed_values))))
                        if len(fixed_values)
                        else math.nan
                    ),
                    "converged_root_mean_square": (
                        float(np.sqrt(np.mean(np.square(converged_values))))
                        if len(converged_values)
                        else math.nan
                    ),
                    "mean_fixed50_minus_converged": (
                        float(np.mean(differences))
                        if len(differences)
                        else math.nan
                    ),
                    "median_fixed50_minus_converged": (
                        float(np.median(differences))
                        if len(differences)
                        else math.nan
                    ),
                    "sd_fixed50_minus_converged": (
                        float(np.std(differences, ddof=1))
                        if len(differences) > 1
                        else math.nan
                    ),
                }
            )
    summary = pd.DataFrame(summary_rows)
    return comparison, summary


def _truth_diagnostics(
    truth_frames: Sequence[pd.DataFrame],
    *,
    config: SimulationConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for truth in truth_frames:
        dgp = str(truth["dgp"].iloc[0])
        innovations = truth["innovation_z"].to_numpy(dtype=np.float64)
        empirical_mean = float(np.mean(innovations))
        empirical_variance = float(np.var(innovations))
        # These are named Monte Carlo sanity tolerances, not model safeguards.
        mean_tolerance = 0.10
        variance_tolerance = 0.20 if dgp == "normal" else 0.35
        rows.append(
            {
                "dgp": dgp,
                "replication_id": int(truth["replication_id"].iloc[0]),
                "dgp_seed": int(truth["dgp_seed"].iloc[0]),
                "retained_observation_count": len(truth),
                "burn_in_discarded_count": config.burn_in,
                "innovation_mean": empirical_mean,
                "innovation_variance": empirical_variance,
                "innovation_mean_tolerance": mean_tolerance,
                "innovation_variance_tolerance": variance_tolerance,
                "innovation_mean_check": abs(empirical_mean) <= mean_tolerance,
                "innovation_variance_check": (
                    abs(empirical_variance - 1.0) <= variance_tolerance
                ),
                "innovations_finite": bool(np.all(np.isfinite(innovations))),
                "true_variance_finite_positive": bool(
                    np.all(np.isfinite(truth["true_variance"]))
                    and np.all(truth["true_variance"] > 0)
                ),
            }
        )
    return pd.DataFrame(rows)


def aggregate_simulation_outputs(
    artifacts: Sequence[ReplicationArtifacts],
    *,
    output_dir: Path,
    config: SimulationConfig,
) -> dict[str, Any]:
    """Build machine-readable Monte Carlo outputs."""

    if not artifacts:
        raise ValueError("at least one completed replication is required")
    results = pd.concat([item.results for item in artifacts], ignore_index=True)
    required_result_columns = (
        "omega_hat",
        "alpha_hat",
        "beta_hat",
        "nu_hat",
        "omega_true",
        "alpha_true",
        "beta_true",
        "nu_true",
        "insample_volatility_rmse",
        "insample_volatility_mae",
        "insample_volatility_correlation",
        "insample_variance_rmse",
        "insample_variance_mae",
        "insample_variance_correlation",
        "insample_variance_qlike",
        "oos_forecast_volatility_rmse",
        "oos_forecast_volatility_mae",
        "oos_forecast_volatility_correlation",
        "oos_forecast_variance_rmse",
        "oos_forecast_variance_mae",
        "oos_forecast_variance_correlation",
        "oos_forecast_variance_qlike",
        "oos_total_predictive_nll",
        "oos_mean_predictive_nll",
        "score_mse",
        "density_integrated_squared_error",
        "runtime_seconds",
    )
    for column in required_result_columns:
        if column not in results:
            results[column] = math.nan
    results["analysis_eligible"] = results["analysis_eligible"].fillna(False).astype(bool)
    diagnostics = pd.concat(
        [item.neural_diagnostics for item in artifacts],
        ignore_index=True,
        sort=False,
    )
    score_replications = pd.concat(
        [item.score_metrics for item in artifacts],
        ignore_index=True,
        sort=False,
    )
    density_replications = pd.concat(
        [item.density_metrics for item in artifacts],
        ignore_index=True,
        sort=False,
    )
    diagnostics = _ensure_frame_columns(
        diagnostics, ("dgp", "replication_id", "model")
    )
    score_replications = _ensure_frame_columns(
        score_replications,
        (
            "dgp",
            "replication_id",
            "model",
            "score_mse",
            "score_max_abs_error",
            "score_integrated_squared_error",
        ),
    )
    density_replications = _ensure_frame_columns(
        density_replications,
        (
            "dgp",
            "replication_id",
            "model",
            "density_mse",
            "density_integrated_squared_error",
        ),
    )
    failures = pd.concat(
        [item.failures for item in artifacts],
        ignore_index=True,
        sort=False,
    )
    convergence_history = pd.concat(
        [item.convergence_history for item in artifacts],
        ignore_index=True,
        sort=False,
    )
    selection_history = pd.concat(
        [item.selection_history for item in artifacts],
        ignore_index=True,
        sort=False,
    )
    selected = [
        item
        for item in artifacts
        if int(item.results["replication_id"].iloc[0]) == 1
    ]
    selected_paths = pd.concat(
        [item.paths for item in selected], ignore_index=True, sort=False
    )
    selected_score_grid = pd.concat(
        [item.score_grid for item in selected], ignore_index=True, sort=False
    )
    selected_density_grid = pd.concat(
        [item.density_grid for item in selected], ignore_index=True, sort=False
    )
    truth_diagnostics = _truth_diagnostics(
        [item.truth for item in artifacts],
        config=config,
    )

    parameter_summary = parameter_recovery_summary(results)
    volatility_metrics = (
        "insample_volatility_rmse",
        "insample_volatility_mae",
        "insample_volatility_correlation",
        "insample_variance_rmse",
        "insample_variance_mae",
        "insample_variance_correlation",
        "insample_variance_qlike",
    )
    forecast_metrics = (
        "oos_forecast_volatility_rmse",
        "oos_forecast_volatility_mae",
        "oos_forecast_volatility_correlation",
        "oos_forecast_variance_rmse",
        "oos_forecast_variance_mae",
        "oos_forecast_variance_correlation",
        "oos_forecast_variance_qlike",
        "oos_total_predictive_nll",
        "oos_mean_predictive_nll",
    )
    volatility_summary = _metric_summary(results, volatility_metrics)
    forecast_summary = _metric_summary(results, forecast_metrics)
    score_summary = _neural_metric_summary(
        score_replications,
        results,
        (
            "score_mse",
            "score_max_abs_error",
            "score_integrated_squared_error",
        ),
    )
    density_summary = _neural_metric_summary(
        density_replications,
        results,
        ("density_mse", "density_integrated_squared_error"),
    )
    paired, paired_summary = one_step_comparison(results)
    failure_rate_summary = (
        results.groupby(["dgp", "model"], sort=False)["analysis_eligible"]
        .agg(n_total="size", n_successful="sum")
        .reset_index()
    )
    failure_rate_summary["n_failed"] = (
        failure_rate_summary["n_total"] - failure_rate_summary["n_successful"]
    )
    failure_rate_summary["failure_rate"] = (
        failure_rate_summary["n_failed"] / failure_rate_summary["n_total"]
    )
    runtime_summary = (
        results.groupby(["dgp", "model"], sort=False)["runtime_seconds"]
        .agg(
            n_recorded="count",
            total_runtime_seconds="sum",
            mean_runtime_seconds="mean",
            median_runtime_seconds="median",
        )
        .reset_index()
    )

    output_files = {
        "replication_results.csv": results,
        "parameter_recovery_summary.csv": parameter_summary,
        "volatility_recovery_summary.csv": volatility_summary,
        "forecast_recovery_summary.csv": forecast_summary,
        "neural_density_diagnostics.csv": diagnostics,
        "score_recovery_replications.csv": score_replications,
        "score_recovery_summary.csv": score_summary,
        "density_recovery_replications.csv": density_replications,
        "density_recovery_summary.csv": density_summary,
        "failures.csv": failures,
        "failure_rate_summary.csv": failure_rate_summary,
        "simulation_truth_diagnostics.csv": truth_diagnostics,
        "selected_replication_paths.csv": selected_paths,
        "selected_replication_score_grid.csv": selected_score_grid,
        "selected_replication_density_grid.csv": selected_density_grid,
        "one_step_training_comparison.csv": paired,
        "one_step_training_comparison_summary.csv": paired_summary,
        "one_step_convergence_history.csv": convergence_history,
        "strict_selection_history.csv": selection_history,
        "runtime_summary.csv": runtime_summary,
    }
    for filename, frame in output_files.items():
        _atomic_write_csv(output_dir / filename, frame)

    actual_compute_runtime = results.loc[
        results["model"] != "GAS-NN-one-step-fixed50", "runtime_seconds"
    ].sum(skipna=True)
    completed_replications = results[["dgp", "replication_id"]].drop_duplicates()
    average_replication_runtime = float(actual_compute_runtime) / len(
        completed_replications
    )
    return {
        "completed_replication_count": len(completed_replications),
        "result_row_count": len(results),
        "analysis_eligible_result_count": int(results["analysis_eligible"].sum()),
        "actual_compute_runtime_seconds_from_model_timers": float(
            actual_compute_runtime
        ),
        "average_compute_runtime_seconds_per_dgp_replication": (
            average_replication_runtime
        ),
        "projected_compute_runtime_seconds_for_R100_both_dgps": (
            average_replication_runtime * 200.0
        ),
        "output_files": sorted(output_files),
    }


def _settings_match_for_resume(
    stored: Mapping[str, Any],
    requested: Mapping[str, Any],
) -> bool:
    stored_copy = dict(stored)
    requested_copy = dict(requested)
    stored_copy.pop("replications", None)
    requested_copy.pop("replications", None)
    return json.dumps(stored_copy, sort_keys=True) == json.dumps(
        requested_copy, sort_keys=True
    )


def _environment_metadata(device: torch.device) -> dict[str, Any]:
    cuda_name = None
    if torch.cuda.is_available():
        cuda_name = torch.cuda.get_device_name(device if device.type == "cuda" else 0)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": cuda_name,
        "device_used": str(device),
    }


def run_simulation_study(
    config: SimulationConfig,
    *,
    repository_root: str | Path,
    output_dir: str | Path,
    checkpoint_dir: str | Path,
    figure_dir: str | Path,
    resume: bool = False,
) -> dict[str, Any]:
    """Run or safely resume the staged Monte Carlo simulation study."""

    repository = Path(repository_root)
    output_root, checkpoint_root, figure_root = _simulation_artifact_roots(
        output_dir, checkpoint_dir, figure_dir
    )
    artifact_paths = {
        "output_dir": str(output_root),
        "checkpoint_dir": str(checkpoint_root),
        "figure_dir": str(figure_root),
    }
    config_path = output_root / "simulation_config.json"
    requested_settings = _json_ready(asdict(config))
    device = resolve_device(config.device)
    invocation_started = time.perf_counter()

    protocols: dict[str, FrozenProtocol] = {}
    existing_payload: dict[str, Any] | None = None
    pilot_two_histories: list[pd.DataFrame] = []
    pilot_joint_histories: list[pd.DataFrame] = []
    if config_path.exists():
        if not resume:
            raise FileExistsError(
                f"simulation output already exists; use --resume: {config_path}"
            )
        existing_payload = json.loads(config_path.read_text(encoding="utf-8"))
        if not _settings_match_for_resume(
            existing_payload["settings"], requested_settings
        ):
            raise ValueError("resume settings do not match the existing simulation")
        if config.replications < int(existing_payload["settings"]["replications"]):
            raise ValueError("resume cannot reduce the requested replication count")
        if existing_payload.get("artifact_paths") != artifact_paths:
            raise ValueError("resume directories do not match the existing simulation")
        protocols = {
            dgp: FrozenProtocol(**payload)
            for dgp, payload in existing_payload.get("frozen_protocols", {}).items()
        }
    else:
        if resume:
            raise FileNotFoundError(
                f"--resume requested but no simulation_config.json exists in {output_root}"
            )
        for root, label in (
            (output_root, "output"),
            (checkpoint_root, "checkpoint"),
            (figure_root, "figure"),
        ):
            if root.exists() and any(root.iterdir()):
                raise FileExistsError(
                    f"refusing to overwrite nonempty {label} directory: {root}"
                )
        output_root.mkdir(parents=True, exist_ok=True)
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        figure_root.mkdir(parents=True, exist_ok=True)

        # Persist the run identity before the potentially long pilot calibration.
        # A failed pilot can therefore be retried with --resume without deleting
        # or overwriting any completed protocol.
        existing_payload = {
            "schema_version": 1,
            "status": "calibrating_frozen_protocol",
            "settings": requested_settings,
            "frozen_protocols": {},
            "artifact_paths": artifact_paths,
            "run_invocations": [],
        }
        _atomic_write_json(config_path, existing_payload)

    checkpoint_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)

    if config.fitting_mode == "frozen_protocol":
        for dgp_index, dgp in enumerate(config.dgps, start=1):
            if dgp in protocols:
                continue
            pilot_seed = (
                config.base_simulation_seed
                + dgp_index * config.pilot_seed_offset
            )
            print(
                f"Calibrating frozen protocol for {dgp} with pilot seed "
                f"{pilot_seed}...",
                flush=True,
            )
            protocol, two_history, joint_history = calibrate_protocol(
                dgp,
                config=config,
                device=device,
                seed=pilot_seed,
            )
            protocols[dgp] = protocol
            pilot_two_histories.append(two_history)
            pilot_joint_histories.append(joint_history)
            two_history_path = output_root / "pilot_two_step_validation_history.csv"
            joint_history_path = output_root / "pilot_one_step_validation_history.csv"
            existing_two_history = (
                pd.read_csv(two_history_path)
                if two_history_path.is_file()
                else pd.DataFrame()
            )
            existing_joint_history = (
                pd.read_csv(joint_history_path)
                if joint_history_path.is_file()
                else pd.DataFrame()
            )
            _atomic_write_csv(
                two_history_path,
                pd.concat(
                    (existing_two_history, two_history),
                    ignore_index=True,
                    sort=False,
                ),
            )
            _atomic_write_csv(
                joint_history_path,
                pd.concat(
                    (existing_joint_history, joint_history),
                    ignore_index=True,
                    sort=False,
                ),
            )
            assert existing_payload is not None
            existing_payload["frozen_protocols"] = {
                name: asdict(value) for name, value in protocols.items()
            }
            _atomic_write_json(config_path, existing_payload)
            print(
                f"Frozen {dgp}: two-step epoch={protocol.two_step_epochs}; "
                f"one-step validation epoch={protocol.one_step_selected_epoch}",
                flush=True,
            )

    if config.fitting_mode == "frozen_protocol" and set(protocols) != set(
        config.dgps
    ):
        raise ValueError("stored frozen protocols do not cover all requested DGPs")

    run_payload: dict[str, Any] = {
        "schema_version": 1,
        "study_label": f"Monte Carlo simulation (R={config.replications} per DGP)",
        "status": "running",
        "settings": requested_settings,
        "artifact_paths": artifact_paths,
        "frozen_protocols": {
            dgp: asdict(protocol) for dgp, protocol in protocols.items()
        },
        "canonical_model": {
            "state": "f_t = log(h_t)",
            "negative_density_score": "psi(z) = -d log p(z) / dz",
            "gas_score": "s_t = 0.5 * (z_t * psi(z_t) - 1)",
            "recursion": "f_{t+1} = omega + alpha * s_t + beta * f_t",
            "score_scaling": "S_t = 1",
            "intercept_convention": "omega is the recursion intercept",
            "qlike": "mean(log(h_hat_t) + h_true_t / h_hat_t)",
        },
        "neural_estimator_input": (
            "observed simulated returns standardized with a permitted-sample RMS; "
            "latent true innovations are diagnostics only"
        ),
        "frozen_protocol_scope": (
            "one excluded pilot calibration per DGP; pilot paths are not Monte "
            "Carlo replications"
        ),
        "paired_one_step_implementation": (
            "one deterministic Adam trajectory, snapshot after update 50, then "
            "continue with unchanged optimizer state"
        ),
        "analysis_inclusion_rule": (
            "include only rows with optimizer_success, training_success, finite "
            "NLL, finite positive in-sample/OOS paths, zero variance-bound hits, "
            "and no recorded failure; a valid max-epoch nonconverged one-step "
            "estimate remains eligible and is separately flagged"
        ),
        "numerical_safeguards": {
            "variance_floor": config.variance_floor,
            "variance_ceiling": config.variance_ceiling,
            "joint_tail_rate_floor": config.tail_rate_floor,
            "joint_raw_variance_floor": config.raw_variance_floor,
            "GasModel_invalid_objective_penalty": 1e100,
            "effects": (
                "variance transitions are clipped and counted; joint tail/raw-"
                "variance safeguards are counted and make a checkpoint invalid; "
                "invalid SciPy objectives receive a finite optimizer penalty"
            ),
        },
        "environment": _environment_metadata(device),
        "source_hashes": _source_hashes(repository),
        "run_invocations": list((existing_payload or {}).get("run_invocations", [])),
    }
    _atomic_write_json(config_path, run_payload)

    completed_artifacts: list[ReplicationArtifacts] = []
    for dgp in config.dgps:
        for replication_id in range(1, config.replications + 1):
            directory = _replication_directory(
                output_root, dgp, replication_id
            )
            if resume and (directory / "complete.json").is_file():
                print(
                    f"Skipping completed {dgp} replication {replication_id}.",
                    flush=True,
                )
                artifacts = load_replication_artifacts(
                    output_dir=output_root,
                    dgp=dgp,
                    replication_id=replication_id,
                )
            else:
                print(
                    f"Running {dgp} replication {replication_id}/"
                    f"{config.replications} (DGP seed "
                    f"{config.base_simulation_seed + replication_id})...",
                    flush=True,
                )
                started = time.perf_counter()
                try:
                    artifacts = run_replication(
                        dgp,
                        replication_id,
                        config=config,
                        device=device,
                        frozen_protocol=protocols.get(dgp),
                        checkpoint_dir=checkpoint_root,
                    )
                    save_replication_artifacts(
                        artifacts,
                        output_dir=output_root,
                        dgp=dgp,
                        replication_id=replication_id,
                        config=config,
                    )
                except Exception:
                    error_payload = {
                        "dgp": dgp,
                        "replication_id": replication_id,
                        "dgp_seed": config.base_simulation_seed + replication_id,
                        "traceback": traceback.format_exc(),
                    }
                    _atomic_write_json(directory / "replication_crash.json", error_payload)
                    raise
                print(
                    f"Completed {dgp} replication {replication_id} in "
                    f"{time.perf_counter() - started:.1f} seconds.",
                    flush=True,
                )
            completed_artifacts.append(artifacts)

    aggregation = aggregate_simulation_outputs(
        completed_artifacts,
        output_dir=output_root,
        config=config,
    )
    invocation_seconds = time.perf_counter() - invocation_started
    run_payload["status"] = "complete"
    run_payload["aggregation"] = aggregation
    run_payload["run_invocations"].append(
        {
            "resume": resume,
            "requested_replications_per_dgp": config.replications,
            "wall_clock_seconds": invocation_seconds,
            "completed_unix_time": time.time(),
        }
    )
    _atomic_write_json(config_path, run_payload)
    return run_payload


__all__ = [
    "DGP_ORDER",
    "MODEL_ORDER",
    "NEURAL_MODEL_ORDER",
    "FrozenProtocol",
    "ReplicationArtifacts",
    "SimulatedGasPath",
    "SimulationConfig",
    "aggregate_simulation_outputs",
    "canonical_joint_result",
    "density_moments",
    "fit_two_step_model",
    "latent_recovery_metrics",
    "neural_density_diagnostics",
    "neural_recovery_metrics",
    "one_step_comparison",
    "parameter_recovery_summary",
    "resolve_device",
    "run_replication",
    "run_simulation_study",
    "select_joint_epoch",
    "select_two_step_epoch",
    "simulate_gas_dgp",
    "train_joint_pair",
    "true_density_score",
    "true_log_density",
]
