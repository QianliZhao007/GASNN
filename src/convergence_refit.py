"""Training diagnostics, frozen likelihoods and fitting-window API.

Model convention: psi=-d log p/dz, f=log(h), S=1,
s=.5*(z*psi_id(z)-1), f_next=omega+alpha*s+beta*f. Omega is the
recursion intercept; alpha>0 and 0<beta<.999 retain the existing transforms.
Initial h is the fitting sample mean squared demeaned percentage return.
The normalized density uses the existing analytical tails and affine
identification. All floors/bounds below come from InSampleArchitectureConfig;
their activation disqualifies a training checkpoint, never proves convergence.

No validation arrays enter TrainingSession, run_training_policy, or fit_window.
Validation is evaluated separately.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .gas import GasModel, NeuralInnovation
from .insample_architecture import (
    InSampleArchitectureConfig, architecture_spec, copy_state_dict,
    state_checksum, seed_torch, synchronize, _joint_optimizer, _l2_penalty,
    _assert_finite_gradients, make_warm_started_joint_model,
    identified_density_quadrature_diagnostics,
)
from .joint_gas_nn import JointGasNN, density_diagnostics_as_floats
from .score_nn import NegativeLogDensityDerivativeNN, boundary_penalized_score_matching_loss, evaluate_boundary_diagnostics
from .refit_stopping import TrainingCheckpoint, PlateauMonitor, CHECK_EVERY, MAX_REFIT_EPOCHS, load_protocol


@dataclass
class TimingLedger:
    """Exclusive components. Wall totals are separately labeled inclusive."""
    rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, component: str, seconds: float, *, observations: int = 0,
            inclusive: bool = False) -> None:
        self.rows.append(dict(component=component, seconds=float(seconds),
                              observation_count=int(observations), inclusive=inclusive))

    def total(self, component: str) -> float:
        return sum(r["seconds"] for r in self.rows if r["component"] == component)


@dataclass(frozen=True)
class PreparedDensity:
    score: np.ndarray
    logpdf: np.ndarray
    mean: float
    scale: float
    boundary: float
    diagnostics: dict[str, Any]
    checksum: str


@dataclass
class FrozenPath:
    log_variance: np.ndarray
    conditional_variance: np.ndarray
    standardized_residuals: np.ndarray
    scores: np.ndarray
    loglikelihood_contributions: np.ndarray
    variance_bound_hits: np.ndarray
    terminal_next_log_variance: float
    terminal_next_variance_bound_hit: bool

    @property
    def mean_nll(self) -> float:
        return -float(np.mean(self.loglikelihood_contributions))

    @property
    def valid(self) -> bool:
        return bool(all(np.isfinite(a).all() for a in (
            self.log_variance, self.conditional_variance, self.standardized_residuals,
            self.scores, self.loglikelihood_contributions))
            and not self.variance_bound_hits.any()
            and not self.terminal_next_variance_bound_hit
            and math.isfinite(self.terminal_next_log_variance))


def prepare_joint_density(model: JointGasNN, config: InSampleArchitectureConfig,
                          ledger: TimingLedger | None = None) -> PreparedDensity:
    """One no-grad reconstruction; reuse the same arrays for train/continuation."""
    started = time.perf_counter()
    with torch.no_grad():
        density = model.reconstruct_density()
        diagnostics = density_diagnostics_as_floats(
            density, boundary_threshold=config.boundary_threshold,
            boundary_penalty_weight=config.boundary_penalty_weight)
        score = density.raw_score_grid.detach().cpu().double().numpy().copy()
        logpdf = density.raw_logpdf_grid.detach().cpu().double().numpy().copy()
        grid = density.grid.detach().cpu().double().numpy()
    if ledger is not None:
        ledger.add("checkpoint_density_preparation", time.perf_counter() - started)
    started = time.perf_counter()
    m, a = diagnostics["raw_mean_m"], diagnostics["raw_std_a"]
    if math.isfinite(a) and a > 0 and math.isfinite(m):
        diagnostics.update(identified_density_quadrature_diagnostics(
            (grid - m) / a, logpdf + math.log(a),
            left_score=a * score[0], right_score=a * score[-1]))
    if ledger is not None:
        ledger.add("diagnostics", time.perf_counter() - started)
    return PreparedDensity(score, logpdf, m, a, config.boundary, diagnostics, state_checksum(model))


def frozen_filter(returns: np.ndarray, density: PreparedDensity,
                  parameters: Mapping[str, float], *, initial_log_variance: float,
                  config: InSampleArchitectureConfig) -> FrozenPath:
    """Forward-only equivalent of the joint uniform-raw-grid filter.

    Uses the identical prepared Torch density and interpolation algebra, with
    no backward tape. Bounds are the inherited numerical bounds, counted on
    both likelihood-bearing states and the terminal forecast. No extra floor,
    truncation of the tails, or new filtering model is introduced.
    """
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("frozen likelihood needs a finite nonempty return vector")
    if not math.isfinite(density.scale) or density.scale <= 0:
        raise ValueError("invalid density scale")
    omega, alpha, beta = (float(parameters[k]) for k in ("omega", "alpha", "beta"))
    lower, upper = math.log(config.variance_floor), math.log(config.variance_ceiling)
    f = min(max(initial_log_variance, lower), upper)
    hit = initial_log_variance < lower or initial_log_variance > upper
    arrays = np.empty((5, len(values)), dtype=np.float64)
    hits = np.empty(len(values), dtype=bool)
    step = 2 * density.boundary / (len(density.score) - 1)
    log_scale = math.log(density.scale)
    for i, y in enumerate(values):
        z = float(y) * math.exp(-0.5 * f)
        x = density.mean + density.scale * z
        if x < -density.boundary:
            psi = float(density.score[0])
            lp = float(density.logpdf[0]) - psi * (x + density.boundary)
        elif x > density.boundary:
            psi = float(density.score[-1])
            lp = float(density.logpdf[-1]) - psi * (x - density.boundary)
        else:
            position = min(max((x + density.boundary) / step, 0.0), len(density.score) - 1.0)
            lo = int(math.floor(position))
            hi = min(lo + 1, len(density.score) - 1)
            w = position - lo
            psi = float(density.score[lo]) * (1.0 - w) + float(density.score[hi]) * w
            lp = float(density.logpdf[lo]) * (1.0 - w) + float(density.logpdf[hi]) * w
        score = 0.5 * (z * density.scale * psi - 1.0)
        arrays[:, i] = f, math.exp(f), z, score, log_scale + lp - 0.5 * f
        hits[i] = hit
        next_f = omega + alpha * score + beta * f
        hit = next_f < lower or next_f > upper
        f = min(max(next_f, lower), upper)
    return FrozenPath(*arrays, hits, f, bool(hit))


def density_valid(d: Mapping[str, Any], config: InSampleArchitectureConfig) -> bool:
    finite_positive = all(math.isfinite(float(d.get(k, math.nan))) and float(d[k]) > 0
                          for k in ("raw_C", "raw_variance_a2", "raw_std_a"))
    moments = all(math.isfinite(float(d.get(k, math.nan))) and abs(float(d[k]) - target) <= config.identified_density_tolerance
                  for k, target in (("identified_density_integral", 1), ("identified_density_mean", 0), ("identified_density_variance", 1)))
    return bool(finite_positive and moments and d.get("boundary_valid", False)
                and math.isfinite(float(d.get("raw_mean_m", math.nan)))
                and d.get("tail_safeguard_hit_count", 0) == 0
                and d.get("raw_variance_safeguard_hit_count", 0) == 0)


def two_step_checkpoint(model: NegativeLogDensityDerivativeNN, tensor: torch.Tensor,
                        epoch: int, config: InSampleArchitectureConfig,
                        ledger: TimingLedger) -> tuple[dict[str, Any], NeuralInnovation | None]:
    started = time.perf_counter()
    # Input differentiation is needed, but no backward/parameter-grad write occurs.
    with torch.enable_grad():
        total, matching, left, right = boundary_penalized_score_matching_loss(
            model, tensor, boundary=config.boundary, threshold=config.boundary_threshold,
            penalty_weight=config.boundary_penalty_weight)
    boundary = evaluate_boundary_diagnostics(model, boundary=config.boundary,
                                              threshold=config.boundary_threshold)
    l2 = _l2_penalty(model, config.nn_weight_decay)
    row = dict(epoch=epoch, data_loss=float(matching.detach().cpu()),
               explicit_objective=float(total.detach().cpu()), nn_l2_penalty=l2,
               effective_objective=float(total.detach().cpu()) + l2,
               weighted_boundary_penalty=config.boundary_penalty_weight * float((left + right).detach().cpu()),
               **asdict(boundary), boundary_valid=boundary.boundary_valid,
               checksum=state_checksum(model), training_rule_valid=False,
               evaluation_convention="same post-update parameters; epoch zero before updates",
               invalid_reason="invalid neural boundary signs", tail_safeguard_hit_count=0,
               raw_variance_safeguard_hit_count=0)
    ledger.add("diagnostics", time.perf_counter() - started, observations=tensor.numel())
    innovation = None
    if boundary.boundary_valid:
        started = time.perf_counter()
        try:
            innovation = NeuralInnovation(model, integration_limit=config.boundary,
                integration_points=config.integration_points, standardize=True)
            row.update(raw_C=innovation.normalizer, raw_log_C=innovation.log_normalizer,
                       raw_mean_m=innovation.raw_mean, raw_variance_a2=innovation.raw_variance,
                       raw_std_a=innovation.raw_standard_deviation,
                       tail_safeguard_hit_count=int(-innovation._raw_left_score < config.tail_rate_floor)
                                              + int(innovation._raw_right_score < config.tail_rate_floor),
                       raw_variance_safeguard_hit_count=int(innovation.raw_variance < config.raw_variance_floor))
        except (ValueError, FloatingPointError, OverflowError) as error:
            row["invalid_reason"] = f"{type(error).__name__}: {error}"
        ledger.add("checkpoint_density_preparation", time.perf_counter() - started)
        started = time.perf_counter()
        if innovation is not None:
            row.update(identified_density_quadrature_diagnostics(
                innovation.grid, innovation._logpdf_grid,
                left_score=innovation._left_score, right_score=innovation._right_score))
            row["training_rule_valid"] = bool(density_valid(row, config)
                and all(torch.isfinite(p).all().item() for p in model.parameters())
                and math.isfinite(row["data_loss"]) and math.isfinite(row["effective_objective"]))
            row["invalid_reason"] = "" if row["training_rule_valid"] else "non-finite objective/weights or density audit/safeguard failure"
        ledger.add("diagnostics", time.perf_counter() - started)
    return row, innovation


def joint_checkpoint(model: JointGasNN, returns: np.ndarray, epoch: int,
                     config: InSampleArchitectureConfig, ledger: TimingLedger
                     ) -> tuple[dict[str, Any], PreparedDensity, FrozenPath]:
    prepared = prepare_joint_density(model, config, ledger)
    started = time.perf_counter()
    path = frozen_filter(returns, prepared, model.constrained_parameters_as_floats(),
        initial_log_variance=math.log(float(np.mean(np.square(returns)))), config=config)
    ledger.add("training_refiltering", time.perf_counter() - started, observations=len(returns))
    started = time.perf_counter()
    l2 = _l2_penalty(model, config.nn_weight_decay)
    penalty = prepared.diagnostics["weighted_boundary_penalty"]
    objective = path.mean_nll + penalty + l2
    parameters = model.constrained_parameters_as_floats()
    valid_parameters = (all(math.isfinite(v) for v in parameters.values()) and parameters["alpha"] > 0
                        and 0 < parameters["beta"] < .999)
    valid = bool(density_valid(prepared.diagnostics, config) and path.valid and valid_parameters
                 and math.isfinite(objective) and all(torch.isfinite(p).all().item() for p in model.parameters()))
    row = dict(epoch=epoch, data_loss=path.mean_nll,
               explicit_objective=path.mean_nll + penalty, nn_l2_penalty=l2,
               effective_objective=objective, **prepared.diagnostics, **parameters,
               training_rule_valid=valid, training_variance_bound_hits=int(path.variance_bound_hits.sum()),
               training_path_valid=path.valid, terminal_next_log_variance=path.terminal_next_log_variance,
               terminal_next_variance_bound_hit=path.terminal_next_variance_bound_hit,
               checksum=prepared.checksum,
               evaluation_convention="same post-update parameters; epoch zero before updates",
               invalid_reason="" if valid else "training density/path/parameters/safeguard audit failed")
    ledger.add("diagnostics", time.perf_counter() - started)
    return row, prepared, path


def training_point(row: Mapping[str, Any], *, gas_nll: bool = False) -> TrainingCheckpoint:
    # GAS-NLL is an explicitly separate, nondeployable diagnostic monitor.
    data = row.get("training_gas_mean_nll", math.nan) if gas_nll else row["data_loss"]
    valid = row.get("training_gas_valid", False) if gas_nll else row["training_rule_valid"]
    return TrainingCheckpoint(int(row["epoch"]), float(data),
        float(row["effective_objective"]), bool(valid), str(row["checksum"]))


class TrainingSession:
    """One chronological full-batch trajectory; extend without resetting Adam.

    Score fitting uses float32; joint fitting uses the configured likelihood
    precision.
    Statistics have no validation dependency and never change the optimizer/RNG.
    """

    def __init__(self, spec: str, returns: np.ndarray, *, config: InSampleArchitectureConfig,
                 device: torch.device, joint_model: JointGasNN | None = None) -> None:
        self.spec = architecture_spec(spec)
        self.config, self.device = config, device
        self.returns = np.asarray(returns, dtype=np.float64).copy()
        if self.returns.ndim != 1 or len(self.returns) < 2 or not np.isfinite(self.returns).all() or np.var(self.returns) <= 0:
            raise ValueError("fitting returns must be a finite varying vector")
        self.joint = joint_model is not None
        if self.joint:
            self.model = joint_model
            if joint_model.score_model.config != self.spec.network_config:
                raise ValueError("joint initializer architecture mismatch")
            self.optimizer = _joint_optimizer(self.model, config)
            values = self.returns
        else:
            seed_torch(config.seed)
            self.model = NegativeLogDensityDerivativeNN(self.spec.network_config).to(device=device, dtype=torch.float32)
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate,
                                              weight_decay=config.nn_weight_decay)
            values = self.returns / float(np.std(self.returns, ddof=0))
        assert len(self.optimizer.state) == 0
        self.initialization_checksum = state_checksum(self.model)
        reference = next(self.model.parameters())
        self.tensor = torch.as_tensor(values, dtype=reference.dtype, device=reference.device)
        self.initial_variance = float(np.mean(np.square(self.returns)))
        self.epoch = 0
        self.ledger = TimingLedger()
        self.history: list[dict[str, Any]] = []
        self.states: dict[int, dict[str, torch.Tensor]] = {}
        self.prepared = None
        self.path = None
        self.gradient_norm = None
        self.previous_vector = None

    def update(self) -> None:
        started = time.perf_counter()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        if self.joint:
            totals = self.model.likelihood_totals(self.tensor, initial_variance=self.initial_variance)
            objective = totals.data_mean_nll + self.config.boundary_penalty_weight * totals.density.boundary_penalty
        else:
            objective, _, _, _ = boundary_penalized_score_matching_loss(
                self.model, self.tensor, boundary=self.config.boundary,
                threshold=self.config.boundary_threshold, penalty_weight=self.config.boundary_penalty_weight)
        if not torch.isfinite(objective):
            raise FloatingPointError(f"non-finite optimization objective at update {self.epoch + 1}")
        objective.backward()
        _assert_finite_gradients(self.model, self.epoch + 1)
        # Reuse the gradient from the actual update, explicitly labeled pre-update.
        # No additional backward pass is made for a diagnostic gradient.
        if (self.epoch + 1) % CHECK_EVERY == 0:
            score_model = self.model.score_model if self.joint else self.model
            score_ids = {id(p) for p in score_model.parameters()}
            self.gradient_norm = math.sqrt(sum(float((p.grad.detach().double()
                + (self.config.nn_weight_decay * p.detach().double() if id(p) in score_ids else 0)).square().sum().cpu())
                for p in self.model.parameters()))
        self.optimizer.step()
        self.epoch += 1
        synchronize(self.device)
        self.ledger.add("joint_optimization" if self.joint else "nn_optimization", time.perf_counter() - started,
                        observations=len(self.returns))

    def checkpoint(self) -> dict[str, Any]:
        if self.epoch % CHECK_EVERY:
            raise ValueError("diagnostics require a scheduled checkpoint")
        if self.history and self.history[-1]["epoch"] == self.epoch:
            return self.history[-1]
        if self.joint:
            row, self.prepared, self.path = joint_checkpoint(self.model, self.returns, self.epoch, self.config, self.ledger)
        else:
            row, self.prepared = two_step_checkpoint(self.model, self.tensor, self.epoch, self.config, self.ledger)
        started = time.perf_counter()
        vector = torch.cat([p.detach().cpu().double().flatten() for p in self.model.parameters()])
        row.update(architecture=self.spec.label, estimator="one_step" if self.joint else "two_step",
                   optimization_seconds_so_far=self.ledger.total("joint_optimization" if self.joint else "nn_optimization"),
                   cheap_diagnostics_seconds_so_far=sum(self.ledger.total(c) for c in (
                       "checkpoint_density_preparation", "training_refiltering", "diagnostics")),
                   gradient_norm=self.gradient_norm,
                   gradient_evaluation_convention="gradient used by last update, at epoch e-1; absent at zero",
                   parameter_change_norm=float(torch.linalg.vector_norm(vector - self.previous_vector)) if self.previous_vector is not None else None,
                   optimizer_state_warm_started=False)
        self.previous_vector = vector
        self.history.append(row)
        self.states[self.epoch] = copy_state_dict(self.model)
        self.ledger.add("diagnostics", time.perf_counter() - started)
        return row

    def advance_to(self, epoch: int):
        """Yield each new checkpoint; caller may add calibration-only columns."""
        if epoch < self.epoch or epoch % CHECK_EVERY:
            raise ValueError("trajectory horizon must be a later scheduled checkpoint")
        if not self.history:
            yield self.checkpoint()
        while self.epoch < epoch:
            self.update()
            if self.epoch % CHECK_EVERY == 0:
                yield self.checkpoint()


def run_training_policy(session: TrainingSession, *, epsilon: float | None,
                        maximum_epochs: int = MAX_REFIT_EPOCHS) -> dict[str, Any]:
    """Stop on fitting data only and restore the permitted eligible checkpoint.

    epsilon=None is the labeled two-step fixed-budget terminal-state fallback.
    """
    if maximum_epochs < CHECK_EVERY or maximum_epochs % CHECK_EVERY:
        raise ValueError("maximum_epochs must be positive and on the checkpoint grid")
    if session.epoch or session.history:
        raise ValueError("refit policies require a fresh session and monitor")
    if epsilon is None and session.joint:
        raise ValueError("one-step fixed-budget fallback is not an accepted training policy")
    started = time.perf_counter()
    monitor = PlateauMonitor(epsilon) if epsilon is not None else None
    stop_reason = "fixed_budget_fallback" if monitor is None else "max_epochs_reached"
    error_reason = ""
    stopping_seconds = 0.0
    try:
        for row in session.advance_to(maximum_epochs):
            if monitor is not None:
                check_start = time.perf_counter()
                changes = monitor.observe(training_point(row))
                row.update(changes)
                stopping_seconds += time.perf_counter() - check_start
                if monitor.stop_epoch is not None:
                    stop_reason = "practical_plateau"
                    break
    except (FloatingPointError, RuntimeError, ValueError, OverflowError) as error:
        stop_reason = "fatal_numerical_failure"
        error_reason = f"{type(error).__name__}: {error}"
    returned = (monitor.returned or monitor.best) if monitor else None
    returned_epoch = returned.epoch if returned else (session.epoch if monitor is None and session.history and session.history[-1]["training_rule_valid"] and stop_reason != "fatal_numerical_failure" else None)
    if returned_epoch is None and stop_reason != "fatal_numerical_failure":
        stop_reason = "no_valid_checkpoint"
    if returned_epoch is not None:
        session.model.load_state_dict(session.states[returned_epoch])
    session.ledger.add("stopping_monitor", stopping_seconds)
    runtime = time.perf_counter() - started
    session.ledger.add("training_wall_total", runtime, inclusive=True)
    returned_row = next((r for r in session.history if r["epoch"] == returned_epoch), {})
    return dict(stop_epoch=session.epoch, returned_epoch=returned_epoch,
        initialization_checksum=session.initialization_checksum,
        returned_checksum=returned_row.get("checksum"),
        stop_reason=stop_reason, error_reason=error_reason,
        convergence_reached=stop_reason == "practical_plateau",
        speed_target_met=stop_reason == "practical_plateau" and session.epoch <= 150,
        training_success=returned_epoch is not None and stop_reason != "fatal_numerical_failure",
        maximum_epochs=maximum_epochs, epsilon=epsilon,
        checkpoint_return_policy="strict_best_eligible_effective_objective_prefix" if monitor else "fixed_budget_terminal_checkpoint",
        data_loss=returned_row.get("data_loss"), effective_objective=returned_row.get("effective_objective"),
        boundary_valid=returned_row.get("boundary_valid"),
        tail_safeguard_hit_count=returned_row.get("tail_safeguard_hit_count"),
        raw_variance_safeguard_hit_count=returned_row.get("raw_variance_safeguard_hit_count"),
        runtime_seconds=runtime, stopping_monitor_seconds=stopping_seconds,
        **{k: session.history[-1].get(k) if session.history else None for k in ("d_data", "d_objective", "streak")})


def fit_two_step_solution(session: TrainingSession) -> tuple[GasModel, Any]:
    """Exactly one three-start GAS estimation after the returned NN is restored."""
    started = time.perf_counter()
    config = session.config
    innovation = NeuralInnovation(session.model, integration_limit=config.boundary,
        integration_points=config.integration_points, standardize=True)
    session.ledger.add("returned_density_preparation", time.perf_counter() - started)
    model = GasModel("neural", neural_innovation=innovation, variance_floor=config.variance_floor,
                     variance_ceiling=config.variance_ceiling, standardize_neural_density=True)
    started = time.perf_counter()
    result = model.fit(session.returns, number_of_starts=3)
    session.ledger.add("gas_optimization", time.perf_counter() - started, observations=len(session.returns))
    if not result.success or result.variance_bound_hit_count or not np.isfinite(result.negative_loglikelihood):
        raise RuntimeError(f"returned two-step GAS fit failed: {result.message}")
    return model, result


def fit_window(returns: np.ndarray, protocol_path: Path, *, expected_protocol_hash: str,
               device: torch.device) -> dict[str, Any]:
    """Allowed fitting-window percentage returns + frozen protocol -> fitted pipeline.

    Both NN and optimizer states reset each call/origin. No validation/future
    arrays, cross-origin warm starts, policy selection, or sample-size scaling.
    The protocol/hash are checked before touching the provided fitting sample.
    """
    protocol = load_protocol(protocol_path, expected_protocol_hash)
    config = InSampleArchitectureConfig(**protocol["training_config"])
    if protocol["maximum_refit_epochs"] != MAX_REFIT_EPOCHS:
        raise ValueError("the protocol must retain the 1000-update safety budget")
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all() or np.std(values) <= 0:
        raise ValueError("fitting window must contain finite variation")
    mean, std = float(values.mean()), float(values.std(ddof=0))
    fitting = values - mean
    started = time.perf_counter()
    two = TrainingSession(protocol["architecture"], fitting, config=config, device=device)
    summary_two = run_training_policy(two, epsilon=protocol["two_step_policy"].get("epsilon"))
    if not summary_two["training_success"]:
        return dict(status=summary_two["stop_reason"], two_step=two, two_step_summary=summary_two,
                    one_step=None, protocol_hash=expected_protocol_hash)
    gas_model, gas_fit = fit_two_step_solution(two)
    summary_two["training_gas_mean_nll"] = gas_fit.negative_loglikelihood / len(fitting)
    summary_two["gas_optimization_seconds"] = two.ledger.total("gas_optimization")
    joint, audit = make_warm_started_joint_model(protocol["architecture"], two.model, gas_fit.parameters,
                                                config=config, device=device)
    one = TrainingSession(protocol["architecture"], fitting, config=config, device=device, joint_model=joint)
    summary_one = run_training_policy(one, epsilon=protocol["one_step_policy"]["epsilon"])
    return dict(status="completed" if summary_one["training_success"] else summary_one["stop_reason"],
                two_step=two, one_step=one, two_step_summary=summary_two, one_step_summary=summary_one,
                two_step_gas_model=gas_model, two_step_gas_fit=gas_fit, warm_start_audit=asdict(audit),
                fitting_mean=mean, fitting_std=std, n_obs=len(fitting), protocol_hash=expected_protocol_hash,
                pipeline_runtime_seconds=time.perf_counter() - started)
