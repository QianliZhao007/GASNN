"""Differentiable joint-likelihood neural GAS estimation.

The canonical state is log conditional variance,

    f[t + 1] = omega + alpha * s[t] + beta * f[t],
    s[t] = 0.5 * (z[t] * psi_id(z[t]) - 1),

with ``psi = -d log(p) / dz`` and ``S_t = 1``.  Unlike the
two-step estimator, this module reconstructs and identifies the neural
innovation density inside each likelihood evaluation, so gradients reach both
the score-network and GAS parameters.

The finite reconstruction grid is supplemented by the same constant-score
exponential tails used by :class:`src.gas.NeuralInnovation`.  A named tail
rate floor is used only to keep intermediate invalid optimizer states finite;
its use is counted, and boundary-invalid checkpoints are never eligible for
selection.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .score_nn import NegativeLogDensityDerivativeNN, ScoreNetworkConfig


@dataclass(frozen=True)
class JointGasNNConfig:
    """Numerical and model settings for differentiable density reconstruction."""

    boundary: float = 40.0
    integration_points: int = 40_001
    boundary_threshold: float = 0.01
    boundary_penalty_weight: float = 0.1
    tail_rate_floor: float = 1e-8
    raw_variance_floor: float = 1e-12
    variance_floor: float = 1e-8
    variance_ceiling: float = 1e8

    def __post_init__(self) -> None:
        if not math.isfinite(self.boundary) or self.boundary <= 0:
            raise ValueError("boundary must be positive and finite")
        if self.integration_points < 1_001 or self.integration_points % 2 == 0:
            raise ValueError("integration_points must be an odd integer >= 1001")
        if (
            not math.isfinite(self.boundary_threshold)
            or self.boundary_threshold <= 0
        ):
            raise ValueError("boundary_threshold must be positive and finite")
        if (
            not math.isfinite(self.boundary_penalty_weight)
            or self.boundary_penalty_weight <= 0
        ):
            raise ValueError("boundary_penalty_weight must be positive and finite")
        if not 0 < self.tail_rate_floor < self.boundary_threshold:
            raise ValueError(
                "tail_rate_floor must be positive and below boundary_threshold"
            )
        if self.raw_variance_floor <= 0:
            raise ValueError("raw_variance_floor must be positive")
        if not 0 < self.variance_floor < self.variance_ceiling:
            raise ValueError("variance bounds must satisfy 0 < floor < ceiling")


@dataclass(frozen=True)
class DifferentiableDensity:
    """Tensor-valued raw and identified density reconstruction diagnostics."""

    grid: Tensor
    raw_score_grid: Tensor
    raw_logpdf_grid: Tensor
    raw_C: Tensor
    raw_log_C: Tensor
    raw_mean: Tensor
    raw_variance: Tensor
    raw_standard_deviation: Tensor
    psi_left: Tensor
    psi_right: Tensor
    penalty_left: Tensor
    penalty_right: Tensor
    tail_safeguard_hit_count: Tensor
    raw_variance_safeguard_hit_count: Tensor

    @property
    def boundary_penalty(self) -> Tensor:
        return self.penalty_left + self.penalty_right

@dataclass(frozen=True)
class JointGasEvaluation:
    """One differentiable likelihood/filter evaluation."""

    density: DifferentiableDensity
    omega: Tensor
    alpha: Tensor
    beta: Tensor
    log_variance: Tensor
    conditional_variance: Tensor
    standardized_residuals: Tensor
    scores: Tensor
    loglikelihood_contributions: Tensor
    variance_bound_hits: Tensor

    @property
    def data_total_nll(self) -> Tensor:
        return -self.loglikelihood_contributions.sum()

    @property
    def data_mean_nll(self) -> Tensor:
        return -self.loglikelihood_contributions.mean()


@dataclass(frozen=True)
class JointLikelihoodTotals:
    """Memory-efficient likelihood totals from the differentiable compiled loop."""

    density: DifferentiableDensity
    omega: Tensor
    alpha: Tensor
    beta: Tensor
    total_loglikelihood: Tensor
    observation_count: int
    terminal_next_log_variance: Tensor
    terminal_next_variance_bound_hit: Tensor
    variance_bound_hit_count: Tensor

    @property
    def data_total_nll(self) -> Tensor:
        return -self.total_loglikelihood

    @property
    def data_mean_nll(self) -> Tensor:
        return -self.total_loglikelihood / self.observation_count


def _interpolate_raw_density(
    raw_x: Tensor,
    raw_score_grid: Tensor,
    raw_logpdf_grid: Tensor,
    boundary: float,
) -> tuple[Tensor, Tensor]:
    """Evaluate the constant-tail density and score on a uniform raw grid."""

    number_of_grid_points = raw_score_grid.numel()
    grid_step = (2.0 * boundary) / float(number_of_grid_points - 1)
    raw_position = (raw_x + boundary) / grid_step
    clipped_position = torch.clamp(
        raw_position,
        0.0,
        float(number_of_grid_points - 1),
    )
    lower_index = torch.floor(clipped_position).to(torch.long)
    upper_index = torch.clamp(lower_index + 1, max=number_of_grid_points - 1)
    interpolation_weight = clipped_position - lower_index.to(
        dtype=clipped_position.dtype
    )
    lower_score = torch.gather(raw_score_grid, 0, lower_index.reshape(1))[0]
    upper_score = torch.gather(raw_score_grid, 0, upper_index.reshape(1))[0]
    lower_logpdf = torch.gather(raw_logpdf_grid, 0, lower_index.reshape(1))[0]
    upper_logpdf = torch.gather(raw_logpdf_grid, 0, upper_index.reshape(1))[0]
    raw_score = (
        lower_score * (1.0 - interpolation_weight)
        + upper_score * interpolation_weight
    )
    interpolated_raw_logpdf = (
        lower_logpdf * (1.0 - interpolation_weight)
        + upper_logpdf * interpolation_weight
    )
    raw_logpdf = torch.where(
        raw_x < -boundary,
        raw_logpdf_grid[0] - raw_score_grid[0] * (raw_x + boundary),
        torch.where(
            raw_x > boundary,
            raw_logpdf_grid[-1] - raw_score_grid[-1] * (raw_x - boundary),
            interpolated_raw_logpdf,
        ),
    )
    return raw_score, raw_logpdf


class _AdjointGasLikelihood(torch.autograd.Function):
    """Custom reverse-mode adjoint for the scalar GAS recurrence.

    Building a generic autograd graph containing thousands of scalar filter
    steps is dominated by graph and GPU-kernel overhead.  This function keeps
    the density reconstruction in ordinary PyTorch autograd, performs the
    scalar recursion on detached CPU torch tensors, and supplies the exact
    piecewise-linear reverse recursion.  Gradients returned for the raw score
    grid, raw log-density grid, raw moments, and GAS parameters reconnect to
    the neural network and differentiable identification graph.
    """

    @staticmethod
    def forward(
        ctx: Any,
        returns: Tensor,
        initial_log_variance: Tensor,
        raw_score_grid: Tensor,
        raw_logpdf_grid: Tensor,
        raw_mean: Tensor,
        raw_standard_deviation: Tensor,
        omega: Tensor,
        alpha: Tensor,
        beta: Tensor,
        boundary: float,
        minimum_log_variance: float,
        maximum_log_variance: float,
    ) -> Tensor:
        returns_cpu = returns.detach().to(device="cpu", dtype=torch.float64)
        score_cpu = raw_score_grid.detach().to(device="cpu", dtype=torch.float64)
        logpdf_cpu = raw_logpdf_grid.detach().to(
            device="cpu", dtype=torch.float64
        )
        raw_m = float(raw_mean.detach().cpu())
        raw_a = float(raw_standard_deviation.detach().cpu())
        omega_value = float(omega.detach().cpu())
        alpha_value = float(alpha.detach().cpu())
        beta_value = float(beta.detach().cpu())
        grid_points = int(score_cpu.numel())
        grid_step = 2.0 * boundary / (grid_points - 1)

        initial_unbounded = float(initial_log_variance.detach().cpu())
        current_f = min(
            max(initial_unbounded, minimum_log_variance),
            maximum_log_variance,
        )
        initial_hit = bool(
            initial_unbounded < minimum_log_variance
            or initial_unbounded > maximum_log_variance
        )

        path: list[tuple[float, ...]] = []
        total_loglikelihood = 0.0
        likelihood_bound_hits = int(initial_hit)
        terminal_next_hit = False

        for time_index in range(int(returns_cpu.numel())):
            return_value = float(returns_cpu[time_index])
            z_value = return_value * math.exp(-0.5 * current_f)
            raw_x = raw_m + raw_a * z_value
            raw_position = (raw_x + boundary) / grid_step
            clipped_position = min(max(raw_position, 0.0), grid_points - 1.0)
            lower_index = int(math.floor(clipped_position))
            upper_index = min(lower_index + 1, grid_points - 1)
            weight = clipped_position - lower_index

            if raw_x < -boundary:
                regime = -1
                lower_index = 0
                upper_index = 0
                weight = 0.0
                raw_score = float(score_cpu[0])
                raw_logpdf = float(logpdf_cpu[0]) - raw_score * (
                    raw_x + boundary
                )
                raw_score_slope = 0.0
                raw_logpdf_slope = -raw_score
            elif raw_x > boundary:
                regime = 1
                lower_index = grid_points - 1
                upper_index = lower_index
                weight = 0.0
                raw_score = float(score_cpu[-1])
                raw_logpdf = float(logpdf_cpu[-1]) - raw_score * (
                    raw_x - boundary
                )
                raw_score_slope = 0.0
                raw_logpdf_slope = -raw_score
            else:
                regime = 0
                lower_score = float(score_cpu[lower_index])
                upper_score = float(score_cpu[upper_index])
                lower_logpdf = float(logpdf_cpu[lower_index])
                upper_logpdf = float(logpdf_cpu[upper_index])
                raw_score = (
                    lower_score * (1.0 - weight) + upper_score * weight
                )
                raw_logpdf = (
                    lower_logpdf * (1.0 - weight) + upper_logpdf * weight
                )
                raw_score_slope = (
                    (upper_score - lower_score) / grid_step
                    if upper_index != lower_index
                    else 0.0
                )
                raw_logpdf_slope = (
                    (upper_logpdf - lower_logpdf) / grid_step
                    if upper_index != lower_index
                    else 0.0
                )

            gas_score = 0.5 * (z_value * raw_a * raw_score - 1.0)
            loglikelihood = math.log(raw_a) + raw_logpdf - 0.5 * current_f
            total_loglikelihood += loglikelihood

            ds_df = -0.25 * raw_a * z_value * (
                raw_score + raw_a * z_value * raw_score_slope
            )
            ds_dm = 0.5 * z_value * raw_a * raw_score_slope
            ds_da = 0.5 * z_value * (
                raw_score + raw_a * z_value * raw_score_slope
            )
            dll_df = -0.5 * raw_a * z_value * raw_logpdf_slope - 0.5
            dll_dm = raw_logpdf_slope
            dll_da = 1.0 / raw_a + raw_logpdf_slope * z_value

            has_transition = time_index + 1 < int(returns_cpu.numel())
            transition_active = False
            if has_transition:
                unbounded_next = (
                    omega_value
                    + alpha_value * gas_score
                    + beta_value * current_f
                )
                terminal_next_hit = bool(
                    unbounded_next < minimum_log_variance
                    or unbounded_next > maximum_log_variance
                )
                transition_active = not terminal_next_hit
                current_next = min(
                    max(unbounded_next, minimum_log_variance),
                    maximum_log_variance,
                )
            else:
                # Calculate the continuation state for chronological validation.
                unbounded_next = (
                    omega_value
                    + alpha_value * gas_score
                    + beta_value * current_f
                )
                terminal_next_hit = bool(
                    unbounded_next < minimum_log_variance
                    or unbounded_next > maximum_log_variance
                )
                current_next = min(
                    max(unbounded_next, minimum_log_variance),
                    maximum_log_variance,
                )

            path.append(
                (
                    current_f,
                    z_value,
                    raw_x,
                    raw_score,
                    raw_score_slope,
                    raw_logpdf_slope,
                    gas_score,
                    ds_df,
                    ds_dm,
                    ds_da,
                    dll_df,
                    dll_dm,
                    dll_da,
                    float(lower_index),
                    float(upper_index),
                    weight,
                    float(regime),
                    float(transition_active),
                )
            )
            if has_transition:
                likelihood_bound_hits += int(terminal_next_hit)
            current_f = current_next

        ctx.path = path
        ctx.raw_a = raw_a
        ctx.alpha_value = alpha_value
        ctx.beta_value = beta_value
        ctx.boundary = boundary
        ctx.grid_points = grid_points
        ctx.input_metadata = (
            raw_score_grid.device,
            raw_score_grid.dtype,
            raw_logpdf_grid.device,
            raw_logpdf_grid.dtype,
            raw_mean.device,
            raw_mean.dtype,
            raw_standard_deviation.device,
            raw_standard_deviation.dtype,
            omega.device,
            omega.dtype,
            alpha.device,
            alpha.dtype,
            beta.device,
            beta.dtype,
        )
        ctx.likelihood_bound_hits = likelihood_bound_hits
        ctx.terminal_next_log_variance = current_f
        ctx.terminal_next_hit = terminal_next_hit
        return returns.new_tensor(total_loglikelihood)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Any, ...]:
        path = ctx.path
        grid_points = ctx.grid_points
        raw_a = ctx.raw_a
        alpha_value = ctx.alpha_value
        boundary = ctx.boundary
        (
            score_device,
            score_dtype,
            logpdf_device,
            logpdf_dtype,
            mean_device,
            mean_dtype,
            scale_device,
            scale_dtype,
            omega_device,
            omega_dtype,
            alpha_device,
            alpha_dtype,
            beta_device,
            beta_dtype,
        ) = ctx.input_metadata

        score_gradient = torch.zeros(grid_points, dtype=torch.float64)
        logpdf_gradient = torch.zeros(grid_points, dtype=torch.float64)
        mean_gradient = 0.0
        scale_gradient = 0.0
        omega_gradient = 0.0
        alpha_gradient = 0.0
        beta_gradient = 0.0
        next_state_adjoint = 0.0

        for values in reversed(path):
            (
                current_f,
                z_value,
                raw_x,
                raw_score,
                raw_score_slope,
                raw_logpdf_slope,
                gas_score,
                ds_df,
                ds_dm,
                ds_da,
                dll_df,
                dll_dm,
                dll_da,
                lower_index_float,
                upper_index_float,
                weight,
                regime_float,
                transition_active_float,
            ) = values
            lower_index = int(lower_index_float)
            upper_index = int(upper_index_float)
            regime = int(regime_float)
            transition_active = bool(transition_active_float)
            transition_adjoint = (
                next_state_adjoint if transition_active else 0.0
            )

            mean_gradient += dll_dm + transition_adjoint * alpha_value * ds_dm
            scale_gradient += dll_da + transition_adjoint * alpha_value * ds_da
            omega_gradient += transition_adjoint
            alpha_gradient += transition_adjoint * gas_score
            beta_gradient += transition_adjoint * current_f

            score_transition_coefficient = (
                transition_adjoint
                * alpha_value
                * 0.5
                * z_value
                * raw_a
            )
            if regime == 0:
                score_gradient[lower_index] += (
                    score_transition_coefficient * (1.0 - weight)
                )
                score_gradient[upper_index] += score_transition_coefficient * weight
                logpdf_gradient[lower_index] += 1.0 - weight
                logpdf_gradient[upper_index] += weight
            elif regime < 0:
                score_gradient[0] += (
                    score_transition_coefficient - (raw_x + boundary)
                )
                logpdf_gradient[0] += 1.0
            else:
                score_gradient[-1] += (
                    score_transition_coefficient - (raw_x - boundary)
                )
                logpdf_gradient[-1] += 1.0

            next_state_adjoint = dll_df + transition_adjoint * (
                alpha_value * ds_df + ctx.beta_value
            )

        scale = float(grad_output.detach().cpu())
        score_gradient_tensor = (score_gradient * scale).to(
            device=score_device, dtype=score_dtype
        )
        logpdf_gradient_tensor = (logpdf_gradient * scale).to(
            device=logpdf_device, dtype=logpdf_dtype
        )
        mean_gradient_tensor = torch.as_tensor(
            mean_gradient * scale, device=mean_device, dtype=mean_dtype
        )
        scale_gradient_tensor = torch.as_tensor(
            scale_gradient * scale, device=scale_device, dtype=scale_dtype
        )
        omega_gradient_tensor = torch.as_tensor(
            omega_gradient * scale, device=omega_device, dtype=omega_dtype
        )
        alpha_gradient_tensor = torch.as_tensor(
            alpha_gradient * scale, device=alpha_device, dtype=alpha_dtype
        )
        beta_gradient_tensor = torch.as_tensor(
            beta_gradient * scale, device=beta_device, dtype=beta_dtype
        )
        return (
            None,
            None,
            score_gradient_tensor,
            logpdf_gradient_tensor,
            mean_gradient_tensor,
            scale_gradient_tensor,
            omega_gradient_tensor,
            alpha_gradient_tensor,
            beta_gradient_tensor,
            None,
            None,
            None,
        )


@torch.jit.script
def _filter_identified_density_grid(
    returns: Tensor,
    initial_log_variance: Tensor,
    raw_score_grid: Tensor,
    raw_logpdf_grid: Tensor,
    raw_mean: Tensor,
    raw_standard_deviation: Tensor,
    omega: Tensor,
    alpha: Tensor,
    beta: Tensor,
    boundary: float,
    minimum_log_variance: float,
    maximum_log_variance: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Filter one path using differentiable uniform-grid interpolation.

    The grid score is linearly interpolated inside ``[-B, B]`` and held
    constant in the analytical tails.  The log density is linearly
    extrapolated in those tails, exactly matching a constant negative density
    score.  Grid selection is discrete, while interpolation weights and all
    selected grid values retain their autograd paths.
    """

    number_of_grid_points = raw_score_grid.numel()
    grid_step = (2.0 * boundary) / float(number_of_grid_points - 1)
    left_score = raw_score_grid[0]
    right_score = raw_score_grid[number_of_grid_points - 1]
    left_logpdf = raw_logpdf_grid[0]
    right_logpdf = raw_logpdf_grid[number_of_grid_points - 1]

    log_variance_values = torch.jit.annotate(list[Tensor], [])
    conditional_variance_values = torch.jit.annotate(list[Tensor], [])
    residual_values = torch.jit.annotate(list[Tensor], [])
    score_values = torch.jit.annotate(list[Tensor], [])
    loglikelihood_values = torch.jit.annotate(list[Tensor], [])
    bound_hit_values = torch.jit.annotate(list[Tensor], [])

    current_log_variance = torch.clamp(
        initial_log_variance,
        minimum_log_variance,
        maximum_log_variance,
    )
    initial_bound_hit = torch.logical_or(
        initial_log_variance < minimum_log_variance,
        initial_log_variance > maximum_log_variance,
    )

    for time_index in range(returns.numel()):
        conditional_variance = torch.exp(current_log_variance)
        z_value = returns[time_index] * torch.exp(-0.5 * current_log_variance)
        raw_x = raw_mean + raw_standard_deviation * z_value

        raw_position = (raw_x + boundary) / grid_step
        clipped_position = torch.clamp(
            raw_position,
            0.0,
            float(number_of_grid_points - 1),
        )
        lower_index = torch.floor(clipped_position).to(torch.long)
        upper_index = torch.clamp(lower_index + 1, max=number_of_grid_points - 1)
        interpolation_weight = clipped_position - lower_index.to(
            dtype=clipped_position.dtype
        )

        raw_score = (
            raw_score_grid[lower_index] * (1.0 - interpolation_weight)
            + raw_score_grid[upper_index] * interpolation_weight
        )
        interpolated_raw_logpdf = (
            raw_logpdf_grid[lower_index] * (1.0 - interpolation_weight)
            + raw_logpdf_grid[upper_index] * interpolation_weight
        )
        raw_logpdf = torch.where(
            raw_x < -boundary,
            left_logpdf - left_score * (raw_x + boundary),
            torch.where(
                raw_x > boundary,
                right_logpdf - right_score * (raw_x - boundary),
                interpolated_raw_logpdf,
            ),
        )

        identified_score = raw_standard_deviation * raw_score
        identified_logpdf = torch.log(raw_standard_deviation) + raw_logpdf
        gas_score = 0.5 * (z_value * identified_score - 1.0)
        loglikelihood = identified_logpdf - 0.5 * current_log_variance

        log_variance_values.append(current_log_variance)
        conditional_variance_values.append(conditional_variance)
        residual_values.append(z_value)
        score_values.append(gas_score)
        loglikelihood_values.append(loglikelihood)
        if time_index == 0:
            bound_hit_values.append(initial_bound_hit)
        else:
            bound_hit_values.append(torch.zeros_like(initial_bound_hit))

        if time_index + 1 < returns.numel():
            unbounded_next = (
                omega + alpha * gas_score + beta * current_log_variance
            )
            transition_bound_hit = torch.logical_or(
                unbounded_next < minimum_log_variance,
                unbounded_next > maximum_log_variance,
            )
            current_log_variance = torch.clamp(
                unbounded_next,
                minimum_log_variance,
                maximum_log_variance,
            )
            # Replace the placeholder for the likelihood-bearing next state.
            bound_hit_values.append(transition_bound_hit)

    # The loop appends transition hits one step early.  Initial plus the first
    # T-1 transition hits are the T likelihood-bearing state diagnostics.
    all_bound_hits = torch.stack(bound_hit_values)
    state_bound_hits = torch.cat(
        (all_bound_hits[0:1], all_bound_hits[1::2])
    )
    return (
        torch.stack(log_variance_values),
        torch.stack(conditional_variance_values),
        torch.stack(residual_values),
        torch.stack(score_values),
        torch.stack(loglikelihood_values),
        state_bound_hits,
    )


class JointGasNN(nn.Module):
    """Joint neural innovation density and log-variance GAS model."""

    def __init__(
        self,
        score_model: NegativeLogDensityDerivativeNN,
        *,
        initial_gas_parameters: Mapping[str, float],
        config: JointGasNNConfig | None = None,
    ) -> None:
        super().__init__()
        self.score_model = score_model
        self.config = config or JointGasNNConfig()

        omega = float(initial_gas_parameters["omega"])
        alpha = float(initial_gas_parameters["alpha"])
        beta = float(initial_gas_parameters["beta"])
        if not math.isfinite(omega):
            raise ValueError("initial omega must be finite")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("initial alpha must be positive and finite")
        if not math.isfinite(beta) or not 0 < beta < 0.999:
            raise ValueError("initial beta must be between zero and 0.999")

        reference = next(score_model.parameters())
        self.raw_omega = nn.Parameter(
            torch.as_tensor(omega, dtype=reference.dtype, device=reference.device)
        )
        self.raw_alpha = nn.Parameter(
            torch.as_tensor(
                _inverse_softplus(alpha),
                dtype=reference.dtype,
                device=reference.device,
            )
        )
        self.raw_beta = nn.Parameter(
            torch.as_tensor(
                _logit(beta / 0.999),
                dtype=reference.dtype,
                device=reference.device,
            )
        )

    @property
    def gas_raw_parameters(self) -> tuple[nn.Parameter, nn.Parameter, nn.Parameter]:
        return self.raw_omega, self.raw_alpha, self.raw_beta

    def transformed_parameters(self) -> tuple[Tensor, Tensor, Tensor]:
        """Apply the canonical GasModel parameter transforms."""

        omega = self.raw_omega
        alpha = F.softplus(self.raw_alpha)
        beta = 0.999 * torch.sigmoid(self.raw_beta)
        return omega, alpha, beta

    def reconstruct_density(self) -> DifferentiableDensity:
        """Reconstruct and identify the neural density using torch operations."""

        reference = next(self.score_model.parameters())
        config = self.config
        grid = torch.linspace(
            -config.boundary,
            config.boundary,
            config.integration_points,
            dtype=reference.dtype,
            device=reference.device,
        )
        raw_score = self.score_model(grid)
        grid_step = 2.0 * config.boundary / (config.integration_points - 1)
        trapezoid_increments = 0.5 * (
            raw_score[:-1] + raw_score[1:]
        ) * grid_step
        antiderivative = torch.cat(
            (torch.zeros(1, dtype=reference.dtype, device=reference.device),
             torch.cumsum(trapezoid_increments, dim=0))
        )
        antiderivative = antiderivative - antiderivative[
            config.integration_points // 2
        ]
        raw_log_kernel = -antiderivative

        log_kernel_shift = torch.max(raw_log_kernel)
        shifted_kernel = torch.exp(raw_log_kernel - log_kernel_shift)
        psi_left = raw_score[0]
        psi_right = raw_score[-1]
        unclamped_left_rate = -psi_left
        unclamped_right_rate = psi_right
        left_rate = torch.clamp(
            unclamped_left_rate,
            min=config.tail_rate_floor,
        )
        right_rate = torch.clamp(
            unclamped_right_rate,
            min=config.tail_rate_floor,
        )
        tail_safeguard_hits = (
            (unclamped_left_rate < config.tail_rate_floor).to(torch.int64)
            + (unclamped_right_rate < config.tail_rate_floor).to(torch.int64)
        )

        interior_mass = grid_step * (
            shifted_kernel.sum()
            - 0.5 * shifted_kernel[0]
            - 0.5 * shifted_kernel[-1]
        )
        left_tail_mass = shifted_kernel[0] / left_rate
        right_tail_mass = shifted_kernel[-1] / right_rate
        total_shifted_mass = interior_mass + left_tail_mass + right_tail_mass
        raw_log_C = torch.log(total_shifted_mass) + log_kernel_shift
        raw_C = torch.exp(raw_log_C)
        raw_logpdf_grid = raw_log_kernel - raw_log_C

        left_boundary = grid[0]
        right_boundary = grid[-1]
        interior_first_moment = grid_step * (
            (grid * shifted_kernel).sum()
            - 0.5 * grid[0] * shifted_kernel[0]
            - 0.5 * grid[-1] * shifted_kernel[-1]
        )
        raw_first_moment = (
            interior_first_moment
            + shifted_kernel[0]
            * (left_boundary / left_rate - 1.0 / left_rate.square())
            + shifted_kernel[-1]
            * (right_boundary / right_rate + 1.0 / right_rate.square())
        ) / total_shifted_mass

        centered_grid = grid - raw_first_moment
        centered_integrand = centered_grid.square() * shifted_kernel
        interior_variance_numerator = grid_step * (
            centered_integrand.sum()
            - 0.5 * centered_integrand[0]
            - 0.5 * centered_integrand[-1]
        )
        left_center = left_boundary - raw_first_moment
        right_center = right_boundary - raw_first_moment
        raw_variance_unclamped = (
            interior_variance_numerator
            + shifted_kernel[0]
            * (
                left_center.square() / left_rate
                - 2.0 * left_center / left_rate.square()
                + 2.0 / left_rate.pow(3)
            )
            + shifted_kernel[-1]
            * (
                right_center.square() / right_rate
                + 2.0 * right_center / right_rate.square()
                + 2.0 / right_rate.pow(3)
            )
        ) / total_shifted_mass
        raw_variance_safeguard_hits = (
            raw_variance_unclamped < config.raw_variance_floor
        ).to(torch.int64)
        raw_variance = torch.clamp(
            raw_variance_unclamped,
            min=config.raw_variance_floor,
        )
        raw_standard_deviation = torch.sqrt(raw_variance)

        penalty_left = torch.relu(config.boundary_threshold + psi_left).square()
        penalty_right = torch.relu(config.boundary_threshold - psi_right).square()
        return DifferentiableDensity(
            grid=grid,
            raw_score_grid=raw_score,
            raw_logpdf_grid=raw_logpdf_grid,
            raw_C=raw_C,
            raw_log_C=raw_log_C,
            raw_mean=raw_first_moment,
            raw_variance=raw_variance,
            raw_standard_deviation=raw_standard_deviation,
            psi_left=psi_left,
            psi_right=psi_right,
            penalty_left=penalty_left,
            penalty_right=penalty_right,
            tail_safeguard_hit_count=tail_safeguard_hits,
            raw_variance_safeguard_hit_count=raw_variance_safeguard_hits,
        )

    def evaluate(
        self,
        returns: Tensor,
        *,
        initial_variance: Tensor | float | None = None,
    ) -> JointGasEvaluation:
        """Reconstruct the density and filter a demeaned percentage-return path."""

        if returns.ndim != 1 or returns.numel() < 2:
            raise ValueError("returns must be a one-dimensional tensor of length >= 2")
        if not torch.is_floating_point(returns):
            raise TypeError("returns must be floating point")
        reference = next(self.score_model.parameters())
        clean_returns = returns.to(dtype=reference.dtype, device=reference.device)
        if initial_variance is None:
            initial_variance_tensor = clean_returns.square().mean()
        else:
            initial_variance_tensor = torch.as_tensor(
                initial_variance,
                dtype=reference.dtype,
                device=reference.device,
            )
        if initial_variance_tensor.ndim != 0:
            raise ValueError("initial_variance must be scalar")

        density = self.reconstruct_density()
        omega, alpha, beta = self.transformed_parameters()
        arrays = _filter_identified_density_grid(
            clean_returns,
            torch.log(initial_variance_tensor),
            density.raw_score_grid,
            density.raw_logpdf_grid,
            density.raw_mean,
            density.raw_standard_deviation,
            omega,
            alpha,
            beta,
            self.config.boundary,
            math.log(self.config.variance_floor),
            math.log(self.config.variance_ceiling),
        )
        return JointGasEvaluation(
            density=density,
            omega=omega,
            alpha=alpha,
            beta=beta,
            log_variance=arrays[0],
            conditional_variance=arrays[1],
            standardized_residuals=arrays[2],
            scores=arrays[3],
            loglikelihood_contributions=arrays[4],
            variance_bound_hits=arrays[5],
        )

    def likelihood_totals(
        self,
        returns: Tensor,
        *,
        initial_variance: Tensor | float | None = None,
        initial_log_variance: Tensor | None = None,
    ) -> JointLikelihoodTotals:
        """Evaluate totals without materializing the complete autograd path.

        Exactly one of ``initial_variance`` and ``initial_log_variance`` may be
        supplied.  The latter supports chronological validation continuation
        from the terminal training update without reinitializing the filter.
        """

        if returns.ndim != 1 or returns.numel() < 1:
            raise ValueError("returns must be a nonempty one-dimensional tensor")
        if not torch.is_floating_point(returns):
            raise TypeError("returns must be floating point")
        if initial_variance is not None and initial_log_variance is not None:
            raise ValueError(
                "supply at most one of initial_variance and initial_log_variance"
            )
        reference = next(self.score_model.parameters())
        clean_returns = returns.to(dtype=reference.dtype, device=reference.device)
        if initial_log_variance is not None:
            initial_log_variance_tensor = initial_log_variance.to(
                dtype=reference.dtype,
                device=reference.device,
            )
        else:
            if initial_variance is None:
                initial_variance_tensor = clean_returns.square().mean()
            else:
                initial_variance_tensor = torch.as_tensor(
                    initial_variance,
                    dtype=reference.dtype,
                    device=reference.device,
                )
            initial_log_variance_tensor = torch.log(initial_variance_tensor)
        if initial_log_variance_tensor.ndim != 0:
            raise ValueError("initial state must be scalar")

        density = self.reconstruct_density()
        omega, alpha, beta = self.transformed_parameters()
        total_loglikelihood = _AdjointGasLikelihood.apply(
            clean_returns,
            initial_log_variance_tensor,
            density.raw_score_grid,
            density.raw_logpdf_grid,
            density.raw_mean,
            density.raw_standard_deviation,
            omega,
            alpha,
            beta,
            self.config.boundary,
            math.log(self.config.variance_floor),
            math.log(self.config.variance_ceiling),
        )
        unavailable_terminal = torch.full_like(total_loglikelihood, torch.nan)
        return JointLikelihoodTotals(
            density=density,
            omega=omega,
            alpha=alpha,
            beta=beta,
            total_loglikelihood=total_loglikelihood,
            observation_count=int(clean_returns.numel()),
            terminal_next_log_variance=unavailable_terminal,
            terminal_next_variance_bound_hit=torch.zeros(
                (), dtype=torch.bool, device=clean_returns.device
            ),
            variance_bound_hit_count=torch.full(
                (), -1, dtype=torch.int64, device=clean_returns.device
            ),
        )

    def optimization_objective(
        self,
        evaluation: JointGasEvaluation,
        *,
        likelihood_slice: slice | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return objective, data mean NLL, and weighted boundary penalty."""

        contributions = evaluation.loglikelihood_contributions
        if likelihood_slice is not None:
            contributions = contributions[likelihood_slice]
        data_mean_nll = -contributions.mean()
        weighted_penalty = (
            self.config.boundary_penalty_weight
            * evaluation.density.boundary_penalty
        )
        return data_mean_nll + weighted_penalty, data_mean_nll, weighted_penalty

    def constrained_parameters_as_floats(self) -> dict[str, float]:
        """Detach current canonical GAS parameters for reporting or GasModel."""

        omega, alpha, beta = self.transformed_parameters()
        return {
            "omega": float(omega.detach().cpu()),
            "alpha": float(alpha.detach().cpu()),
            "beta": float(beta.detach().cpu()),
        }


def density_diagnostics_as_floats(
    density: DifferentiableDensity,
    *,
    boundary_threshold: float,
    boundary_penalty_weight: float,
) -> dict[str, float | int | bool]:
    """Detach a differentiable reconstruction without changing its definitions."""

    values: dict[str, float | int | bool] = {
        "raw_C": float(density.raw_C.detach().cpu()),
        "raw_log_C": float(density.raw_log_C.detach().cpu()),
        "raw_mean_m": float(density.raw_mean.detach().cpu()),
        "raw_variance_a2": float(density.raw_variance.detach().cpu()),
        "raw_std_a": float(density.raw_standard_deviation.detach().cpu()),
        "psi_left": float(density.psi_left.detach().cpu()),
        "psi_right": float(density.psi_right.detach().cpu()),
        "penalty_left": float(density.penalty_left.detach().cpu()),
        "penalty_right": float(density.penalty_right.detach().cpu()),
        "tail_safeguard_hit_count": int(
            density.tail_safeguard_hit_count.detach().cpu()
        ),
        "raw_variance_safeguard_hit_count": int(
            density.raw_variance_safeguard_hit_count.detach().cpu()
        ),
    }
    values["unweighted_boundary_penalty"] = float(
        values["penalty_left"] + values["penalty_right"]
    )
    values["weighted_boundary_penalty"] = float(
        boundary_penalty_weight * values["unweighted_boundary_penalty"]
    )
    values["left_boundary_valid"] = bool(
        values["psi_left"] <= -boundary_threshold
    )
    values["right_boundary_valid"] = bool(
        values["psi_right"] >= boundary_threshold
    )
    values["boundary_valid"] = bool(
        values["left_boundary_valid"] and values["right_boundary_valid"]
    )
    return values


def save_joint_gas_nn(
    model: JointGasNN,
    path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Save the jointly estimated NN, GAS raw parameters, and audit metadata."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": 1,
        "score_model_config": asdict(model.score_model.config),
        "score_model_state_dict": model.score_model.state_dict(),
        "joint_config": asdict(model.config),
        "gas_raw_parameters": {
            "raw_omega": model.raw_omega.detach().cpu(),
            "raw_alpha": model.raw_alpha.detach().cpu(),
            "raw_beta": model.raw_beta.detach().cpu(),
        },
        "gas_parameters": model.constrained_parameters_as_floats(),
        "metadata": dict(metadata or {}),
    }
    torch.save(checkpoint, output_path)


def load_joint_gas_nn(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> tuple[JointGasNN, dict[str, Any]]:
    """Load a checkpoint produced by :func:`save_joint_gas_nn`."""

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    if checkpoint.get("format_version") != 1:
        raise ValueError("unsupported joint GAS-NN checkpoint format")

    score_model = NegativeLogDensityDerivativeNN(
        ScoreNetworkConfig(**checkpoint["score_model_config"])
    ).to(device=device, dtype=dtype)
    score_model.load_state_dict(checkpoint["score_model_state_dict"])
    model = JointGasNN(
        score_model,
        initial_gas_parameters=checkpoint["gas_parameters"],
        config=JointGasNNConfig(**checkpoint["joint_config"]),
    ).to(device=device, dtype=dtype)
    raw_parameters = checkpoint["gas_raw_parameters"]
    with torch.no_grad():
        model.raw_omega.copy_(raw_parameters["raw_omega"].to(device, dtype))
        model.raw_alpha.copy_(raw_parameters["raw_alpha"].to(device, dtype))
        model.raw_beta.copy_(raw_parameters["raw_beta"].to(device, dtype))
    return model, dict(checkpoint.get("metadata", {}))


def _inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError("softplus inverse requires a positive value")
    if value > 30:
        return value
    return math.log(math.expm1(value))


def _logit(probability: float) -> float:
    if not 0 < probability < 1:
        raise ValueError("logit input must be strictly between zero and one")
    return math.log(probability / (1.0 - probability))


__all__ = [
    "DifferentiableDensity",
    "JointGasEvaluation",
    "JointGasNN",
    "JointGasNNConfig",
    "JointLikelihoodTotals",
    "density_diagnostics_as_floats",
    "load_joint_gas_nn",
    "save_joint_gas_nn",
]
