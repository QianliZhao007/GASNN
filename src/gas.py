"""Generalized Autoregressive Score (GAS) volatility models.

The three supported innovation specifications share the same log-variance
recursion

    log(h[t + 1]) = omega + alpha * score[t] + beta * log(h[t]),

where ``score[t]`` is the (unscaled) density score with respect to log
variance.  For an innovation density with
``psi(z) = -d log p(z) / dz`` this score is

    score[t] = 0.5 * (z[t] * psi(z[t]) - 1).

Using one recursion and one scaling convention is important when the fitted
``omega``, ``alpha``, and ``beta`` values are compared across Gaussian,
Student-t, and neural innovation densities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import lgamma, log, pi
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.optimize import OptimizeResult, minimize


FloatArray = NDArray[np.float64]
PARAMETER_NAMES = ("omega", "alpha", "beta")


def _as_returns(values: ArrayLike) -> FloatArray:
    returns = np.asarray(values, dtype=np.float64)
    if returns.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    if returns.size < 2:
        raise ValueError("at least two return observations are required")
    if not np.all(np.isfinite(returns)):
        raise ValueError("returns must contain only finite values")
    if np.var(returns) <= 0:
        raise ValueError("returns must have positive variance")
    return returns


def _as_forecast_returns(values: ArrayLike) -> FloatArray:
    """Validate an observed out-of-sample path without using its moments.

    Unlike the estimation-sample validator, a forecast evaluation may contain
    one observation and need not have positive sample variance.  In
    particular, this validation must not use an out-of-sample moment to
    initialize the GAS state.
    """

    returns = np.asarray(values, dtype=np.float64)
    if returns.ndim != 1:
        raise ValueError("forecast returns must be one-dimensional")
    if returns.size < 1:
        raise ValueError("at least one forecast return observation is required")
    if not np.all(np.isfinite(returns)):
        raise ValueError("forecast returns must contain only finite values")
    return returns


def _sigmoid(value: float) -> float:
    if value >= 0:
        inverse = np.exp(-value)
        return float(1.0 / (1.0 + inverse))
    exponent = np.exp(value)
    return float(exponent / (1.0 + exponent))


def _softplus(value: float) -> float:
    return float(np.logaddexp(0.0, value))


def _inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError("softplus inverse requires a positive value")
    if value > 30:
        return float(value)
    return float(np.log(np.expm1(value)))


def _logit(probability: float) -> float:
    if not 0 < probability < 1:
        raise ValueError("logit input must be strictly between zero and one")
    return float(np.log(probability / (1.0 - probability)))


class NeuralInnovation:
    """Standardized density reconstructed from a neural negative density score.

    The score network is evaluated once on a dense grid.  Integrating
    ``NN(x)`` gives ``-log p_raw(x)`` up to a constant.  The reconstructed
    density includes analytic exponential tails implied by the boundary
    scores, and is then relocated and rescaled to mean zero and unit variance:

        z = (x - location) / scale
        p(z) = scale * p_raw(location + scale * z)
        psi(z) = scale * NN(location + scale * z)

    This is the innovation-density identification used by Blasques, Ji, and
    Lucas (2016).  By default, the transformed score and density are both used
    by the GAS likelihood and transition.  ``standardize=False`` retains the
    normalized raw density only as a before-identification comparison.  A
    lightweight NumPy copy of the MLP avoids repeated scalar PyTorch calls
    during SciPy optimization.
    """

    def __init__(
        self,
        score_model: object,
        *,
        integration_limit: float = 40.0,
        integration_points: int = 40_001,
        standardize: bool = True,
    ) -> None:
        if integration_limit <= 0:
            raise ValueError("integration_limit must be positive")
        if integration_points < 1_001 or integration_points % 2 == 0:
            raise ValueError("integration_points must be an odd integer >= 1001")

        self.integration_limit = float(integration_limit)
        self.integration_points = int(integration_points)
        self.standardize = bool(standardize)
        self.odd_symmetry = bool(
            getattr(getattr(score_model, "config", None), "odd_symmetry", False)
        )
        self._weights, self._biases = self._extract_mlp(score_model)

        self.raw_grid = np.linspace(
            -self.integration_limit,
            self.integration_limit,
            self.integration_points,
            dtype=np.float64,
        )
        raw_psi = self.unstandardized_score(self.raw_grid)
        self.raw_score_grid = np.asarray(raw_psi, dtype=np.float64)
        antiderivative = cumulative_trapezoid(
            raw_psi, self.raw_grid, initial=0.0
        )
        zero_index = self.integration_points // 2
        antiderivative -= antiderivative[zero_index]
        log_kernel = -antiderivative

        self._raw_left_score = float(raw_psi[0])
        self._raw_right_score = float(raw_psi[-1])
        if self._raw_left_score >= 0 or self._raw_right_score <= 0:
            raise ValueError(
                "the neural score must point into both tails at the integration bounds"
            )

        shift = float(np.max(log_kernel))
        shifted_kernel = np.exp(log_kernel - shift)
        left_rate = -self._raw_left_score
        right_rate = self._raw_right_score
        left_tail_mass = shifted_kernel[0] / left_rate
        right_tail_mass = shifted_kernel[-1] / right_rate
        interior_mass = trapezoid(shifted_kernel, self.raw_grid)
        total_mass = interior_mass + left_tail_mass + right_tail_mass
        if not np.isfinite(total_mass) or total_mass <= 0:
            raise ValueError("the neural score does not define a normalizable density")
        self.log_normalizer = float(log(total_mass) + shift)
        # This diagnostic conversion is guarded by the largest finite
        # float64 logarithm.  The density calculations themselves remain in
        # log space and do not depend on this reporting convenience.
        maximum_safe_log_normalizer = float(log(np.finfo(np.float64).max))
        self.normalizer = (
            float(np.exp(self.log_normalizer))
            if self.log_normalizer <= maximum_safe_log_normalizer
            else float("inf")
        )
        self.raw_logpdf_grid = log_kernel - self.log_normalizer

        left_boundary = float(self.raw_grid[0])
        right_boundary = float(self.raw_grid[-1])
        raw_first_moment = (
            trapezoid(self.raw_grid * shifted_kernel, self.raw_grid)
            + shifted_kernel[0]
            * (left_boundary / left_rate - 1.0 / left_rate**2)
            + shifted_kernel[-1]
            * (right_boundary / right_rate + 1.0 / right_rate**2)
        ) / total_mass
        if not np.isfinite(raw_first_moment):
            raise ValueError("the reconstructed neural density has no finite mean")

        left_center = left_boundary - raw_first_moment
        right_center = right_boundary - raw_first_moment
        raw_variance = (
            trapezoid(
                (self.raw_grid - raw_first_moment) ** 2 * shifted_kernel,
                self.raw_grid,
            )
            + shifted_kernel[0]
            * (
                left_center**2 / left_rate
                - 2.0 * left_center / left_rate**2
                + 2.0 / left_rate**3
            )
            + shifted_kernel[-1]
            * (
                right_center**2 / right_rate
                + 2.0 * right_center / right_rate**2
                + 2.0 / right_rate**3
            )
        ) / total_mass
        if not np.isfinite(raw_variance) or raw_variance <= 0:
            raise ValueError(
                "the reconstructed neural density has no positive finite variance"
            )

        self.location = float(raw_first_moment)
        self.scale = float(np.sqrt(raw_variance))
        self.raw_mean = self.location
        self.raw_variance = float(raw_variance)
        self.raw_standard_deviation = self.scale
        self.raw_second_moment = float(
            self.raw_variance + self.raw_mean**2
        )
        if self.standardize:
            self.grid = (self.raw_grid - self.location) / self.scale
            self._logpdf_grid = self.raw_logpdf_grid + log(self.scale)
            self._score_grid = self.scale * self.raw_score_grid
            self._left_score = self.scale * self._raw_left_score
            self._right_score = self.scale * self._raw_right_score
            self.mean = 0.0
            self.variance = 1.0
            self.second_moment = 1.0
        else:
            self.grid = self.raw_grid.copy()
            self._logpdf_grid = self.raw_logpdf_grid.copy()
            self._score_grid = self.raw_score_grid.copy()
            self._left_score = self._raw_left_score
            self._right_score = self._raw_right_score
            self.mean = self.raw_mean
            self.variance = self.raw_variance
            self.second_moment = self.raw_second_moment

    @staticmethod
    def _extract_mlp(score_model: object) -> tuple[list[FloatArray], list[FloatArray]]:
        network = getattr(score_model, "network", None)
        if network is None:
            raise TypeError("score_model must expose the trained MLP as .network")

        weights: list[FloatArray] = []
        biases: list[FloatArray] = []
        for module in network:
            weight = getattr(module, "weight", None)
            bias = getattr(module, "bias", None)
            if weight is None or bias is None:
                continue
            weights.append(
                np.asarray(
                    weight.detach().cpu().numpy(),
                    dtype=np.float64,
                ).copy()
            )
            biases.append(
                np.asarray(
                    bias.detach().cpu().numpy(),
                    dtype=np.float64,
                ).copy()
            )
        if not weights:
            raise TypeError("score_model.network does not contain linear layers")
        if weights[0].shape[1] != 1 or weights[-1].shape[0] != 1:
            raise ValueError("the neural score network must have one input and one output")
        return weights, biases

    def _raw_score(self, z: ArrayLike) -> FloatArray:
        values = np.asarray(z, dtype=np.float64)
        original_shape = values.shape
        activations = values.reshape(-1, 1)
        for index, (weight, bias) in enumerate(zip(self._weights, self._biases)):
            activations = activations @ weight.T + bias
            if index < len(self._weights) - 1:
                activations = np.tanh(activations)
        return activations.reshape(original_shape)

    def unstandardized_score(self, x: ArrayLike) -> FloatArray:
        """Return the network score before density relocation and rescaling."""

        values = np.asarray(x, dtype=np.float64)
        result = self._raw_score(values)
        if self.odd_symmetry:
            result = 0.5 * (result - self._raw_score(-values))
        return np.asarray(result, dtype=np.float64)

    def score(self, z: ArrayLike) -> FloatArray:
        """Return the selected raw or identified density score at ``z``.

        Outside the numerical integration grid, the boundary score is held
        constant.  This is the exact derivative of the linear log-density
        extrapolation used by :meth:`logpdf_scalar`, so likelihood and GAS
        updates use one coherent exponential-tail density.
        """

        values = np.asarray(z, dtype=np.float64)
        if not self.standardize:
            raw_values = np.clip(
                values,
                self.raw_grid[0],
                self.raw_grid[-1],
            )
            return self.unstandardized_score(raw_values)
        raw_values = self.location + self.scale * values
        raw_values = np.clip(
            raw_values,
            self.raw_grid[0],
            self.raw_grid[-1],
        )
        return self.scale * self.unstandardized_score(raw_values)

    def score_scalar(self, z: float) -> float:
        return float(self.score(np.asarray(z)))

    def _raw_score_and_derivative_scalar(self, x: float) -> tuple[float, float]:
        """Evaluate the stored MLP and its exact scalar input derivative."""

        def forward_and_derivative(value: float) -> tuple[float, float]:
            activation = np.asarray([value], dtype=np.float64)
            derivative = np.asarray([1.0], dtype=np.float64)
            for index, (weight, bias) in enumerate(
                zip(self._weights, self._biases)
            ):
                preactivation = weight @ activation + bias
                derivative = weight @ derivative
                if index < len(self._weights) - 1:
                    activation = np.tanh(preactivation)
                    derivative = (1.0 - activation * activation) * derivative
                else:
                    activation = preactivation
            return float(activation[0]), float(derivative[0])

        score, derivative = forward_and_derivative(float(x))
        if not self.odd_symmetry:
            return score, derivative
        negative_score, negative_derivative = forward_and_derivative(-float(x))
        return (
            0.5 * (score - negative_score),
            0.5 * (derivative + negative_derivative),
        )

    def score_logpdf_and_slopes_scalar(
        self,
        z: float,
    ) -> tuple[float, float, float, float]:
        """Evaluate score, log density, and their local slopes together.

        The score remains the exact stored MLP evaluation used by
        :meth:`score`; the log density remains the same piecewise-linear grid
        interpolation used by :meth:`logpdf_scalar`.  Their local slopes are
        exposed for the exact derivative of this implemented filter.  Outside
        the grid the method preserves the existing constant-score,
        exponential-tail construction.
        """

        value = float(z)
        grid = self.grid
        if value < grid[0]:
            score = float(self._left_score)
            logpdf = float(
                self._logpdf_grid[0] - score * (value - grid[0])
            )
            return score, logpdf, 0.0, -score
        if value > grid[-1]:
            score = float(self._right_score)
            logpdf = float(
                self._logpdf_grid[-1] - score * (value - grid[-1])
            )
            return score, logpdf, 0.0, -score

        raw_value = (
            self.location + self.scale * value
            if self.standardize
            else value
        )
        raw_score, raw_score_derivative = self._raw_score_and_derivative_scalar(
            raw_value
        )
        if self.standardize:
            score = self.scale * raw_score
            score_slope = self.scale * self.scale * raw_score_derivative
        else:
            score = raw_score
            score_slope = raw_score_derivative

        grid_step = float(grid[1] - grid[0])
        position = (value - float(grid[0])) / grid_step
        lower_index = min(
            max(int(np.floor(position)), 0),
            self.integration_points - 1,
        )
        upper_index = min(lower_index + 1, self.integration_points - 1)
        weight = position - lower_index
        if upper_index == lower_index:
            weight = 0.0
        lower_logpdf = float(self._logpdf_grid[lower_index])
        upper_logpdf = float(self._logpdf_grid[upper_index])
        logpdf = lower_logpdf * (1.0 - weight) + upper_logpdf * weight
        if upper_index == lower_index:
            return score, logpdf, score_slope, 0.0
        return (
            score,
            logpdf,
            score_slope,
            (upper_logpdf - lower_logpdf) / grid_step,
        )

    def raw_logpdf_scalar(self, x: float) -> float:
        """Evaluate the normalized pre-identification density in log space.

        The identified and raw diagnostics share the same reconstructed
        density object.  Exposing this scalar evaluator avoids rebuilding the
        40,001-point neural density merely to report raw-density validation
        NLL at a predictive-validation checkpoint.
        """

        value = float(x)
        if value < self.raw_grid[0]:
            return float(
                self.raw_logpdf_grid[0]
                - self._raw_left_score * (value - self.raw_grid[0])
            )
        if value > self.raw_grid[-1]:
            return float(
                self.raw_logpdf_grid[-1]
                - self._raw_right_score * (value - self.raw_grid[-1])
            )
        return float(np.interp(value, self.raw_grid, self.raw_logpdf_grid))

    def logpdf_scalar(self, z: float) -> float:
        """Evaluate the normalized log density, with linear tail extrapolation."""

        if not self.standardize:
            return self.raw_logpdf_scalar(z)
        if z < self.grid[0]:
            return float(
                self._logpdf_grid[0] - self._left_score * (z - self.grid[0])
            )
        if z > self.grid[-1]:
            return float(
                self._logpdf_grid[-1] - self._right_score * (z - self.grid[-1])
            )
        return float(np.interp(z, self.grid, self._logpdf_grid))

    def quantile(self, probabilities: ArrayLike) -> FloatArray:
        """Evaluate density quantiles, including the analytical tails."""

        values = np.asarray(probabilities, dtype=np.float64)
        if not np.all(np.isfinite(values)) or np.any(values <= 0) or np.any(
            values >= 1
        ):
            raise ValueError("probabilities must be finite and strictly between 0 and 1")

        density = np.exp(self._logpdf_grid)
        left_rate = -self._left_score
        right_rate = self._right_score
        left_tail_mass = density[0] / left_rate
        right_tail_mass = density[-1] / right_rate
        cdf_grid = left_tail_mass + cumulative_trapezoid(
            density,
            self.grid,
            initial=0.0,
        )

        quantiles = np.empty_like(values)
        left_mask = values < cdf_grid[0]
        right_mask = values > cdf_grid[-1]
        middle_mask = ~(left_mask | right_mask)
        quantiles[left_mask] = self.grid[0] + np.log(
            values[left_mask] / left_tail_mass
        ) / left_rate
        quantiles[middle_mask] = np.interp(
            values[middle_mask],
            cdf_grid,
            self.grid,
        )
        quantiles[right_mask] = self.grid[-1] - np.log(
            (1.0 - values[right_mask]) / right_tail_mass
        ) / right_rate
        return np.asarray(quantiles, dtype=np.float64)


@dataclass(frozen=True)
class GasFitResult:
    """Parameters, filtered state, likelihood, and optimizer diagnostics."""

    distribution: str
    parameters: dict[str, float]
    raw_parameters: FloatArray
    conditional_variance: FloatArray
    log_variance: FloatArray
    standardized_residuals: FloatArray
    scores: FloatArray
    loglikelihood_contributions: FloatArray
    variance_bound_hits: NDArray[np.bool_]
    success: bool
    message: str
    iterations: int
    function_evaluations: int
    gradient_evaluations: int
    optimizer_attempts: list[dict] = field(default_factory=list)
    optimizer_selection: dict = field(default_factory=dict)

    @property
    def loglikelihood(self) -> float:
        return float(np.sum(self.loglikelihood_contributions))

    @property
    def negative_loglikelihood(self) -> float:
        return -self.loglikelihood

    @property
    def parameter_count(self) -> int:
        return len(self.parameters)

    @property
    def aic(self) -> float:
        return float(2 * self.parameter_count - 2 * self.loglikelihood)

    @property
    def bic(self) -> float:
        sample_size = self.conditional_variance.size
        return float(log(sample_size) * self.parameter_count - 2 * self.loglikelihood)

    @property
    def variance_bound_hit_count(self) -> int:
        """Number of likelihood-bearing in-sample states clipped to a bound."""

        return int(np.count_nonzero(self.variance_bound_hits))


@dataclass(frozen=True)
class GasForecastResult:
    """Sequential one-step-ahead states and predictive log likelihoods.

    ``log_variance[t]`` is measurable before forecast return ``t`` is
    observed.  ``scores[t]`` is computed after observing that return and is
    used only to construct the next forecast state.  The model parameters are
    fixed at their estimation-sample values throughout the path.

    ``variance_bound_hits[t]`` records whether the transition into forecast
    state ``t`` was clipped to the configured numerical variance bounds.  The
    terminal fields describe the state immediately after the last observed
    forecast return, which permits an exact continuation of the path.
    """

    distribution: str
    parameters: dict[str, float]
    conditional_variance: FloatArray
    log_variance: FloatArray
    standardized_residuals: FloatArray
    scores: FloatArray
    loglikelihood_contributions: FloatArray
    variance_bound_hits: NDArray[np.bool_]
    terminal_next_log_variance: float
    terminal_next_variance_bound_hit: bool

    @property
    def loglikelihood(self) -> float:
        return float(np.sum(self.loglikelihood_contributions))

    @property
    def negative_loglikelihood(self) -> float:
        return -self.loglikelihood

    @property
    def mean_negative_loglikelihood(self) -> float:
        return float(self.negative_loglikelihood / self.log_variance.size)

    @property
    def variance_bound_hit_count(self) -> int:
        """Number of likelihood-bearing forecast states clipped to a bound."""

        return int(np.count_nonzero(self.variance_bound_hits))


class GasModel:
    """Univariate log-variance GAS model and predictive-density filter.

    Parameters
    ----------
    distribution:
        ``"normal"``, ``"student_t"``, or ``"neural"``.  Common aliases such
        as ``"t"`` and ``"nn"`` are accepted.
    score_model:
        A trained :class:`~src.score_nn.NegativeLogDensityDerivativeNN`,
        required only for the neural specification.
    neural_innovation:
        An already reconstructed :class:`NeuralInnovation`.  This is useful
        in rolling workflows that need to record density diagnostics before
        fitting GAS and must avoid reconstructing the same density twice.
    standardize_neural_density:
        Relocate and rescale the reconstructed neural density to mean zero and
        unit variance.  Leave enabled for the identified GAS model.  Disabling
        it is provided only for transparent comparison with the previous raw
        neural-density specification.
    """

    _ALIASES = {
        "normal": "normal",
        "gaussian": "normal",
        "student_t": "student_t",
        "student-t": "student_t",
        "student": "student_t",
        "t": "student_t",
        "neural": "neural",
        "nn": "neural",
        "nn(z)": "neural",
    }

    def __init__(
        self,
        distribution: str = "normal",
        *,
        score_model: object | None = None,
        neural_innovation: NeuralInnovation | None = None,
        variance_floor: float = 1e-8,
        variance_ceiling: float = 1e8,
        integration_limit: float = 40.0,
        integration_points: int = 40_001,
        standardize_neural_density: bool = True,
    ) -> None:
        try:
            self.distribution = self._ALIASES[distribution.lower()]
        except KeyError as error:
            raise ValueError(
                "distribution must be normal, student_t, or neural"
            ) from error
        if variance_floor <= 0 or variance_ceiling <= variance_floor:
            raise ValueError("variance bounds must satisfy 0 < floor < ceiling")

        self.variance_floor = float(variance_floor)
        self.variance_ceiling = float(variance_ceiling)
        self._minimum_log_variance = log(self.variance_floor)
        self._maximum_log_variance = log(self.variance_ceiling)
        self.neural_innovation: NeuralInnovation | None = None
        if self.distribution == "neural":
            if (score_model is None) == (neural_innovation is None):
                raise ValueError(
                    "supply exactly one of score_model or neural_innovation "
                    "for neural GAS"
                )
            if neural_innovation is not None:
                if neural_innovation.standardize != standardize_neural_density:
                    raise ValueError(
                        "neural_innovation standardization does not match "
                        "standardize_neural_density"
                    )
                self.neural_innovation = neural_innovation
            else:
                self.neural_innovation = NeuralInnovation(
                    score_model,
                    integration_limit=integration_limit,
                    integration_points=integration_points,
                    standardize=standardize_neural_density,
                )
        elif score_model is not None or neural_innovation is not None:
            raise ValueError(
                "score_model and neural_innovation are used only with "
                "distribution='neural'"
            )

        self.result_: GasFitResult | None = None

    @property
    def parameter_names(self) -> tuple[str, ...]:
        if self.distribution == "student_t":
            return (*PARAMETER_NAMES, "degrees_of_freedom")
        return PARAMETER_NAMES

    def transform_parameters(self, raw_parameters: ArrayLike) -> dict[str, float]:
        """Map unconstrained optimizer values to valid model parameters."""

        raw = np.asarray(raw_parameters, dtype=np.float64)
        expected = 4 if self.distribution == "student_t" else 3
        if raw.shape != (expected,):
            raise ValueError(f"expected {expected} raw parameters")
        parameters = {
            "omega": float(raw[0]),
            "alpha": _softplus(float(raw[1])),
            "beta": 0.999 * _sigmoid(float(raw[2])),
        }
        if self.distribution == "student_t":
            parameters["degrees_of_freedom"] = 2.05 + _softplus(float(raw[3]))
        return parameters

    def inverse_transform_parameters(
        self, parameters: Mapping[str, float]
    ) -> FloatArray:
        """Map valid model parameters to the optimizer parameterization."""

        omega = float(parameters["omega"])
        alpha = float(parameters["alpha"])
        beta = float(parameters["beta"])
        if not 0 < beta < 0.999:
            raise ValueError("beta must be between zero and 0.999")
        raw = [omega, _inverse_softplus(alpha), _logit(beta / 0.999)]
        if self.distribution == "student_t":
            degrees_of_freedom = float(parameters["degrees_of_freedom"])
            if degrees_of_freedom <= 2.05:
                raise ValueError("degrees_of_freedom must be greater than 2.05")
            raw.append(_inverse_softplus(degrees_of_freedom - 2.05))
        return np.asarray(raw, dtype=np.float64)

    def _score_and_logpdf(
        self, z: float, parameters: Mapping[str, float]
    ) -> tuple[float, float]:
        squared = z * z
        if self.distribution == "normal":
            score = 0.5 * (squared - 1.0)
            logpdf = -0.5 * (log(2.0 * pi) + squared)
            return score, logpdf

        if self.distribution == "student_t":
            degrees = parameters["degrees_of_freedom"]
            denominator = degrees - 2.0 + squared
            score = 0.5 * ((degrees + 1.0) * squared / denominator - 1.0)
            log_constant = (
                lgamma(0.5 * (degrees + 1.0))
                - lgamma(0.5 * degrees)
                - 0.5 * log(pi * (degrees - 2.0))
            )
            logpdf = log_constant - 0.5 * (degrees + 1.0) * np.log1p(
                squared / (degrees - 2.0)
            )
            return float(score), float(logpdf)

        assert self.neural_innovation is not None
        psi, logpdf, _, _ = (
            self.neural_innovation.score_logpdf_and_slopes_scalar(z)
        )
        score = 0.5 * (z * psi - 1.0)
        return score, logpdf

    def _transition_log_variance(
        self,
        log_variance: float,
        score: float,
        parameters: Mapping[str, float],
    ) -> tuple[float, bool]:
        """Apply one GAS transition and report numerical bound clipping."""

        unbounded_next_log_variance = (
            parameters["omega"]
            + parameters["alpha"] * score
            + parameters["beta"] * log_variance
        )
        bound_hit = bool(
            unbounded_next_log_variance < self._minimum_log_variance
            or unbounded_next_log_variance > self._maximum_log_variance
        )
        next_log_variance = np.clip(
            unbounded_next_log_variance,
            self._minimum_log_variance,
            self._maximum_log_variance,
        )
        return float(next_log_variance), bound_hit

    def _filter_raw(
        self, raw_parameters: ArrayLike, returns: FloatArray
    ) -> tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        NDArray[np.bool_],
    ]:
        parameters = self.transform_parameters(raw_parameters)
        sample_size = returns.size

        log_variance = np.empty(sample_size, dtype=np.float64)
        conditional_variance = np.empty(sample_size, dtype=np.float64)
        standardized_residuals = np.empty(sample_size, dtype=np.float64)
        scores = np.empty(sample_size, dtype=np.float64)
        loglikelihood = np.empty(sample_size, dtype=np.float64)
        variance_bound_hits = np.zeros(sample_size, dtype=np.bool_)
        # ``h`` is scale squared.  Dividing by the innovation second moment
        # makes the initial observation second moment match the return sample;
        # for every identified specification that second moment equals one.
        initial_variance = float(np.mean(np.square(returns)))
        if self.neural_innovation is not None:
            initial_variance /= self.neural_innovation.second_moment
        unbounded_initial_log_variance = log(initial_variance)
        variance_bound_hits[0] = bool(
            unbounded_initial_log_variance < self._minimum_log_variance
            or unbounded_initial_log_variance > self._maximum_log_variance
        )
        log_variance[0] = np.clip(
            unbounded_initial_log_variance,
            self._minimum_log_variance,
            self._maximum_log_variance,
        )

        for time_index in range(sample_size):
            conditional_variance[time_index] = np.exp(log_variance[time_index])
            standardized_residuals[time_index] = (
                returns[time_index] / np.sqrt(conditional_variance[time_index])
            )
            scores[time_index], innovation_logpdf = self._score_and_logpdf(
                float(standardized_residuals[time_index]), parameters
            )
            loglikelihood[time_index] = innovation_logpdf - 0.5 * log_variance[
                time_index
            ]
            if time_index + 1 < sample_size:
                next_log_variance, bound_hit = self._transition_log_variance(
                    float(log_variance[time_index]),
                    float(scores[time_index]),
                    parameters,
                )
                log_variance[time_index + 1] = next_log_variance
                variance_bound_hits[time_index + 1] = bound_hit

        return (
            conditional_variance,
            log_variance,
            standardized_residuals,
            scores,
            loglikelihood,
            variance_bound_hits,
        )

    def negative_loglikelihood(
        self, raw_parameters: ArrayLike, returns: ArrayLike
    ) -> float:
        """Return the native innovation negative log-likelihood."""

        clean_returns = _as_returns(returns)
        try:
            arrays = self._filter_raw(raw_parameters, clean_returns)
            value = -float(np.sum(arrays[4]))
        except (FloatingPointError, OverflowError, ValueError):
            return 1e100
        return value if np.isfinite(value) else 1e100

    def _neural_negative_loglikelihood_and_gradient(
        self,
        raw_parameters: ArrayLike,
        returns: ArrayLike,
    ) -> tuple[float, FloatArray]:
        """Return the neural NLL and its exact piecewise-smooth gradient.

        The innovation density is fixed in two-step GAS estimation.  Forward
        sensitivities through the scalar log-variance recursion therefore
        provide the same derivative that finite differences approximate, but
        with one filter pass rather than four.  If a numerical variance bound
        is active, the derivative through that clamp is zero, matching the
        implemented clipped transition.
        """

        if self.distribution != "neural" or self.neural_innovation is None:
            raise RuntimeError("the analytical gradient is specific to neural GAS")
        clean_returns = _as_returns(returns)
        raw = np.asarray(raw_parameters, dtype=np.float64)
        if raw.shape != (3,) or not np.all(np.isfinite(raw)):
            return 1e100, np.zeros(3, dtype=np.float64)
        try:
            parameters = self.transform_parameters(raw)
            omega = float(parameters["omega"])
            alpha = float(parameters["alpha"])
            beta = float(parameters["beta"])
            alpha_sigmoid = _sigmoid(float(raw[1]))
            beta_sigmoid = _sigmoid(float(raw[2]))
            beta_derivative = 0.999 * beta_sigmoid * (1.0 - beta_sigmoid)

            initial_variance = float(np.mean(np.square(clean_returns)))
            initial_variance /= self.neural_innovation.second_moment
            initial_log_variance = log(initial_variance)
            current_log_variance = float(
                np.clip(
                    initial_log_variance,
                    self._minimum_log_variance,
                    self._maximum_log_variance,
                )
            )
            state_gradient = np.zeros(3, dtype=np.float64)
            objective_gradient = np.zeros(3, dtype=np.float64)
            negative_loglikelihood = 0.0

            for time_index, return_value in enumerate(clean_returns):
                z_value = float(
                    return_value * np.exp(-0.5 * current_log_variance)
                )
                (
                    psi,
                    innovation_logpdf,
                    psi_slope,
                    logpdf_slope,
                ) = self.neural_innovation.score_logpdf_and_slopes_scalar(
                    z_value
                )
                gas_score = 0.5 * (z_value * psi - 1.0)
                loglikelihood = innovation_logpdf - 0.5 * current_log_variance
                negative_loglikelihood -= loglikelihood

                # Exact derivative of the implemented linearly interpolated
                # log density with respect to the current log variance.
                loglikelihood_state_derivative = (
                    -0.5 * z_value * logpdf_slope - 0.5
                )
                objective_gradient -= (
                    loglikelihood_state_derivative * state_gradient
                )

                if time_index + 1 >= clean_returns.size:
                    continue
                gas_score_state_derivative = -0.25 * z_value * (
                    psi + z_value * psi_slope
                )
                transition_state_derivative = (
                    alpha * gas_score_state_derivative + beta
                )
                next_state_gradient = np.asarray(
                    [
                        1.0,
                        alpha_sigmoid * gas_score,
                        beta_derivative * current_log_variance,
                    ],
                    dtype=np.float64,
                ) + transition_state_derivative * state_gradient
                unbounded_next = (
                    omega
                    + alpha * gas_score
                    + beta * current_log_variance
                )
                if (
                    unbounded_next < self._minimum_log_variance
                    or unbounded_next > self._maximum_log_variance
                ):
                    next_state_gradient.fill(0.0)
                current_log_variance = float(
                    np.clip(
                        unbounded_next,
                        self._minimum_log_variance,
                        self._maximum_log_variance,
                    )
                )
                state_gradient = next_state_gradient
        except (FloatingPointError, OverflowError, ValueError):
            return 1e100, np.zeros(3, dtype=np.float64)
        if not (
            np.isfinite(negative_loglikelihood)
            and np.all(np.isfinite(objective_gradient))
        ):
            return 1e100, np.zeros(3, dtype=np.float64)
        return float(negative_loglikelihood), objective_gradient

    def _default_initial_parameters(self, returns: FloatArray) -> dict[str, float]:
        beta = 0.97
        alpha = 0.10
        # Match the initial long-run scale to the same innovation-second-moment
        # convention used by the filter.
        initial_variance = float(np.mean(np.square(returns)))
        if self.neural_innovation is not None:
            initial_variance /= self.neural_innovation.second_moment
        omega = (1.0 - beta) * log(initial_variance)
        parameters: dict[str, float] = {
            "omega": omega,
            "alpha": alpha,
            "beta": beta,
        }
        if self.distribution == "student_t":
            parameters["degrees_of_freedom"] = 8.0
        return parameters

    def fit(
        self,
        returns: ArrayLike,
        *,
        initial_parameters: Mapping[str, float] | None = None,
        number_of_starts: int = 3,
        options: Mapping[str, int | float] | None = None,
    ) -> GasFitResult:
        """Estimate model parameters by maximum likelihood.

        Several deterministic starting values are tried by default. Select the
        lowest negative log-likelihood among converged, finite, unclipped fits.
        Preserve every attempt in the result diagnostics. If no attempt passes,
        raise rather than silently accept a failed optimizer or clipped path.
        """

        clean_returns = _as_returns(returns)
        if number_of_starts < 1:
            raise ValueError("number_of_starts must be positive")
        starting_parameters = dict(
            initial_parameters or self._default_initial_parameters(clean_returns)
        )
        initial_raw = self.inverse_transform_parameters(starting_parameters)
        starts = [initial_raw]
        perturbations = (
            np.asarray([0.02, -0.8, -0.8, -1.0]),
            np.asarray([-0.02, 0.7, 0.7, 1.0]),
            np.asarray([0.05, -1.2, 1.2, 0.0]),
        )
        for perturbation in perturbations[: max(0, number_of_starts - 1)]:
            starts.append(initial_raw + perturbation[: initial_raw.size])

        optimizer_options: dict[str, int | float] = {
            "maxiter": 1_000,
            "ftol": 1e-10,
            "gtol": 1e-6,
            "maxls": 40,
        }
        optimizer_options.update(options or {})
        bounds = [(-5.0, 5.0), (-12.0, 5.0), (-10.0, 12.0)]
        if self.distribution == "student_t":
            bounds.append((-5.0, 100.0))

        optimizer_results: list[OptimizeResult] = []
        for start in starts:
            objective = (
                self._neural_negative_loglikelihood_and_gradient
                if self.distribution == "neural"
                else self.negative_loglikelihood
            )
            optimizer_results.append(
                minimize(
                    objective,
                    start,
                    args=(clean_returns,),
                    method="L-BFGS-B",
                    jac=True if self.distribution == "neural" else None,
                    bounds=bounds,
                    options=optimizer_options,
                )
            )
        attempts, eligible = [], []
        for index, (start, candidate) in enumerate(zip(starts, optimizer_results), 1):
            reasons = []
            if not candidate.success:
                reasons.append("optimizer_not_converged")
            finite_parameters = bool(np.isfinite(candidate.x).all())
            finite_objective = bool(np.isfinite(candidate.fun))
            if not finite_parameters:
                reasons.append("nonfinite_parameters")
            if not finite_objective:
                reasons.append("nonfinite_objective")
            candidate_arrays, candidate_nll, bound_hits = None, None, None
            if finite_parameters and finite_objective:
                try:
                    candidate_arrays = self._filter_raw(candidate.x, clean_returns)
                    candidate_nll = -float(np.sum(candidate_arrays[4]))
                    bound_hits = int(np.count_nonzero(candidate_arrays[5]))
                    if (not np.isfinite(candidate_nll)
                            or not all(np.isfinite(array).all() for array in candidate_arrays[:5])):
                        reasons.append("nonfinite_filtered_path")
                    if bound_hits:
                        reasons.append("variance_bound_hits")
                except (FloatingPointError, OverflowError, ValueError) as error:
                    reasons.append(f"filter_failed: {error}")
            gradient = getattr(candidate, "jac", None)
            # JSON null preserves invalid diagnostics without emitting NaN/Inf.
            def diagnostic_values(values):
                return [float(value) if np.isfinite(value) else None
                        for value in np.asarray(values).reshape(-1)]
            attempts.append(dict(start_index=index, initial_raw_parameters=diagnostic_values(start),
                raw_parameters=diagnostic_values(candidate.x), success=bool(candidate.success),
                status=int(candidate.status) if getattr(candidate, "status", None) is not None else None,
                message=str(candidate.message), objective=float(candidate.fun) if finite_objective else None,
                iterations=int(getattr(candidate, "nit", 0)), nfev=int(getattr(candidate, "nfev", 0)),
                njev=int(getattr(candidate, "njev", 0)),
                gradient=diagnostic_values(gradient) if gradient is not None else None,
                eligible=not reasons, rejection_reasons=reasons,
                negative_loglikelihood=(candidate_nll if candidate_nll is not None
                                       and np.isfinite(candidate_nll) else None),
                variance_bound_hits=bound_hits))
            if not reasons:
                eligible.append((candidate_nll, index, candidate, candidate_arrays))
        if not eligible:
            raise RuntimeError(f"No converged, finite, unclipped GAS optimization start: {attempts!r}")
        selected_nll, selected_start, optimum, arrays = min(eligible, key=lambda item: item[0])
        lowest_finite = min(float(candidate.fun) for candidate in optimizer_results
                            if np.isfinite(candidate.fun))
        selection = dict(policy="lowest_converged_finite_unclipped_v1",
            number_of_starts=len(optimizer_results), selected_start=selected_start,
            selected_negative_loglikelihood=selected_nll, lowest_finite_objective=lowest_finite,
            selected_minus_lowest_finite_objective=selected_nll-lowest_finite,
            optimizer_options=dict(optimizer_options))
        raw_parameters = np.asarray(optimum.x, dtype=np.float64)
        result = GasFitResult(
            distribution=self.distribution,
            parameters=self.transform_parameters(raw_parameters),
            raw_parameters=raw_parameters,
            conditional_variance=arrays[0],
            log_variance=arrays[1],
            standardized_residuals=arrays[2],
            scores=arrays[3],
            loglikelihood_contributions=arrays[4],
            variance_bound_hits=arrays[5],
            success=bool(optimum.success),
            message=str(optimum.message),
            iterations=int(getattr(optimum, "nit", 0)),
            function_evaluations=int(getattr(optimum, "nfev", 0)),
            gradient_evaluations=int(getattr(optimum, "njev", 0)),
            optimizer_attempts=attempts,
            optimizer_selection=selection,
        )
        self.result_ = result
        return result

    def filter(
        self, returns: ArrayLike, parameters: Mapping[str, float] | None = None
    ) -> GasFitResult:
        """Filter returns with supplied parameters or the most recent fit."""

        clean_returns = _as_returns(returns)
        if parameters is None:
            if self.result_ is None:
                raise RuntimeError("fit the model or supply parameters before filtering")
            parameters = self.result_.parameters
        raw_parameters = self.inverse_transform_parameters(parameters)
        arrays = self._filter_raw(raw_parameters, clean_returns)
        return GasFitResult(
            distribution=self.distribution,
            parameters=dict(parameters),
            raw_parameters=raw_parameters,
            conditional_variance=arrays[0],
            log_variance=arrays[1],
            standardized_residuals=arrays[2],
            scores=arrays[3],
            loglikelihood_contributions=arrays[4],
            variance_bound_hits=arrays[5],
            success=True,
            message="filtered with supplied parameters",
            iterations=0,
            function_evaluations=0,
            gradient_evaluations=0,
        )

    def forecast_from_result(
        self,
        returns: ArrayLike,
        fitted_result: GasFitResult | None = None,
    ) -> GasForecastResult:
        """Evaluate a fixed-parameter one-step-ahead predictive-density path.

        The first forecast state is bridged from the final filtered state and
        score of ``fitted_result``:

        ``f[T + 1 | T] = omega + alpha * score[T] + beta * f[T]``.

        Each subsequent state uses only returns observed earlier in the
        supplied path.  No parameters are re-estimated and no statistic of the
        forecast returns is used for initialization.  Consequently, this
        method is suitable for a chronological test-sample log-score
        evaluation.  Returns must already use the same fixed conditional-mean
        convention and units as the estimation sample.

        Parameters
        ----------
        returns:
            One or more chronologically ordered out-of-sample returns.
        fitted_result:
            The terminal estimation-sample result.  By default the model's
            most recent :meth:`fit` result is used.
        """

        forecast_returns = _as_forecast_returns(returns)
        if fitted_result is None:
            if self.result_ is None:
                raise RuntimeError(
                    "fit the model or supply a fitted result before forecasting"
                )
            fitted_result = self.result_
        if fitted_result.distribution != self.distribution:
            raise ValueError(
                "fitted result distribution does not match the forecasting model"
            )
        if fitted_result.log_variance.size < 1 or fitted_result.scores.size < 1:
            raise ValueError("fitted result must contain a terminal state and score")
        if fitted_result.log_variance.size != fitted_result.scores.size:
            raise ValueError("fitted result state and score lengths do not match")

        parameters = dict(fitted_result.parameters)
        # Validate the constrained parameter mapping without re-transforming
        # and perturbing the values used in the fitted result.
        self.inverse_transform_parameters(parameters)
        terminal_log_variance = float(fitted_result.log_variance[-1])
        terminal_score = float(fitted_result.scores[-1])
        if not np.isfinite(terminal_log_variance) or not np.isfinite(terminal_score):
            raise ValueError("fitted result has a non-finite terminal state or score")

        sample_size = forecast_returns.size
        log_variance = np.empty(sample_size, dtype=np.float64)
        conditional_variance = np.empty(sample_size, dtype=np.float64)
        standardized_residuals = np.empty(sample_size, dtype=np.float64)
        scores = np.empty(sample_size, dtype=np.float64)
        loglikelihood = np.empty(sample_size, dtype=np.float64)
        variance_bound_hits = np.empty(sample_size, dtype=np.bool_)

        current_log_variance, current_bound_hit = self._transition_log_variance(
            terminal_log_variance,
            terminal_score,
            parameters,
        )
        for time_index in range(sample_size):
            log_variance[time_index] = current_log_variance
            variance_bound_hits[time_index] = current_bound_hit
            conditional_variance[time_index] = np.exp(current_log_variance)
            standardized_residuals[time_index] = (
                forecast_returns[time_index]
                / np.sqrt(conditional_variance[time_index])
            )
            scores[time_index], innovation_logpdf = self._score_and_logpdf(
                float(standardized_residuals[time_index]),
                parameters,
            )
            loglikelihood[time_index] = (
                innovation_logpdf - 0.5 * current_log_variance
            )
            current_log_variance, current_bound_hit = (
                self._transition_log_variance(
                    current_log_variance,
                    float(scores[time_index]),
                    parameters,
                )
            )

        if not all(
            np.all(np.isfinite(values))
            for values in (
                log_variance,
                conditional_variance,
                standardized_residuals,
                scores,
                loglikelihood,
            )
        ):
            raise FloatingPointError("forecast path contains a non-finite value")

        return GasForecastResult(
            distribution=self.distribution,
            parameters=parameters,
            conditional_variance=conditional_variance,
            log_variance=log_variance,
            standardized_residuals=standardized_residuals,
            scores=scores,
            loglikelihood_contributions=loglikelihood,
            variance_bound_hits=variance_bound_hits,
            terminal_next_log_variance=current_log_variance,
            terminal_next_variance_bound_hit=current_bound_hit,
        )


GASModel = GasModel


__all__ = [
    "GASModel",
    "GasFitResult",
    "GasForecastResult",
    "GasModel",
    "NeuralInnovation",
]
