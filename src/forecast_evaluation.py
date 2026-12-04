"""Tail-risk forecasts, forecast losses, and a dependent-loss MCS.

Returns, VaR, and ES use the same return units; lower-tail VaR and ES are
signed return forecasts.  Taylor's AL score uses the forecast-origin mean:
https://users.ox.ac.uk/~mast0315/VaRESALD.pdf, equations (6)--(8), (14).
The MCS uses Hansen, Lunde and Nason (2011), doi:10.3982/ECTA5771,
the range statistic and stationary bootstrap.  Its 75% confidence level
corresponds to a 25% test size, separately from the 2.5% risk probability.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import exprel
from scipy.stats import norm, t as student_t


# These are numerical/audit settings, not extra density-model parameters.
# The series avoids cancellation in the first moment of a nearly flat cell.
LOG_CELL_SERIES_THRESHOLD = 1e-3
# This audits the inherited trapezoidal normalization against the exact
# integral of the log-linearly interpolated density used by the likelihood.
DEFAULT_DENSITY_MASS_TOLERANCE = 1e-5


def _risk_probability(alpha: float) -> float:
    if not math.isfinite(alpha) or not 0 < alpha < .5:
        raise ValueError("alpha must be a finite lower-tail probability in (0, .5)")
    return float(alpha)


def parametric_var_es(distribution: str, *, alpha: float = .025,
                      degrees_of_freedom: float | None = None) -> tuple[float, float]:
    """Return VaR/ES of the unit-variance Normal or Student-t innovation."""
    alpha = _risk_probability(alpha)
    if distribution == "normal":
        quantile = float(norm.ppf(alpha))
        return quantile, -float(norm.pdf(quantile)) / alpha
    if distribution != "student_t":
        raise ValueError("distribution must be normal or student_t")
    if degrees_of_freedom is None or not math.isfinite(degrees_of_freedom) or degrees_of_freedom <= 2:
        raise ValueError("standardized Student-t requires finite degrees_of_freedom > 2")
    nu = float(degrees_of_freedom)
    raw_quantile = float(student_t.ppf(alpha, nu))
    scale = math.sqrt((nu - 2) / nu)
    es = -scale * (nu + raw_quantile**2) / (nu - 1) * student_t.pdf(raw_quantile, nu) / alpha
    return scale * raw_quantile, float(es)


def _loglinear_cell_integrals(left, right, log_left, log_right):
    """Mass and first moment of exp(linearly interpolated log density).

    Scaling from each cell's larger endpoint avoids an intermediate overflow.
    For |delta|<1e-3 the seven-order Bernoulli series for the conditional
    location has omitted error below float64 precision; no density is floored.
    """
    left, right, log_left, log_right = np.broadcast_arrays(
        *[np.asarray(v, dtype=float) for v in (left, right, log_left, log_right)])
    width = right - left
    delta = log_right - log_left
    mass = np.exp(np.maximum(log_left, log_right)) * width * exprel(-np.abs(delta))
    location_fraction = np.empty_like(delta)
    small = np.abs(delta) < LOG_CELL_SERIES_THRESHOLD
    d = delta[small]
    location_fraction[small] = .5 + d / 12 - d**3 / 720 + d**5 / 30240 - d**7 / 1209600
    positive = ~small & (delta > 0)
    d = delta[positive]
    location_fraction[positive] = -1 / np.expm1(-d) - 1 / d
    negative = ~small & (delta < 0)
    d = delta[negative]
    location_fraction[negative] = 1 + 1 / np.expm1(d) - 1 / d
    first = mass * (left + width * location_fraction)
    return mass, first


def neural_var_es(grid, logpdf, *, left_score: float, right_score: float,
                  alpha: float = .025,
                  mass_tolerance: float = DEFAULT_DENSITY_MASS_TOLERANCE) -> dict[str, Any]:
    """VaR/ES from identified logpdf knots and constant-score outer tails.

    Integrate exactly within each log-linear cell and analytically beyond the
    outer knots.  The old density constructor normalizes with a trapezoidal
    rule, so the likelihood's interpolated density has a tiny mass discrepancy.
    Reject a discrepancy above ``mass_tolerance``; otherwise divide risk
    integrals by their measured total mass.  This reported correction affects
    only risk quadrature, never the fitted model or predictive log likelihood.
    """
    alpha = _risk_probability(alpha)
    x, lp = np.asarray(grid, dtype=float), np.asarray(logpdf, dtype=float)
    if x.ndim != 1 or len(x) < 2 or lp.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(lp).all() or not (np.diff(x) > 0).all():
        raise ValueError("grid/logpdf must be finite matching vectors with strictly increasing grid")
    if not np.isfinite([left_score, right_score]).all() or left_score >= 0 or right_score <= 0:
        raise ValueError("integrable constant-score tails require left_score < 0 < right_score")
    if not math.isfinite(mass_tolerance) or mass_tolerance <= 0:
        raise ValueError("mass_tolerance must be positive and finite")
    left_rate, right_rate = -float(left_score), float(right_score)
    left_mass, right_mass = math.exp(float(lp[0])) / left_rate, math.exp(float(lp[-1])) / right_rate
    left_first = left_mass * (x[0] - 1 / left_rate)
    cell_mass, cell_first = _loglinear_cell_integrals(x[:-1], x[1:], lp[:-1], lp[1:])
    mass = float(left_mass + cell_mass.sum() + right_mass)
    if not math.isfinite(mass) or mass <= 0 or abs(mass - 1) > mass_tolerance:
        raise ValueError(f"interpolated neural density mass {mass!r} fails tolerance {mass_tolerance}")
    target = alpha * mass
    cdf_knots = left_mass + np.concatenate(([0.], np.cumsum(cell_mass)))
    if target <= left_mass:
        quantile = float(x[0] + math.log(target / left_mass) / left_rate)
        tail_first = target * (quantile - 1 / left_rate)
        integrated_mass = target
        region = "analytical_left_tail"
    elif target >= cdf_knots[-1]:
        remaining = mass - target
        quantile = float(x[-1] - math.log(remaining / right_mass) / right_rate)
        full_first = left_first + float(cell_first.sum()) + right_mass * (x[-1] + 1 / right_rate)
        tail_first = full_first - remaining * (quantile + 1 / right_rate)
        integrated_mass = target
        region = "analytical_right_tail"
    else:
        i = int(np.searchsorted(cdf_knots, target, side="right") - 1)
        fraction = float((target - cdf_knots[i]) / cell_mass[i])
        delta = float(lp[i + 1] - lp[i])
        if fraction == 0 or fraction == 1 or delta == 0:
            location_fraction = fraction
        elif delta > 0:
            # logaddexp handles large positive deltas without exp(delta).
            # For a small delta, log1p/expm1 preserves relative accuracy.
            if delta < LOG_CELL_SERIES_THRESHOLD:
                location_fraction = math.log1p(fraction * math.expm1(delta)) / delta
            else:
                location_fraction = float(np.logaddexp(math.log1p(-fraction), math.log(fraction) + delta)) / delta
        else:
            location_fraction = math.log1p(fraction * math.expm1(delta)) / delta
        quantile = float(x[i] + (x[i + 1] - x[i]) * location_fraction)
        partial_logpdf = float(lp[i] + delta * location_fraction)
        partial_mass, partial_first = _loglinear_cell_integrals(x[i], quantile, lp[i], partial_logpdf)
        integrated_mass = float(cdf_knots[i] + partial_mass)
        tail_first = left_first + float(cell_first[:i].sum()) + float(partial_first)
        region = "loglinear_grid_cell"
    es = float(tail_first / target)
    if not np.isfinite([quantile, es]).all() or es > quantile:
        raise FloatingPointError("neural tail risk is non-finite or ES exceeds VaR")
    return dict(quantile=quantile, expected_shortfall=es, alpha=alpha,
                exact_integral=mass, mass_error=mass - 1, mass_tolerance=mass_tolerance,
                normalization_correction=1 / mass, cdf_at_quantile=integrated_mass / mass,
                quantile_region=region, left_tail_mass=left_mass / mass,
                right_tail_mass=right_mass / mass,
                integration_method="exact log-linear cells and analytical exponential tails")


def quantile_loss(observed, var, *, alpha: float = .025):
    """Taylor (14): rho_alpha(r-q)=(r-q)*(alpha-I[r<=q])."""
    alpha = _risk_probability(alpha)
    y, q = np.broadcast_arrays(np.asarray(observed, dtype=float), np.asarray(var, dtype=float))
    if not np.isfinite(y).all() or not np.isfinite(q).all():
        raise ValueError("observations and VaR forecasts must be finite")
    return (y - q) * (alpha - (y <= q))


def asymmetric_laplace_loss(observed, var, es, *, conditional_mean=0., alpha: float = .025):
    """Exact negative conditional AL log likelihood in Taylor equation (7).

    b=alpha*(mu-ES) and loss=log((mu-ES)/(1-alpha))+rho(r-q)/b.
    Supplying raw returns/VaR/ES and their origin-known mu is equivalent to
    centering all three forecasts/observations and using mu=0.  This assumes
    the supplied mu is the conditional mean model; it is common to all GAS
    forecasts at an origin.  No realized future mean enters this score.
    """
    alpha = _risk_probability(alpha)
    y, q, e, mu = np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in (observed, var, es, conditional_mean)])
    if not all(np.isfinite(v).all() for v in (y, q, e, mu)):
        raise ValueError("AL observations, forecasts and mean must be finite")
    if (e > q).any() or (mu <= e).any():
        raise ValueError("AL loss requires ES <= VaR and ES below the conditional mean")
    gap = mu - e
    return np.log(gap / (1 - alpha)) + quantile_loss(y, q, alpha=alpha) / (alpha * gap)


def aergarch_al_joint_loss(observed, var, es, *, alpha: float = .025):
    """Per-observation AL loss in AERGARCH equation (18), arXiv:2411.17136v2.

    L = -log((alpha-1)/ES) - rho_alpha(r-VaR)/(alpha*ES).
    The paper reports the sample mean of these losses. This convention uses
    the supplied signed return-scale VaR and ES directly, with ES < 0; no
    rolling conditional mean is subtracted. It is the zero-mean AL scoring
    convention, not the mean-adjusted score in asymmetric_laplace_loss.
    No clipping, floor, or replacement is applied to an invalid ES forecast.
    """
    alpha = _risk_probability(alpha)
    y, q, e = np.broadcast_arrays(*[np.asarray(v, dtype=float)
                                    for v in (observed, var, es)])
    if not all(np.isfinite(v).all() for v in (y, q, e)):
        raise ValueError("Equation (18) requires finite returns, VaR and ES")
    if (e >= 0).any() or (e > q).any():
        raise ValueError("Equation (18) requires ES < 0 and ES <= VaR")
    return -np.log((alpha - 1) / e) - quantile_loss(y, q, alpha=alpha) / (alpha * e)


def _stationary_bootstrap_indices(observations: int, replications: int,
                                  expected_block_length: float, rng):
    """Circular stationary blocks with geometric lengths and shared model draws."""
    indices = np.empty((replications, observations), dtype=np.int64)
    indices[:, 0] = rng.integers(observations, size=replications)
    restart_probability = 1 / expected_block_length
    for t in range(1, observations):
        restart = rng.random(replications) < restart_probability
        indices[:, t] = (indices[:, t - 1] + 1) % observations
        indices[restart, t] = rng.integers(observations, size=int(restart.sum()))
    return indices


def _range_mcs(losses: np.ndarray, bootstrap_indices: np.ndarray):
    """Range-statistic elimination with common, null-centered bootstrap draws.

    No variance jitter is added. Identical loss pairs have t=0; a nonzero
    deterministic loss difference with zero bootstrap variance has signed
    infinite t. These limiting cases are explicit numerical behavior, outside
    the paper's positive differential-variance assumption. Monte Carlo
    p-values use (1+count[T*>=T])/(B+1), so exact
    ties are retained and zero simulated exceedances do not yield a zero p.
    """
    n, k = losses.shape
    mean = losses.mean(axis=0)
    pair_mean = mean[:, None] - mean[None, :]
    boot_mean = np.empty((len(bootstrap_indices), k), dtype=float)
    for b, indices in enumerate(bootstrap_indices):
        boot_mean[b] = losses[indices].mean(axis=0)
    centered = boot_mean[:, :, None] - boot_mean[:, None, :] - pair_mean
    sd = np.sqrt(np.mean(centered**2, axis=0))
    observed = np.zeros((k, k), dtype=float)
    np.divide(pair_mean, sd, out=observed, where=sd > 0)
    deterministic = (sd == 0) & (pair_mean != 0)
    observed[deterministic] = np.sign(pair_mean[deterministic]) * np.inf
    boot_stat = np.zeros_like(centered)
    np.divide(centered, sd, out=boot_stat, where=sd > 0)
    active = list(range(k))
    records = []
    cumulative_p = 0.
    while len(active) > 1:
        current = observed[np.ix_(active, active)]
        statistic = float(np.max(current))
        boot_max = boot_stat[:, active][:, :, active].max(axis=(1, 2))
        raw_p = float((1 + np.count_nonzero(boot_max >= statistic)) / (len(boot_max) + 1))
        cumulative_p = max(cumulative_p, raw_p)
        worst_position = int(np.argmax(current.max(axis=1)))
        eliminated = active.pop(worst_position)
        records.append(dict(model_index=eliminated, elimination_order=len(records) + 1,
                            range_statistic=statistic, step_pvalue=raw_p, mcs_pvalue=cumulative_p))
    records.append(dict(model_index=active[0], elimination_order=k, range_statistic=None,
                        step_pvalue=1., mcs_pvalue=1.))
    return records


def model_confidence_set(losses: pd.DataFrame, *, confidence: float = .75,
                         bootstrap_replications: int = 10_000,
                         expected_block_length: float = 10., seed: int = 1234,
                         minimum_observations: int = 30) -> dict[str, Any]:
    """Return the range MCS for a date-by-model matrix of lower-is-better losses.

    All models use exactly the same chronological observations; missing rows
    are rejected. The minimum observation count is a reporting guard, not an asymptotic
    validity guarantee. Short samples defer inference.
    Defaults are fixed before OOS evaluation and not optimized on loss rankings.
    The statistical coverage interpretation requires the paper's assumptions
    on stationary, weakly dependent loss differences and finite moments.
    """
    if not isinstance(losses, pd.DataFrame) or losses.shape[1] < 2 or not losses.columns.is_unique:
        raise ValueError("losses must be a DataFrame with at least two uniquely named models")
    if not losses.index.is_unique or not losses.index.is_monotonic_increasing:
        raise ValueError("loss rows must have unique chronologically ordered indices")
    values = losses.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("all models must have finite losses on every common date")
    if not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")
    if isinstance(bootstrap_replications, bool) or not isinstance(bootstrap_replications, int) or bootstrap_replications < 1:
        raise ValueError("bootstrap_replications must be a positive integer")
    if not math.isfinite(expected_block_length) or expected_block_length < 1:
        raise ValueError("expected_block_length must be finite and at least one")
    if not isinstance(minimum_observations, int) or minimum_observations < 2:
        raise ValueError("minimum_observations must be an integer >= 2")
    metadata = dict(confidence=confidence, test_size=1 - confidence,
                    bootstrap_replications=bootstrap_replications, expected_block_length=expected_block_length,
                    seed=seed, observation_count=len(losses), model_count=losses.shape[1],
                    minimum_observations=minimum_observations, statistic="range",
                    bootstrap="stationary circular blocks, shared draws across models",
                    pvalue_convention="(1 + count[T_boot >= T_observed]) / (B + 1)",
                    source="Hansen, Lunde and Nason (2011), doi:10.3982/ECTA5771")
    if len(losses) < minimum_observations:
        return dict(status="deferred_insufficient_observations", included=[], table=[], metadata=metadata)
    if expected_block_length > len(losses):
        raise ValueError("expected block length cannot exceed the evaluation sample")
    indices = _stationary_bootstrap_indices(len(losses), bootstrap_replications,
                                            expected_block_length, np.random.default_rng(seed))
    records = _range_mcs(values, indices)
    for row in records:
        column = losses.columns[row.pop("model_index")]
        row["model"] = str(column)
        row["included"] = row["mcs_pvalue"] >= 1 - confidence
        row["mean_loss"] = float(losses[column].mean())
    return dict(status="computed", included=[r["model"] for r in records if r["included"]],
                table=records, metadata=metadata)
