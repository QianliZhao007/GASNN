"""Fixed-state news impact diagnostics for log-variance GAS.

These functions evaluate fitted models; they never estimate parameters. The
caller supplies the identified negative density score used in its own filter.
"""
from __future__ import annotations

from typing import Callable, Mapping
import numpy as np


def prepared_density_values(density, z):
    """Identified score/logpdf matching convergence_refit.frozen_filter.

    Interpolate the joint model's uniform raw grid; beyond it retain its
    constant-score exponential tails. No plotting-window renormalization.
    """
    z = np.asarray(z, dtype=np.float64)
    x = density.mean + density.scale * z
    grid = np.linspace(-density.boundary, density.boundary, len(density.score))
    psi = np.interp(x, grid, density.score)
    lp = np.interp(x, grid, density.logpdf)
    lp = np.where(x < grid[0], density.logpdf[0] - density.score[0] * (x-grid[0]), lp)
    lp = np.where(x > grid[-1], density.logpdf[-1] - density.score[-1] * (x-grid[-1]), lp)
    return density.scale * psi, np.log(density.scale) + lp


def news_impact_curve(shocks, parameters: Mapping[str, float], *,
                      reference_variance: float,
                      negative_score: Callable,
                      variance_floor: float = 1e-8,
                      variance_ceiling: float = 1e8):
    """Return next-period volatility for each demeaned percentage-return shock.

    f=log(h), psi=-d log(p_id)/dz, S=1, s=.5*(z*psi-1),
    f_next=omega+alpha*s+beta*f. Reference variance is common to the compared
    models and is fixed before varying shocks; it is not a fitted state path.
    The inherited filter variance bounds are applied and their hits exposed,
    alongside the unbounded update, so clipping cannot silently mimic flat tails.
    """
    r = np.asarray(shocks, dtype=np.float64)
    if r.ndim != 1 or not np.isfinite(r).all():
        raise ValueError("shocks must be a finite one-dimensional vector")
    if not 0 < variance_floor < variance_ceiling:
        raise ValueError("invalid inherited variance bounds")
    if not variance_floor <= reference_variance <= variance_ceiling:
        raise ValueError("reference variance must lie inside filter bounds")
    omega, alpha, beta = [float(parameters[k]) for k in ("omega", "alpha", "beta")]
    if not np.isfinite([omega, alpha, beta]).all() or alpha <= 0 or not 0 < beta < .999:
        raise ValueError("parameters violate the repository GAS convention")
    z = r / np.sqrt(reference_variance)
    psi = np.asarray(negative_score(z), dtype=np.float64)
    if psi.shape != z.shape or not np.isfinite(psi).all():
        raise ValueError("identified score must match shocks and be finite")
    score = .5 * (z * psi - 1)
    raw_f = omega + alpha * score + beta * np.log(reference_variance)
    lower, upper = np.log(variance_floor), np.log(variance_ceiling)
    f = np.clip(raw_f, lower, upper)
    return dict(shock=r, standardized_shock=z, identified_negative_score=psi,
                gas_score=score, unbounded_next_log_variance=raw_f,
                next_log_variance=f, next_volatility=np.exp(.5*f),
                variance_bound_hit=(raw_f < lower) | (raw_f > upper))
