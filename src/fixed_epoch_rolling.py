"""Four-model rolling GAS fits with a fixed two-step 200 -> joint 30 policy.

Estimation accepts past window returns only. Observations to be scored enter a
separate evaluation function after the forecast state and density are frozen.
The canonical state is log variance, psi=-d log(p)/dz, S=1.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any

import numpy as np
import torch

from .convergence_refit import (TrainingSession, fit_two_step_solution,
    two_step_checkpoint, joint_checkpoint, frozen_filter)
from .gas import GasModel
from .gas_diagnostics import prepared_density_values
from .insample_architecture import (InSampleArchitectureConfig, copy_state_dict,
    make_warm_started_joint_model, state_checksum)

MODEL_LABELS = ('GAS-Normal', 'GAS-Student-t', 'GAS-NN-two-step', 'GAS-NN-one-step')
# Checks compare independently evaluated versions of the same frozen filter.
# They are audit allowances, never modifications to forecasts or training.
WARM_START_NLL_ATOL = 2e-7
FORECAST_EQUIVALENCE_ATOL = 1e-10


@dataclass
class WindowFit:
    models: list[dict[str, Any]]
    normalization: dict[str, float]
    timing: dict[str, float]
    audit: dict[str, Any]
    checkpoint: dict[str, Any]


def _next_state(fit, config):
    p = fit.parameters
    f = p['omega'] + p['alpha'] * float(fit.scores[-1]) + p['beta'] * float(fit.log_variance[-1])
    if not math.log(config.variance_floor) <= f <= math.log(config.variance_ceiling):
        raise FloatingPointError('Forecast state would hit an inherited variance bound')
    return f


def fit_fixed_epoch_window(window_returns, *, config: InSampleArchitectureConfig,
                           device: torch.device, architecture='A3') -> WindowFit:
    """Fresh full-batch fits; no prior-window weights or future returns accepted.

    Each window recomputes the raw-return mean and ddof0 standard deviation.
    NN score matching uses standardized returns; GAS/joint fitting uses demeaned
    percentage returns. All three ordinary GAS fits retain the default three
    L-BFGS-B starts. Joint Adam starts fresh from the current two-step solution.
    """
    start = time.perf_counter()
    raw = np.asarray(window_returns, dtype=np.float64)
    if raw.ndim != 1 or len(raw) < 2 or not np.isfinite(raw).all() or raw.std() <= 0:
        raise ValueError('A finite, nonconstant past return window is required')
    if config.final_two_step_epochs != 200 or config.final_one_step_epochs != 30:
        raise ValueError('This protocol requires exactly 200 score and 30 joint updates')
    mean = float(raw.mean()); std = float(raw.std(ddof=0)); y = raw - mean
    normalization = dict(mean=mean, std_ddof0=std, n_obs=len(raw))
    models = []; timing = {}; checkpoint = {}; histories = []
    for label, distribution, clock_name in (
        ('GAS-Normal', 'normal', 'normal_seconds'),
        ('GAS-Student-t', 'student_t', 'student_t_seconds')):
        began = time.perf_counter()
        model = GasModel(distribution, variance_floor=config.variance_floor,
                         variance_ceiling=config.variance_ceiling)
        fitted = model.fit(y, number_of_starts=3)
        if not fitted.success or fitted.variance_bound_hit_count or not np.isfinite(fitted.negative_loglikelihood):
            raise RuntimeError(f'{label} fitting failed: {fitted.message}')
        f = _next_state(fitted, config)
        timing[clock_name] = time.perf_counter() - began
        record = dict(model=label, gas=model, fitted=fitted, parameters=fitted.parameters,
                      forecast_f=f, nn_epochs_completed=None, initializer_nn_epoch=None,
                      mean_nll=fitted.negative_loglikelihood / len(y),
                      optimizer_success=True, optimizer_message=fitted.message,
                      variance_bound_hits=fitted.variance_bound_hit_count)
        models.append(record)
        checkpoint[label] = dict(parameters=fitted.parameters, raw_parameters=fitted.raw_parameters,
            terminal_log_variance=float(fitted.log_variance[-1]), terminal_score=float(fitted.scores[-1]),
            forecast_f=f, success=fitted.success, message=fitted.message, iterations=fitted.iterations,
            function_evaluations=fitted.function_evaluations, gradient_evaluations=fitted.gradient_evaluations)
    began = time.perf_counter()
    two = TrainingSession(architecture, y, config=config, device=device)
    initial_checksum = state_checksum(two.model)
    for _ in range(200):
        two.update()
    timing['two_step_nn_seconds'] = time.perf_counter() - began
    began = time.perf_counter()
    two_row, density = two_step_checkpoint(two.model, two.tensor, 200, config, two.ledger)
    if not two_row['training_rule_valid']:
        raise FloatingPointError(two_row['invalid_reason'])
    timing['diagnostics_seconds'] = time.perf_counter() - began
    began = time.perf_counter()
    gas, fitted = fit_two_step_solution(two)
    timing['two_step_gas_seconds'] = time.perf_counter() - began
    f = _next_state(fitted, config)
    models.append(dict(model='GAS-NN-two-step', gas=gas, fitted=fitted, density=density,
        parameters=fitted.parameters, forecast_f=f, nn_epochs_completed=200, initializer_nn_epoch=None,
        mean_nll=fitted.negative_loglikelihood / len(y), optimizer_success=fitted.success,
        optimizer_message=fitted.message, variance_bound_hits=0, diagnostics=two_row))
    checkpoint['GAS-NN-two-step'] = dict(state=copy_state_dict(two.model),
        optimizer=two.optimizer.state_dict(), parameters=fitted.parameters,
        raw_parameters=fitted.raw_parameters, forecast_f=f, diagnostics=two_row,
        initialization_checksum=initial_checksum, final_checksum=state_checksum(two.model))
    began = time.perf_counter()
    joint, warm = make_warm_started_joint_model(architecture, two.model, fitted.parameters,
                                               config=config, device=device)
    one = TrainingSession(architecture, y, config=config, device=device, joint_model=joint)
    assert not one.optimizer.state
    initial, _, _ = joint_checkpoint(one.model, y, 0, config, one.ledger)
    if not initial['training_rule_valid'] or abs(initial['data_loss'] - models[-1]['mean_nll']) > WARM_START_NLL_ATOL:
        raise FloatingPointError('Joint epoch-zero density/NLL does not reproduce two-step initializer')
    histories.append(initial)
    for epoch in range(1, 31):
        one.update()
        if epoch % 10 == 0:
            row, prepared, path = joint_checkpoint(one.model, y, epoch, config, one.ledger)
            if not row['training_rule_valid']:
                raise FloatingPointError(row['invalid_reason'])
            histories.append(row)
    timing['joint_seconds'] = time.perf_counter() - began
    params = one.model.constrained_parameters_as_floats()
    models.append(dict(model='GAS-NN-one-step', parameters=params, prepared=prepared,
        forecast_f=path.terminal_next_log_variance, nn_epochs_completed=30, initializer_nn_epoch=200,
        mean_nll=path.mean_nll, optimizer_success=None,
        optimizer_message='30 fixed Adam updates; finite audited fit, no convergence assertion',
        variance_bound_hits=0, diagnostics=row))
    checkpoint['GAS-NN-one-step'] = dict(state=copy_state_dict(one.model),
        optimizer=one.optimizer.state_dict(), parameters=params, forecast_f=path.terminal_next_log_variance,
        diagnostics=row, prepared_density=asdict(prepared), joint_history=histories,
        final_checksum=state_checksum(one.model), warm_start=asdict(warm))
    timing['window_seconds'] = time.perf_counter() - start
    return WindowFit(models, normalization, timing,
        dict(warm_start=asdict(warm), joint_epoch0_nll=initial['data_loss'],
             two_step_nll=models[-2]['mean_nll'], nn_initialization_checksum=initial_checksum,
             fresh_adam=True, two_step_epochs=two.epoch, joint_epochs=one.epoch,
             future_returns_supplied_to_fit=False), checkpoint)


def evaluate_window_fit(result: WindowFit, realized_return: float, *, config,
                        risk_alpha=.025) -> list[dict[str, Any]]:
    """Score an already fixed forecast; compute raw-return VaR and ES.

    Risk integration uses the same identified interpolated density as NLL.
    Any tiny mass correction in risk integrals is exposed, not applied to NLL.
    """
    from .forecast_evaluation import (parametric_var_es, neural_var_es,
        quantile_loss, asymmetric_laplace_loss)
    r = float(realized_return)
    if not math.isfinite(r):
        raise ValueError('The realized return must be finite')
    mu = result.normalization['mean']; rows = []
    for model in result.models:
        label = model['model']; p = model['parameters']; f = model['forecast_f']
        sigma = math.exp(.5 * f); z = (r - mu) / sigma; mass = {}
        if 'prepared' in model:
            density = model['prepared']
            lp = float(prepared_density_values(density, np.array([z]))[1][0])
            grid = (np.linspace(-density.boundary, density.boundary, len(density.logpdf)) - density.mean) / density.scale
            logs = density.logpdf + math.log(density.scale)
            left, right = density.scale * density.score[0], density.scale * density.score[-1]
            native = frozen_filter(np.array([r-mu]), density, p, initial_log_variance=f, config=config)
            native_f, native_nll = float(native.log_variance[0]), native.mean_nll
        else:
            lp = float(model['gas']._score_and_logpdf(z, p)[1])
            native = model['gas'].forecast_from_result(np.array([r-mu]), fitted_result=model['fitted'])
            native_f = float(native.log_variance[0]); native_nll = -float(native.loglikelihood_contributions[0])
            if 'density' in model:
                density = model['density']; grid = density.grid; logs = density._logpdf_grid
                left, right = density._left_score, density._right_score
        nll = .5 * f - lp
        if abs(native_f-f) > FORECAST_EQUIVALENCE_ATOL or abs(native_nll-nll) > FORECAST_EQUIVALENCE_ATOL:
            raise AssertionError('Saved forecast differs from native filter')
        if 'NN' in label:
            mass = neural_var_es(grid, logs, left_score=left, right_score=right,
                                 alpha=risk_alpha, mass_tolerance=config.identified_density_tolerance)
            qz, ez = mass['quantile'], mass['expected_shortfall']
        else:
            qz, ez = parametric_var_es('normal' if label=='GAS-Normal' else 'student_t',
                alpha=risk_alpha, degrees_of_freedom=p.get('degrees_of_freedom'))
        q, e = mu + sigma*qz, mu + sigma*ez
        row = dict(model=label, rolling_window_size=result.normalization['n_obs'],
            rolling_return_mean=mu, nn_standardization_std=result.normalization['std_ddof0'],
            forecast_f=f, forecast_variance=sigma*sigma, forecast_volatility=sigma,
            realized_return=r, demeaned_realized_return=r-mu, realized_standardized_innovation=z,
            predictive_NLL=nll, omega=p['omega'], alpha=p['alpha'], beta=p['beta'],
            nu=p.get('degrees_of_freedom'), gas_in_sample_mean_NLL=model['mean_nll'],
            nn_epochs_completed=model['nn_epochs_completed'], initializer_nn_epoch=model['initializer_nn_epoch'],
            optimizer_success=model['optimizer_success'], optimizer_message=model['optimizer_message'],
            variance_bound_hits=model['variance_bound_hits'], VaR_025=q, ES_025=e,
            quantile_loss_025=float(quantile_loss(r,q,alpha=risk_alpha)),
            AL_joint_loss_025=float(asymmetric_laplace_loss(r,q,e,conditional_mean=mu,alpha=risk_alpha)),
            native_forecast_check=True)
        row.update({'risk_'+k:v for k,v in mass.items()})
        if 'diagnostics' in model:
            d=model['diagnostics']
            for key in ('data_loss','effective_objective','nn_l2_penalty','weighted_boundary_penalty',
                'psi_left','psi_right','raw_mean_m','raw_std_a','identified_density_integral',
                'identified_density_mean','identified_density_variance'):
                row[key]=d.get(key)
        rows.append(row)
    return rows
