"""Six rolling GAS variants with two CPU workers and one sequential NN branch.

Every window creates one deterministic score-matching trajectory and captures
epochs 30 and 200. Each frozen score snapshot gets its own three-start GAS fit
and its own freshly initialized joint Adam optimizer. The parent supplies a
persistent process executor; this module never creates CUDA worker processes.
The model equations, identification, optimization and numerical safeguards are
the same as in fixed_epoch_rolling and convergence_refit.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
from datetime import datetime, timezone
import os
import time
import warnings

import numpy as np
import torch

from .convergence_refit import (TrainingSession, TimingLedger,
    fit_two_step_solution, two_step_checkpoint, joint_checkpoint)
from .fixed_epoch_rolling import WindowFit, WARM_START_NLL_ATOL, _next_state
from .gas import GasModel
from .insample_architecture import (InSampleArchitectureConfig, copy_state_dict,
    make_warm_started_joint_model, state_checksum)


TWO_STEP_EPOCHS = (30, 200)
_WORKER_THREAD_LIMITER = None
_WORKER_CPU_THREADS = None


def model_labels(joint_epochs: int = 30) -> tuple[str, ...]:
    if isinstance(joint_epochs, bool) or joint_epochs not in (20, 30):
        raise ValueError('joint_epochs must be 20 or 30 for this comparison')
    return ('GAS-Normal', 'GAS-Student-t', 'GAS-NN-two-step-e30',
            'GAS-NN-two-step-e200', f'GAS-NN-one-step-init30-e{joint_epochs}',
            f'GAS-NN-one-step-init200-e{joint_epochs}')


def initialize_parametric_worker(cpu_threads: int = 1) -> None:
    """ProcessPoolExecutor initializer: CPU-only, with explicit thread limits.

    This is a computational setting, not a change to GAS estimation. Retaining
    the threadpoolctl limiter applies the same limit to loaded BLAS/OpenMP
    libraries, preventing each of the two workers from oversubscribing cores.
    No CUDA discovery or initialization is performed in a worker.
    """
    global _WORKER_THREAD_LIMITER, _WORKER_CPU_THREADS
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1:
        raise ValueError('cpu_threads must be a positive integer')
    from threadpoolctl import threadpool_limits
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(cpu_threads)
    _WORKER_THREAD_LIMITER = threadpool_limits(limits=cpu_threads)
    _WORKER_CPU_THREADS = cpu_threads


def _fit_parametric_worker(label, distribution, demeaned_returns, config):
    """Pickleable CPU task; return the fitted model and worker timing/audits."""
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    values = np.asarray(demeaned_returns, dtype=np.float64)
    if label not in ('GAS-Normal', 'GAS-Student-t') or distribution not in ('normal', 'student_t'):
        raise ValueError('only Normal and Student-t fits belong in CPU workers')
    if (label == 'GAS-Normal') != (distribution == 'normal'):
        raise ValueError('parametric label and distribution disagree')
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        model = GasModel(distribution, variance_floor=config.variance_floor,
                         variance_ceiling=config.variance_ceiling)
        fitted = model.fit(values, number_of_starts=3)
        if not fitted.success or fitted.variance_bound_hit_count or not np.isfinite(fitted.negative_loglikelihood):
            descriptions = [str(w.message) for w in captured]
            raise RuntimeError(f'{label} fitting failed in PID {os.getpid()}: {fitted.message}; warnings={descriptions}')
        forecast_f = _next_state(fitted, config)
    warning_records = [dict(category=w.category.__name__, message=str(w.message),
                            filename=w.filename, lineno=w.lineno) for w in captured]
    ended = time.perf_counter()
    from threadpoolctl import threadpool_info
    worker = dict(model=label, pid=os.getpid(), started_perf_counter=started,
        ended_perf_counter=ended, started_utc=started_utc,
        ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=ended-started,
        cpu_threads=_WORKER_CPU_THREADS, torch_cpu_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(), threadpools=threadpool_info(),
        cuda_initialized=torch.cuda.is_initialized(), warnings=warning_records)
    if worker['cuda_initialized']:
        raise RuntimeError('A parametric worker unexpectedly initialized CUDA')
    record = dict(model=label, gas=model, fitted=fitted, parameters=fitted.parameters,
        forecast_f=forecast_f, nn_epochs_completed=None, initializer_nn_epoch=None,
        mean_nll=fitted.negative_loglikelihood/len(values), optimizer_success=True,
        optimizer_message=fitted.message, variance_bound_hits=fitted.variance_bound_hit_count,
        warnings=warning_records)
    checkpoint = dict(parameters=fitted.parameters, raw_parameters=fitted.raw_parameters,
        terminal_log_variance=float(fitted.log_variance[-1]), terminal_score=float(fitted.scores[-1]),
        forecast_f=forecast_f, success=fitted.success, message=fitted.message,
        iterations=fitted.iterations, function_evaluations=fitted.function_evaluations,
        gradient_evaluations=fitted.gradient_evaluations, worker=worker,
        optimizer_attempts=fitted.optimizer_attempts, optimizer_selection=fitted.optimizer_selection)
    return dict(record=record, checkpoint=checkpoint, worker=worker)


def _cpu_copy(value):
    """Detach checkpoint tensors without sharing mutable optimizer storage."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def _score_trajectory(returns, config, device, architecture):
    """Capture epoch 30 without resetting or evaluating the live optimizer."""
    session = TrainingSession(architecture, returns, config=config, device=device)
    initial_checksum = state_checksum(session.model)
    snapshots = {}
    for epoch in range(1, max(TWO_STEP_EPOCHS)+1):
        session.update()
        if epoch in TWO_STEP_EPOCHS:
            snapshots[epoch] = dict(state=copy_state_dict(session.model),
                optimizer=_cpu_copy(session.optimizer.state_dict()),
                checksum=state_checksum(session.model), epoch=epoch)
    return session, snapshots, initial_checksum


def _snapshot_session(trajectory, snapshot):
    """Create a fitting-only frozen snapshot without a new RNG/Adam reset."""
    session = copy.copy(trajectory)
    session.model = copy.deepcopy(trajectory.model)
    session.model.load_state_dict(snapshot['state'])
    session.epoch = snapshot['epoch']
    session.ledger = TimingLedger()
    # This clone is used for density diagnostics/GAS fitting only. It must
    # never update through the trajectory's live epoch-200 Adam instance.
    session.optimizer = None
    if state_checksum(session.model) != snapshot['checksum']:
        raise AssertionError('Frozen epoch snapshot checksum changed')
    return session


def _fit_neural_snapshots(returns, *, config, device, architecture, joint_epochs):
    started = time.perf_counter()
    timing = {}
    began = time.perf_counter()
    trajectory, snapshots, initial_checksum = _score_trajectory(returns, config, device, architecture)
    timing['two_step_nn_seconds'] = time.perf_counter()-began
    final_live_checksum = state_checksum(trajectory.model)
    records, checkpoints, warm_audits = {}, {}, {}
    diagnostics_seconds = 0.
    for epoch in TWO_STEP_EPOCHS:
        snapshot = snapshots[epoch]
        two = _snapshot_session(trajectory, snapshot)
        began = time.perf_counter()
        two_row, density = two_step_checkpoint(two.model, two.tensor, epoch, config, two.ledger)
        if not two_row['training_rule_valid']:
            raise FloatingPointError(f'Two-step epoch {epoch}: {two_row["invalid_reason"]}')
        diagnostics_seconds += time.perf_counter()-began
        began = time.perf_counter()
        gas, fitted = fit_two_step_solution(two)
        timing[f'two_step{epoch}_gas_seconds'] = time.perf_counter()-began
        two_label = f'GAS-NN-two-step-e{epoch}'
        forecast_f = _next_state(fitted, config)
        mean_nll = fitted.negative_loglikelihood/len(returns)
        records[two_label] = dict(model=two_label, gas=gas, fitted=fitted, density=density,
            parameters=fitted.parameters, forecast_f=forecast_f, nn_epochs_completed=epoch,
            initializer_nn_epoch=None, mean_nll=mean_nll, optimizer_success=fitted.success,
            optimizer_message=fitted.message, variance_bound_hits=0, diagnostics=two_row)
        checkpoints[two_label] = dict(state=_cpu_copy(snapshot['state']),
            optimizer=_cpu_copy(snapshot['optimizer']), parameters=fitted.parameters,
            raw_parameters=fitted.raw_parameters, forecast_f=forecast_f, diagnostics=two_row,
            initialization_checksum=initial_checksum, final_checksum=snapshot['checksum'],
            snapshot_epoch=epoch, trajectory_maximum_epoch=200,
            optimizer_attempts=fitted.optimizer_attempts, optimizer_selection=fitted.optimizer_selection)

        began = time.perf_counter()
        joint, warm = make_warm_started_joint_model(architecture, two.model, fitted.parameters,
                                                   config=config, device=device)
        one = TrainingSession(architecture, returns, config=config, device=device, joint_model=joint)
        if one.optimizer.state:
            raise AssertionError('Each joint initializer must start with a fresh Adam state')
        initial, _, _ = joint_checkpoint(one.model, returns, 0, config, one.ledger)
        if not initial['training_rule_valid'] or abs(initial['data_loss']-mean_nll) > WARM_START_NLL_ATOL:
            raise FloatingPointError(f'Joint epoch zero does not reproduce two-step epoch {epoch}')
        histories = [initial]
        for update in range(1, joint_epochs+1):
            one.update()
            if update % 10 == 0 or update == joint_epochs:
                row, prepared, path = joint_checkpoint(one.model, returns, update, config, one.ledger)
                if not row['training_rule_valid']:
                    raise FloatingPointError(f'Joint init{epoch} epoch {update}: {row["invalid_reason"]}')
                histories.append(row)
        timing[f'joint_from{epoch}_seconds'] = time.perf_counter()-began
        one_label = f'GAS-NN-one-step-init{epoch}-e{joint_epochs}'
        parameters = one.model.constrained_parameters_as_floats()
        records[one_label] = dict(model=one_label, parameters=parameters, prepared=prepared,
            forecast_f=path.terminal_next_log_variance, nn_epochs_completed=joint_epochs,
            initializer_nn_epoch=epoch, mean_nll=path.mean_nll, optimizer_success=None,
            optimizer_message=f'{joint_epochs} fixed Adam updates; finite audited fit, no convergence assertion',
            variance_bound_hits=0, diagnostics=row)
        checkpoints[one_label] = dict(state=copy_state_dict(one.model),
            optimizer=_cpu_copy(one.optimizer.state_dict()), parameters=parameters,
            forecast_f=path.terminal_next_log_variance, diagnostics=row,
            prepared_density=asdict(prepared), joint_history=histories,
            final_checksum=state_checksum(one.model), warm_start=asdict(warm),
            initializer_nn_epoch=epoch, joint_epochs=joint_epochs)
        warm_audits[str(epoch)] = dict(warm_start=asdict(warm), initializer_nn_epoch=epoch,
            joint_epoch0_nll=initial['data_loss'], two_step_nll=mean_nll,
            fresh_adam=True, joint_epochs=one.epoch, snapshot_checksum=snapshot['checksum'],
            snapshot_unchanged_after_joint=(state_checksum(two.model)==snapshot['checksum']))
        if not warm_audits[str(epoch)]['snapshot_unchanged_after_joint']:
            raise AssertionError('Joint fitting changed its frozen two-step initializer')
    if state_checksum(trajectory.model) != final_live_checksum:
        raise AssertionError('Snapshot diagnostics changed the live score-matching trajectory')
    timing['diagnostics_seconds'] = diagnostics_seconds
    timing['neural_branch_seconds'] = time.perf_counter()-started
    audit = dict(warm_starts=warm_audits, nn_initialization_checksum=initial_checksum,
        score_trajectory_epochs=trajectory.epoch, captured_two_step_epochs=list(TWO_STEP_EPOCHS),
        trajectory_final_checksum=final_live_checksum, final_trajectory_unchanged=True,
        shared_deterministic_score_trajectory=True, fresh_adam=True, joint_epochs=joint_epochs,
        safeguards='Inherited density/rate/moment/variance checks; no new model bounds or floors')
    return records, checkpoints, timing, audit


def _interval_overlap(*intervals):
    return max(0., min(interval[1] for interval in intervals)-max(interval[0] for interval in intervals))


def fit_parallel_epoch_window(window_returns, *, config: InSampleArchitectureConfig,
                              device: torch.device, executor, joint_epochs: int = 30,
                              architecture='A3') -> WindowFit:
    """Fit six models from past window returns, overlapping CPU with one NN chain.

    Supply a persistent ProcessPoolExecutor with two workers and the initializer
    above. All likelihood and score-matching settings remain inherited; only
    CPU scheduling changes. Two-step snapshots share exactly the same fresh
    training path. Each joint path has its own density/GAS initializer and Adam.
    """
    started = time.perf_counter()
    labels = model_labels(joint_epochs)
    raw = np.asarray(window_returns, dtype=np.float64)
    if raw.ndim != 1 or len(raw) < 2 or not np.isfinite(raw).all() or raw.std() <= 0:
        raise ValueError('A finite, nonconstant past return window is required')
    if config.final_two_step_epochs != 200 or config.final_one_step_epochs != joint_epochs:
        raise ValueError('Configuration epochs must equal score200 and the requested joint horizon')
    mean, std = float(raw.mean()), float(raw.std(ddof=0))
    values = raw-mean
    normalization = dict(mean=mean, std_ddof0=std, n_obs=len(raw))
    futures = [executor.submit(_fit_parametric_worker, label, distribution, values.copy(), config)
        for label, distribution in [('GAS-Normal','normal'), ('GAS-Student-t','student_t')]]
    neural_started = time.perf_counter()
    try:
        records, checkpoints, timing, audit = _fit_neural_snapshots(values, config=config,
            device=device, architecture=architecture, joint_epochs=joint_epochs)
        neural_ended = time.perf_counter()
        wait_started = time.perf_counter()
        parametric = [future.result() for future in futures]
        timing['parametric_wait_seconds'] = time.perf_counter()-wait_started
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    workers = []
    for item, clock_name in zip(parametric, ('normal_seconds','student_t_seconds')):
        label = item['record']['model']
        records[label] = item['record']
        checkpoints[label] = item['checkpoint']
        workers.append(item['worker'])
        timing[clock_name] = item['worker']['elapsed_seconds']
    intervals = [(w['started_perf_counter'],w['ended_perf_counter']) for w in workers]
    neural_interval = (neural_started,neural_ended)
    triple = _interval_overlap(*intervals, neural_interval)
    overlap = dict(normal_student_t_seconds=_interval_overlap(*intervals),
        neural_with_any_parametric_seconds=sum(_interval_overlap(i,neural_interval) for i in intervals)-triple,
        all_three_seconds=triple)
    worker_pids = sorted(set(w['pid'] for w in workers))
    audit.update(future_returns_supplied_to_fit=False, main_pid=os.getpid(),
        worker_intervals=workers, worker_pids=worker_pids, two_distinct_cpu_workers=len(worker_pids)==2,
        neural_interval=dict(started_perf_counter=neural_started,ended_perf_counter=neural_ended),
        overlap=overlap, parametric_submitted_before_neural=True,
        cuda_worker_count=sum(bool(w['cuda_initialized']) for w in workers))
    audit['parallel'] = {key: audit[key] for key in ('main_pid', 'worker_pids',
        'two_distinct_cpu_workers', 'neural_interval', 'overlap', 'cuda_worker_count',
        'parametric_submitted_before_neural')}
    audit['parallel']['workers'] = workers
    audit['gas_optimizer_diagnostics'] = {
        label: dict(attempts=record['fitted'].optimizer_attempts,
                    selection=record['fitted'].optimizer_selection)
        for label, record in records.items() if record.get('fitted') is not None
    }
    timing['window_seconds'] = time.perf_counter()-started
    return WindowFit([records[label] for label in labels], normalization, timing, audit, checkpoints)
