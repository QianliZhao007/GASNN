#!/usr/bin/env python3
"""Select a shared neural architecture or fit in-sample GAS specifications."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch
from scipy.integrate import cumulative_trapezoid
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.convergence_refit import TrainingSession, joint_checkpoint, two_step_checkpoint
from src.gas import GasModel
from src.gas_diagnostics import prepared_density_values
from src.insample_architecture import (
    ARCHITECTURE_SPECS,
    InSampleArchitectureConfig,
    architecture_parameter_count,
    architecture_spec,
    make_warm_started_joint_model,
    select_one_step_with_predictive_validation,
    select_shared_architecture,
    select_two_step_with_predictive_validation,
)
from src.joint_gas_nn import save_joint_gas_nn
from src.score_nn import save_score_model

RETURN_COLUMN = "Next_Day_Close_Log_Return_Percent"
TWO_STEP_EPOCHS = (30, 200)
JOINT_EPOCHS = 30
WARM_START_ATOL = 2e-7
MODEL_ORDER = (
    "GAS-Normal", "GAS-Student-t",
    "GAS-NN-two-step-e30", "GAS-NN-two-step-e200",
    "GAS-NN-one-step-init30-e30", "GAS-NN-one-step-init200-e30",
)


def configuration():
    return InSampleArchitectureConfig(
        boundary_threshold=0.01,
        final_two_step_epochs=max(TWO_STEP_EPOCHS),
        final_one_step_epochs=JOINT_EPOCHS,
    )


def read_sample(path, start, training_end, fit_end):
    """Read a chronological fitting block without parsing held-out returns."""
    start, training_end, fit_end = map(pd.Timestamp, (start, training_end, fit_end))
    if not start < training_end < fit_end:
        raise ValueError("Expected start < training end < fitting end.")
    dates = pd.read_csv(path, usecols=["Date"], parse_dates=["Date"])["Date"]
    if dates.empty or dates.isna().any() or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("Dates must be nonempty, strictly increasing, and unique.")
    keep = dates.between(start, fit_end)
    count = int(keep.sum())
    if not count:
        raise ValueError("No returns in the fitting period.")
    first = int(np.flatnonzero(keep.to_numpy())[0])
    frame = pd.read_csv(
        path, usecols=["Date", RETURN_COLUMN], parse_dates=["Date"],
        skiprows=range(1, first + 1), nrows=count,
    )
    if not frame.Date.equals(dates[keep].reset_index(drop=True)):
        raise ValueError("Return rows do not match the fitting dates.")
    values = frame[RETURN_COLUMN].to_numpy(dtype=np.float64)
    training = frame.Date <= training_end
    if (int(training.sum()) < 2 or int((~training).sum()) < 1
            or not np.isfinite(values).all() or np.std(values[training]) <= 0
            or np.std(values) <= 0):
        raise ValueError("Training and fitting data must be finite and varying; validation must be nonempty.")
    frame["Sample"] = np.where(training, "training", "validation")
    periods = {}
    for key, selected in (
        ("training", frame.Date[training]),
        ("validation", frame.Date[~training]),
        ("fitting", frame.Date),
        ("test", dates[dates > fit_end]),
    ):
        periods[key] = {
            "start": str(selected.iloc[0].date()) if len(selected) else None,
            "end": str(selected.iloc[-1].date()) if len(selected) else None,
            "n_obs": len(selected),
        }
    return frame, periods


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def select_architecture(frame, config, device, output, metadata):
    train = frame.loc[frame.Sample == "training", RETURN_COLUMN].to_numpy(dtype=np.float64)
    validation = frame.loc[frame.Sample == "validation", RETURN_COLUMN].to_numpy(dtype=np.float64)
    mean, std = float(train.mean()), float(train.std(ddof=0))
    train, validation = train - mean, validation - mean
    metadata["training_normalization"] = {"mean": mean, "std_ddof0": std}
    rows = []
    for spec in ARCHITECTURE_SPECS:
        row = {
            "architecture": spec.label,
            "nn_parameter_count": architecture_parameter_count(spec),
            "two_step_best_validation_predictive_mean_nll": math.nan,
            "one_step_best_validation_predictive_mean_nll": math.nan,
            "candidate_status": "failed",
        }
        try:
            two = select_two_step_with_predictive_validation(
                spec, train / std, validation / std, train, validation,
                config=config, device=device, gas_number_of_starts=3,
            )
            pd.DataFrame(two.history).to_csv(output / f"{spec.key}_two_step_history.csv", index=False)
            row.update(two_step_best_validation_predictive_mean_nll=two.best_validation_predictive_mean_nll,
                       two_step_strict_best_epoch=two.selected_epoch,
                       two_step_boundary_valid=two.selected_record["boundary_valid"])
            save_score_model(two.model, output / f"{spec.key}_two_step.pt", metadata=json_safe({
                **metadata, "selected_epoch": two.selected_epoch,
                "gas_parameters": two.gas_fit.parameters,
            }))
            joint, audit = make_warm_started_joint_model(
                spec, two.model, two.gas_fit.parameters, config=config, device=device,
            )
            if not audit.valid:
                raise RuntimeError("Joint warm-start verification failed.")
            one = select_one_step_with_predictive_validation(
                joint, train, validation, spec=spec, config=config, device=device,
            )
            pd.DataFrame(one.history).to_csv(output / f"{spec.key}_one_step_history.csv", index=False)
            row.update(one_step_best_validation_predictive_mean_nll=one.best_validation_predictive_mean_nll,
                       one_step_strict_best_epoch=one.selected_epoch,
                       one_step_boundary_valid=one.selected_record["boundary_valid"],
                       candidate_status="success")
            save_joint_gas_nn(one.model, output / f"{spec.key}_one_step.pt", metadata=json_safe({
                **metadata, "selected_epoch": one.selected_epoch,
                "warm_start": asdict(audit),
            }))
        except Exception as error:
            row.update(candidate_status="failed", failure=f"{type(error).__name__}: {error}")
            print(f"{spec.label}: {row['failure']}", file=sys.stderr, flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(output / "architecture_selection.csv", index=False)
    selection = select_shared_architecture(rows, tie_tolerance=config.architecture_tie_tolerance)
    pd.DataFrame(selection.rows).to_csv(output / "architecture_selection.csv", index=False)
    write_json(output / "selected_architecture.json", selection.to_dict())
    metadata["selection"] = selection.to_dict()
    metadata["candidate_failures"] = [row for row in rows if row["candidate_status"] == "failed"]
    print(f"Selected architecture: {selection.selected_architecture_id} ({selection.selected_architecture})")


def prepared_quantiles(density, probabilities):
    """Invert the normalized grid CDF with its analytical exponential tails."""
    grid = (np.linspace(-density.boundary, density.boundary, len(density.score))
            - density.mean) / density.scale
    pdf = np.exp(density.logpdf) * density.scale
    left_rate = -density.scale * density.score[0]
    right_rate = density.scale * density.score[-1]
    if not (left_rate > 0 and right_rate > 0 and np.isfinite(pdf).all()):
        raise ValueError("Invalid density tails.")
    left_mass, right_mass = pdf[0] / left_rate, pdf[-1] / right_rate
    cdf = left_mass + cumulative_trapezoid(pdf, grid, initial=0.0)
    result = np.empty_like(probabilities)
    left, right = probabilities < cdf[0], probabilities > cdf[-1]
    interior = ~(left | right)
    result[left] = grid[0] + np.log(probabilities[left] / left_mass) / left_rate
    result[interior] = np.interp(probabilities[interior], cdf, grid)
    result[right] = grid[-1] - np.log((1.0 - probabilities[right]) / right_mass) / right_rate
    return result


def fit_models(frame, config, device, architecture, output, metadata):
    raw = frame[RETURN_COLUMN].to_numpy(dtype=np.float64)
    returns = raw - raw.mean()
    metadata["fitting_normalization"] = {"mean": float(raw.mean()), "std_ddof0": float(raw.std(ddof=0))}
    summary, paths, grids, qq, diagnostics, histories, optimizer_audits, warm_starts = [], [], [], [], [], [], {}, {}
    grid = np.linspace(-8., 8., 1601)
    probabilities = (np.arange(len(returns)) + .5) / len(returns)

    def fit_gas(gas, label):
        fitted = gas.fit(returns, number_of_starts=3)
        optimizer_audits[label] = {
            "attempts": fitted.optimizer_attempts, "selection": fitted.optimizer_selection,
            "success": fitted.success, "message": fitted.message,
        }
        write_json(output / "optimizer_audit.json", optimizer_audits)
        if not fitted.success:
            raise RuntimeError(f"{label}: {fitted.message}")
        return fitted

    def record(label, parameters, path, score, logpdf, quantiles, *, nn_epochs=None, joint_epochs=None):
        arrays = (path.log_variance, path.conditional_variance, path.standardized_residuals,
                  path.scores, path.loglikelihood_contributions)
        terminal = parameters["omega"] + parameters["alpha"]*path.scores[-1] + parameters["beta"]*path.log_variance[-1]
        if (not all(np.isfinite(a).all() for a in arrays) or np.any(path.conditional_variance <= 0)
                or np.any(path.variance_bound_hits)
                or not math.log(config.variance_floor) <= terminal <= math.log(config.variance_ceiling)):
            raise FloatingPointError(f"{label}: invalid filtered or terminal state.")
        if not np.isfinite(quantiles).all() or np.any(np.diff(quantiles) <= 0):
            raise FloatingPointError(f"{label}: invalid innovation quantiles.")
        nll = -float(path.loglikelihood_contributions.sum())
        long_run_f = parameters["omega"]/(1-parameters["beta"])
        summary.append(dict(model=label, **parameters, score_matching_epochs=nn_epochs,
                            joint_epochs=joint_epochs, n_obs=len(returns), total_nll=nll,
                            mean_nll=nll/len(returns), long_run_log_variance=long_run_f,
                            long_run_variance=math.exp(long_run_f), variance_bound_hits=0,
                            terminal_log_variance=float(terminal)))
        paths.append(pd.DataFrame(dict(date=frame.Date, model=label, demeaned_return=returns,
            log_variance=path.log_variance, conditional_variance=path.conditional_variance,
            conditional_volatility=np.sqrt(path.conditional_variance),
            standardized_residual=path.standardized_residuals, log_variance_score=path.scores,
            loglikelihood_contribution=path.loglikelihood_contributions)))
        grids.append(pd.DataFrame(dict(model=label, z=grid, negative_density_score=score,
                                      density=np.exp(logpdf), log_density=logpdf)))
        qq.append(pd.DataFrame(dict(model=label, probability=probabilities,
            empirical_quantile=np.sort(path.standardized_residuals), theoretical_quantile=quantiles)))
        print(f"{label}: mean NLL = {nll/len(returns):.8f}", flush=True)

    for label, distribution in zip(MODEL_ORDER[:2], ("normal", "student_t")):
        gas = GasModel(distribution, variance_floor=config.variance_floor, variance_ceiling=config.variance_ceiling)
        fit = fit_gas(gas, label)
        if distribution == "normal":
            score, logpdf, quantiles = grid, norm.logpdf(grid), norm.ppf(probabilities)
        else:
            nu = fit.parameters["degrees_of_freedom"]
            scale = math.sqrt((nu-2)/nu)
            score = (nu+1)*grid/(nu-2+grid**2)
            logpdf, quantiles = t.logpdf(grid/scale, nu)-math.log(scale), t.ppf(probabilities, nu)*scale
        record(label, fit.parameters, fit, score, logpdf, quantiles)

    # Both score-matching estimators are snapshots of the same optimizer trajectory.
    two = TrainingSession(architecture, returns, config=config, device=device)
    snapshots = {}
    for epoch in range(1, max(TWO_STEP_EPOCHS)+1):
        two.update()
        if epoch in TWO_STEP_EPOCHS:
            snapshots[epoch] = copy.deepcopy(two.model)

    for epoch, score_model in snapshots.items():
        label = f"GAS-NN-two-step-e{epoch}"
        row, density = two_step_checkpoint(score_model, two.tensor, epoch, config, two.ledger)
        if not row["training_rule_valid"]:
            raise FloatingPointError(f"{label}: {row['invalid_reason']}")
        gas = GasModel("neural", neural_innovation=density,
                       variance_floor=config.variance_floor, variance_ceiling=config.variance_ceiling)
        fit = fit_gas(gas, label)
        logpdf = np.asarray([density.logpdf_scalar(float(z)) for z in grid])
        record(label, fit.parameters, fit, density.score(grid), logpdf,
               density.quantile(probabilities), nn_epochs=epoch)
        diagnostics.append(dict(model=label, **row))
        save_score_model(score_model, output / f"{label}.pt",
                         metadata=json_safe({**metadata, "epoch": epoch, "gas_parameters": fit.parameters,
                                             "density_diagnostics": row}))

        joint_label = f"GAS-NN-one-step-init{epoch}-e{JOINT_EPOCHS}"
        joint, warm = make_warm_started_joint_model(architecture, score_model, fit.parameters,
                                                   config=config, device=device)
        one = TrainingSession(architecture, returns, config=config, device=device, joint_model=joint)
        if not warm.valid or one.optimizer.state:
            raise RuntimeError(f"{joint_label}: invalid warm start.")
        for update in range(JOINT_EPOCHS+1):
            if update:
                one.update()
            row, prepared, path = joint_checkpoint(one.model, returns, update, config, one.ledger)
            if not row["training_rule_valid"]:
                raise FloatingPointError(f"{joint_label}, epoch {update}: {row['invalid_reason']}")
            if not update:
                difference = abs(path.mean_nll-fit.negative_loglikelihood/len(returns))
                reference_logpdf = np.asarray([density.logpdf_scalar(float(z)) for z in density.grid])
                _, warm_logpdf = prepared_density_values(prepared, density.grid)
                density_difference = float(np.max(np.abs(reference_logpdf-warm_logpdf)))
                if max(difference, density_difference) > WARM_START_ATOL:
                    raise RuntimeError(f"{joint_label}: initializer likelihood or density differs.")
                warm_starts[joint_label] = {**asdict(warm), "mean_nll_difference": difference,
                                            "maximum_log_density_difference": density_difference,
                                            "fresh_adam": True}
            histories.append(dict(model=joint_label, **row))
        score, logpdf = prepared_density_values(prepared, grid)
        record(joint_label, one.model.constrained_parameters_as_floats(), path, score, logpdf,
               prepared_quantiles(prepared, probabilities), nn_epochs=epoch, joint_epochs=JOINT_EPOCHS)
        diagnostics.append(dict(model=joint_label, **row))
        save_joint_gas_nn(one.model, output / f"{joint_label}.pt",
                          metadata=json_safe({**metadata, "initializer_epoch": epoch, "epochs": JOINT_EPOCHS,
                                              "density_diagnostics": row, "warm_start": warm_starts[joint_label]}))

    def ordered(data):
        return data.assign(rank=data.model.map({m: i for i, m in enumerate(MODEL_ORDER)})).sort_values(
            "rank", kind="stable").drop(columns="rank")

    for name, data in (
        ("model_summary", pd.DataFrame(summary)), ("filtered_paths", pd.concat(paths)),
        ("density_score_grid", pd.concat(grids)), ("qq_data", pd.concat(qq)),
        ("neural_density_diagnostics", pd.DataFrame(diagnostics)),
        ("joint_training_history", pd.DataFrame(histories)),
    ):
        ordered(data).to_csv(output / f"{name}.csv", index=False)
    write_json(output / "warm_start_audit.json", warm_starts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/sp500_intraday_daily_returns.csv")
    parser.add_argument("--start", default="2004-01-01")
    parser.add_argument("--training-end", default="2015-12-31")
    parser.add_argument("--fit-end", default="2019-12-31")
    parser.add_argument("--architecture", choices=tuple(s.key for s in ARCHITECTURE_SPECS), default="A3")
    parser.add_argument("--select-architecture", action="store_true",
                        help="Run predictive-validation architecture selection instead of the final fits.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--check-data", action="store_true", help="Validate the sample and exit without fitting.")
    args = parser.parse_args(argv)
    frame, periods = read_sample(args.data, args.start, args.training_end, args.fit_end)
    if args.check_data:
        print(json.dumps(periods, indent=2))
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    config = configuration()
    output = args.output_dir or ROOT / "outputs" / ("architecture_selection" if args.select_architecture else "insample")
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(status="running", mode="selection" if args.select_architecture else "fit",
                    architecture=None if args.select_architecture else architecture_spec(args.architecture).label,
                    data=str(args.data), data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                    periods=periods, config=asdict(config), device=str(device),
                    software=dict(python=platform.python_version(), torch=str(torch.__version__),
                                  numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
                    return_units="percentage log returns", full_batch=True,
                    score_matching_dtype="float32", joint_dtype=config.joint_dtype)
    metadata_path = output / "run_metadata.json"
    write_json(metadata_path, metadata)
    try:
        if args.select_architecture:
            select_architecture(frame, config, device, output, metadata)
        else:
            fit_models(frame, config, device, args.architecture, output, metadata)
        metadata["status"] = "completed_with_candidate_failures" if metadata.get("candidate_failures") else "completed"
    except Exception as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(metadata_path, metadata)


if __name__ == "__main__":
    main()
