#!/usr/bin/env python3
"""Estimate and evaluate one-step-ahead rolling GAS forecasts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import multiprocessing
import os
import re
import json
from pathlib import Path
import sys
import time
import traceback
import warnings

import torch
import numpy as np
import pandas as pd
import scipy
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fixed_epoch_rolling import evaluate_window_fit
from src.forecast_evaluation import aergarch_al_joint_loss, model_confidence_set
from src.insample_architecture import InSampleArchitectureConfig
from src.parallel_epoch_rolling import (
    fit_parallel_epoch_window, initialize_parametric_worker, model_labels,
)
from src.refit_stopping import atomic_json

RETURN_COLUMN = "Next_Day_Close_Log_Return_Percent"
LOSS_COLUMNS = ("predictive_NLL", "quantile_loss_025", "AL_joint_loss_eq18_025")
RISK_ALPHA = .025
MCS_CONFIDENCE = .75
MCS_SEED = 1234
MCS_MINIMUM_OBSERVATIONS = 30


def load_data(path, *, return_column=RETURN_COLUMN,
              estimation_start="2004-01-01", split_date="2020-01-01",
              start_date=None, end_date=None, steps=3, full_run=False):
    """Load a chronological estimation sample and the selected evaluation dates."""
    start_date = start_date or split_date
    bounds = (estimation_start, split_date, start_date, end_date)
    for bound in bounds:
        if bound is not None and datetime.strptime(bound, "%Y-%m-%d").strftime("%Y-%m-%d") != bound:
            raise ValueError("Use YYYY-MM-DD dates")
    if not estimation_start < split_date <= start_date or (end_date and end_date < start_date):
        raise ValueError("Invalid estimation or forecast date range")
    if steps < 1:
        raise ValueError("steps must be positive")
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        header = next(csv.reader(handle))
    if return_column == "Date" or any(header.count(name) != 1 for name in ("Date", return_column)):
        raise ValueError("A unique Date and return column are required")

    labels = pd.read_csv(path, usecols=["Date"], dtype=str).Date
    if labels.empty or not labels.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False).all():
        raise ValueError("Dates must be nonmissing strings in YYYY-MM-DD format")
    dates = pd.to_datetime(labels, format="%Y-%m-%d", errors="raise")
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Dates must be unique and strictly increasing")
    retained = labels[labels.ge(estimation_start)].tolist()
    past = [date for date in retained if date < split_date]
    candidates = [date for date in retained if start_date <= date and (end_date is None or date <= end_date)]
    selected = candidates if full_run else candidates[:steps]
    if len(past) < 2 or not selected or (not full_run and len(selected) < steps):
        raise ValueError("Insufficient estimation observations or requested forecast dates")

    # Parse returns only through the final selected origin.
    first = int(np.flatnonzero(labels.eq(retained[0]).to_numpy())[0])
    count = retained.index(selected[-1]) + 1
    frame = pd.read_csv(path, usecols=["Date", return_column], parse_dates=["Date"],
                        skiprows=range(1, first + 1), nrows=count)
    frame = frame.rename(columns={return_column: "return"})
    values = frame["return"].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or values[:len(past)].std(ddof=0) <= 0:
        raise ValueError("Returns must be finite with a nonconstant initial window")
    frame["return"] = values
    if frame.Date.dt.strftime("%Y-%m-%d").tolist() != retained[:count]:
        raise ValueError("The loaded rows do not match the requested dates")
    sample = dict(estimation_start=past[0], estimation_end=past[-1], window_size=len(past),
                  forecast_start=selected[0], forecast_end=selected[-1],
                  forecast_count=len(selected), return_column=return_column)
    return frame, selected, sample


def estimation_window(frame, date, window_size):
    """Return exactly the preceding window_size observations."""
    positions = np.flatnonzero(frame.Date.eq(pd.Timestamp(date)).to_numpy())
    if len(positions) != 1 or window_size < 2 or positions[0] < window_size:
        raise ValueError("A unique forecast date with a complete past window is required")
    return frame.iloc[positions[0] - window_size:positions[0]]


def clean(value):
    """Convert numerical scalars and missing diagnostics to JSON values."""
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_csv(frame, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def write_loss_reports(forecasts, output, *, bootstrap_replications=10_000,
                       expected_block_length=10.):
    """Aggregate predictive losses and compute model confidence sets."""
    models = list(model_labels())
    dates = sorted(forecasts.forecast_date.unique())
    means = forecasts.groupby("model")[list(LOSS_COLUMNS)].mean().reindex(models)
    write_csv(means.reset_index(), output / "mean_losses.csv")
    tables, details = [], {}
    for metric in LOSS_COLUMNS:
        loss = forecasts.pivot(index="forecast_date", columns="model", values=metric)
        loss = loss.reindex(index=dates, columns=models)
        result = model_confidence_set(loss, confidence=MCS_CONFIDENCE,
                                      bootstrap_replications=bootstrap_replications,
                                      expected_block_length=expected_block_length,
                                      seed=MCS_SEED, minimum_observations=MCS_MINIMUM_OBSERVATIONS)
        details[metric] = result
        if result["status"] == "computed":
            tables.extend(dict(loss=metric, status=result["status"], **row)
                          for row in result["table"])
        else:
            tables.extend(dict(loss=metric, status=result["status"], model=model,
                               mean_loss=float(loss[model].mean())) for model in models)
    write_csv(pd.DataFrame(tables), output / "mcs_results.csv")
    atomic_json(output / "mcs_details.json", clean(details))



def report_period(value):
    """Parse NAME:START:END, using inclusive ISO date bounds."""
    try:
        name, start, end = value.split(":")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError("Invalid period name")
        for date in (start, end):
            if datetime.strptime(date, "%Y-%m-%d").strftime("%Y-%m-%d") != date:
                raise ValueError("Invalid date")
        if end < start:
            raise ValueError("Invalid date range")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use NAME:YYYY-MM-DD:YYYY-MM-DD") from exc
    return name, start, end


def select_report_periods(dates, periods, expected_block_length):
    """Resolve each named period to its available forecast dates."""
    selected = {}
    for name, start, end in periods:
        subset = [date for date in dates if start <= date <= end]
        if not subset:
            raise ValueError(f"Report period {name} has no forecast observations")
        if len(subset) >= MCS_MINIMUM_OBSERVATIONS and expected_block_length > len(subset):
            raise ValueError(f"Expected block length exceeds the sample for {name}")
        selected[name] = subset
    return selected


def write_period_reports(forecasts, output, periods, *, bootstrap_replications=10_000,
                         expected_block_length=10.):
    """Compute loss and MCS summaries from existing forecasts, without fitting."""
    dates = sorted(forecasts.forecast_date.unique())
    selected = select_report_periods(dates, periods, expected_block_length)
    for name in selected:
        if (output / "periods" / name).exists():
            raise FileExistsError(f"Report period {name} already exists")
    for name, start, end in periods:
        subset = selected[name]
        directory = output / "periods" / name
        directory.mkdir(parents=True, exist_ok=False)
        table = forecasts[forecasts.forecast_date.isin(subset)]
        write_loss_reports(table, directory, bootstrap_replications=bootstrap_replications,
                           expected_block_length=expected_block_length)
        atomic_json(directory / "period_metadata.json", dict(
            requested_start=start, requested_end=end, forecast_start=subset[0],
            forecast_end=subset[-1], forecast_count=len(subset)))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/sp500_intraday_daily_returns.csv",
                        help="CSV containing dates and percentage log returns")
    parser.add_argument("--return-column", default=RETURN_COLUMN)
    parser.add_argument("--estimation-start", default="2004-01-01")
    parser.add_argument("--split-date", default="2020-01-01")
    parser.add_argument("--start-date", help="Optional later first forecast date")
    parser.add_argument("--end-date", help="Optional last forecast date")
    parser.add_argument("--namespace", default="rolling", help="Name of a new output and checkpoint directory")
    horizon = parser.add_mutually_exclusive_group()
    horizon.add_argument("--steps", type=int, default=3, help="Number of forecast dates (default: 3)")
    horizon.add_argument("--full-run", action="store_true", help="Forecast over the complete requested range")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2,
                        help="Number of CPU workers for parametric fits")
    parser.add_argument("--cpu-threads", type=int, default=1,
                        help="Numerical library threads per process")
    parser.add_argument("--bootstrap-replications", type=int, default=10_000)
    parser.add_argument("--expected-block-length", type=float, default=10.)
    parser.add_argument("--report-period", type=report_period, action="append", default=[],
                        metavar="NAME:START:END", help="Additional forecast evaluation period (repeatable)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--report-only", action="store_true",
                        help="Create new period reports from a completed forecast namespace")
    action.add_argument("--check-data", action="store_true", help="Inspect the sample without fitting or saving")
    args = parser.parse_args()
    if not args.namespace or Path(args.namespace).name != args.namespace or args.namespace in (".", ".."):
        parser.error("Use a single nonempty directory name for --namespace")
    if min(args.steps, args.cpu_threads, args.bootstrap_replications) < 1:
        parser.error("Steps, CPU threads and bootstrap replications must be positive")
    if not np.isfinite(args.expected_block_length) or args.expected_block_length < 1:
        parser.error("Expected block length must be finite and at least one")
    names = [name.casefold() for name, _, _ in args.report_period]
    if len(names) != len(set(names)):
        parser.error("Report period names must be unique")
    if args.report_only and not args.report_period:
        parser.error("--report-only requires at least one --report-period")
    return args


def main():
    args = arguments()
    output = ROOT / "outputs" / args.namespace
    if args.report_only:
        metadata = json.loads((output / "run_metadata.json").read_text())
        if metadata.get("status") != "completed":
            raise ValueError("Period reports require a completed forecast run")
        forecast_path = output / "forecasts.csv"
        if sha256(forecast_path) != metadata["forecasts_sha256"]:
            raise ValueError("Forecast data changed after fitting")
        forecasts = pd.read_csv(forecast_path, float_precision="round_trip")
        write_period_reports(forecasts, output, args.report_period,
                             bootstrap_replications=args.bootstrap_replications,
                             expected_block_length=args.expected_block_length)
        return
    source = args.data.resolve()
    source_hash = sha256(source)
    frame, dates, sample = load_data(source, return_column=args.return_column,
        estimation_start=args.estimation_start, split_date=args.split_date,
        start_date=args.start_date, end_date=args.end_date, steps=args.steps, full_run=args.full_run)
    if len(dates) >= MCS_MINIMUM_OBSERVATIONS and args.expected_block_length > len(dates):
        raise ValueError("Expected block length cannot exceed the evaluation sample")
    select_report_periods(dates, args.report_period, args.expected_block_length)
    if args.check_data:
        print(json.dumps(dict(sample=sample, source_sha256=source_hash), indent=2))
        return
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    config = InSampleArchitectureConfig(
        boundary_threshold=.01, final_two_step_epochs=200, final_one_step_epochs=30,
        convergence_relative_nll_tolerance=.001,
    )
    checkpoint = ROOT / "checkpoints" / args.namespace
    if output.exists() or checkpoint.exists():
        raise FileExistsError("Choose a new namespace")
    output.mkdir(parents=True)
    checkpoint.mkdir(parents=True)
    (output / "windows").mkdir()

    metadata = dict(status="running", started_utc=datetime.now(timezone.utc).isoformat(),
        config=asdict(config), architecture="1-8-8-1", models=list(model_labels()),
        sample=sample, forecast_dates=dates, source_file=str(source), source_sha256=source_hash,
        source_code_sha256={p.relative_to(ROOT).as_posix(): sha256(p)
                            for p in [Path(__file__).resolve(), *sorted((ROOT / "src").glob("*.py"))]},
        evaluation=dict(risk_alpha=RISK_ALPHA, mcs_confidence=MCS_CONFIDENCE,
                        bootstrap_replications=args.bootstrap_replications,
                        expected_block_length=args.expected_block_length, mcs_seed=MCS_SEED,
                        mcs_minimum_observations=MCS_MINIMUM_OBSERVATIONS, mcs_statistic="range",
                        report_periods=args.report_period),
        software=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, torch=str(torch.__version__), device=str(device)),
        workers=args.workers, cpu_threads=args.cpu_threads, completed_windows=0, warnings=[])
    metadata_path = output / "run_metadata.json"
    atomic_json(metadata_path, clean(metadata))
    forecasts, timings = [], []
    started = time.perf_counter()
    try:
        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(args.cpu_threads)
        with threadpool_limits(limits=args.cpu_threads), ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_parametric_worker, initargs=(args.cpu_threads,),
        ) as executor:
            for index, date in enumerate(dates, 1):
                began = time.perf_counter()
                window = estimation_window(frame, date, sample["window_size"])
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always")
                    fitted = fit_parallel_epoch_window(window["return"].to_numpy(),
                        config=config, device=device, executor=executor, joint_epochs=30)
                    realized = float(frame.loc[frame.Date.eq(pd.Timestamp(date)), "return"].iloc[0])
                    rows = evaluate_window_fit(fitted, realized, config=config, risk_alpha=RISK_ALPHA)
                if [row["model"] for row in rows] != list(model_labels()):
                    raise AssertionError("Incomplete model forecasts")
                for row in rows:
                    row.update(forecast_date=date, estimation_window_start=str(window.Date.iloc[0].date()),
                               estimation_window_end=str(window.Date.iloc[-1].date()))
                    row["AL_joint_loss_eq18_025"] = float(aergarch_al_joint_loss(
                        realized, row["VaR_025"], row["ES_025"], alpha=RISK_ALPHA))
                    row.pop("AL_joint_loss_025", None)
                    if not all(np.isfinite(row[metric]) for metric in LOSS_COLUMNS):
                        raise FloatingPointError("Nonfinite predictive loss")
                metadata["warnings"].extend(dict(date=date, category=w.category.__name__,
                                                 message=str(w.message)) for w in captured)
                for worker in fitted.audit["worker_intervals"]:
                    metadata["warnings"].extend(dict(date=date, model=worker["model"], **w)
                                                 for w in worker["warnings"])

                cp = checkpoint / f"window_{date}.pt"
                with cp.open("xb") as stream:
                    torch.save(dict(models=fitted.checkpoint, config=asdict(config),
                                    normalization=fitted.normalization, forecasts=rows,
                                    audit=fitted.audit), stream)
                timing = dict(fitted.timing, forecast_date=date, total_seconds=time.perf_counter()-began)
                atomic_json(output / "windows" / f"{date}.json", clean(dict(
                    checkpoint=cp.name, checkpoint_sha256=sha256(cp), forecasts=rows,
                    audit=fitted.audit, timing=timing)))
                forecasts.extend(rows)
                timings.append(timing)
                table = pd.DataFrame(forecasts)
                write_csv(table, output / "forecasts.csv")
                write_csv(pd.DataFrame(timings), output / "timing.csv")
                metadata.update(completed_windows=index, last_completed_date=date)
                atomic_json(metadata_path, clean(metadata))
                print(f"{index}/{len(dates)}  {date}  {timing['total_seconds']:.2f}s", flush=True)
        columns = ["forecast_date", "model", "estimation_window_start", "estimation_window_end",
                   "omega", "alpha", "beta", "nu", "rolling_return_mean", "nn_standardization_std",
                   "nn_epochs_completed", "initializer_nn_epoch", "gas_in_sample_mean_NLL"]
        write_csv(table[columns], output / "parameters.csv")
        write_loss_reports(table, output, bootstrap_replications=args.bootstrap_replications,
                           expected_block_length=args.expected_block_length)
        write_period_reports(table, output, args.report_period,
                             bootstrap_replications=args.bootstrap_replications,
                             expected_block_length=args.expected_block_length)
        if sha256(source) != metadata["source_sha256"]:
            raise ValueError("Source data changed during the run")
        metadata.update(status="completed", elapsed_seconds=time.perf_counter()-started,
                        forecasts_sha256=sha256(output / "forecasts.csv"),
                        completed_utc=datetime.now(timezone.utc).isoformat())
    except BaseException:
        metadata.update(status="failed", traceback=traceback.format_exc())
        raise
    finally:
        atomic_json(metadata_path, clean(metadata))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
