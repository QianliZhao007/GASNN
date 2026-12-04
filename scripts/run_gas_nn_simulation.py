#!/usr/bin/env python3
"""Run Monte Carlo simulations for GAS-NN models."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.gas_simulation import SimulationConfig, run_simulation_study  # noqa: E402


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=5)
    parser.add_argument(
        "--dgp",
        choices=("both", "normal", "student_t"),
        default="both",
    )
    parser.add_argument(
        "--fitting-mode",
        choices=("strict", "frozen-protocol"),
        default="frozen-protocol",
    )
    parser.add_argument("--base-simulation-seed", type=int, default=20_260_903)
    parser.add_argument("--pilot-seed-offset", type=int, default=1_000_000)
    parser.add_argument("--nn-seed", type=int, default=1234)

    parser.add_argument("--omega-true", type=float, default=0.0)
    parser.add_argument("--alpha-true", type=float, default=0.20)
    parser.add_argument("--beta-true", type=float, default=0.98)
    parser.add_argument("--nu-true", type=float, default=7.0)
    parser.add_argument("--burn-in", type=int, default=2_000)
    parser.add_argument("--sample-size", type=int, default=6_629)
    parser.add_argument("--selection-training-size", type=int, default=4_013)
    parser.add_argument("--validation-size", type=int, default=1_259)
    parser.add_argument("--final-fit-size", type=int, default=5_272)
    parser.add_argument("--test-size", type=int, default=1_357)
    parser.add_argument(
        "--estimate-mean",
        action="store_true",
        help="Estimate a fixed conditional mean from the fitting sample.",
    )

    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--boundary", type=float, default=40.0)
    parser.add_argument("--boundary-threshold", type=float, default=0.01)
    parser.add_argument("--boundary-penalty-weight", type=float, default=0.1)
    parser.add_argument("--integration-points", type=int, default=40_001)
    parser.add_argument("--two-step-selection-max-epochs", type=int, default=1_000)
    parser.add_argument("--joint-selection-max-epochs", type=int, default=500)
    parser.add_argument("--validation-every", type=int, default=10)
    parser.add_argument("--converged-min-epochs", type=int, default=50)
    parser.add_argument("--converged-max-epochs", type=int, default=500)
    parser.add_argument("--convergence-check-every", type=int, default=10)
    parser.add_argument(
        "--convergence-relative-nll-tolerance", type=float, default=1e-5
    )
    parser.add_argument("--convergence-consecutive-checks", type=int, default=3)

    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--joint-dtype", choices=("float32", "float64"), default="float64"
    )
    parser.add_argument("--gas-number-of-starts", type=int, default=3)
    parser.add_argument("--gas-maxiter", type=int, default=1_000)
    parser.add_argument("--gas-ftol", type=float, default=1e-10)
    parser.add_argument("--gas-gtol", type=float, default=1e-6)
    parser.add_argument("--gas-maxls", type=int, default=40)
    parser.add_argument("--variance-floor", type=float, default=1e-8)
    parser.add_argument("--variance-ceiling", type=float, default=1e8)
    parser.add_argument("--tail-rate-floor", type=float, default=1e-8)
    parser.add_argument("--raw-variance-floor", type=float, default=1e-12)
    parser.add_argument("--score-grid-min", type=float, default=-6.0)
    parser.add_argument("--score-grid-max", type=float, default=6.0)
    parser.add_argument("--score-grid-points", type=int, default=1_201)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY_ROOT / "outputs" / "simulation_gas_nn",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=REPOSITORY_ROOT / "checkpoints" / "simulation_gas_nn",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=REPOSITORY_ROOT / "figures" / "simulation_gas_nn",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed replications and allow increasing R.",
    )
    args = parser.parse_args()

    if args.replications < 1:
        parser.error("--replications must be positive")
    for name in (
        "omega_true",
        "alpha_true",
        "beta_true",
        "nu_true",
        "learning_rate",
        "weight_decay",
        "boundary",
        "boundary_threshold",
        "boundary_penalty_weight",
        "variance_floor",
        "variance_ceiling",
        "tail_rate_floor",
        "raw_variance_floor",
    ):
        if not math.isfinite(float(getattr(args, name))):
            parser.error(f"--{name.replace('_', '-')} must be finite")
    return args


def configuration_from_arguments(args: argparse.Namespace) -> SimulationConfig:
    dgps = ("normal", "student_t") if args.dgp == "both" else (args.dgp,)
    return SimulationConfig(
        replications=args.replications,
        dgps=dgps,
        fitting_mode=args.fitting_mode.replace("-", "_"),
        base_simulation_seed=args.base_simulation_seed,
        pilot_seed_offset=args.pilot_seed_offset,
        nn_seed=args.nn_seed,
        omega_true=args.omega_true,
        alpha_true=args.alpha_true,
        beta_true=args.beta_true,
        nu_true=args.nu_true,
        burn_in=args.burn_in,
        sample_size=args.sample_size,
        selection_training_size=args.selection_training_size,
        validation_size=args.validation_size,
        final_fit_size=args.final_fit_size,
        test_size=args.test_size,
        estimate_mean=args.estimate_mean,
        hidden_size=args.hidden_size,
        hidden_layers=args.hidden_layers,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        boundary=args.boundary,
        boundary_threshold=args.boundary_threshold,
        boundary_penalty_weight=args.boundary_penalty_weight,
        integration_points=args.integration_points,
        two_step_selection_max_epochs=args.two_step_selection_max_epochs,
        joint_selection_max_epochs=args.joint_selection_max_epochs,
        validation_every=args.validation_every,
        converged_min_epochs=args.converged_min_epochs,
        converged_max_epochs=args.converged_max_epochs,
        convergence_check_every=args.convergence_check_every,
        convergence_relative_nll_tolerance=(
            args.convergence_relative_nll_tolerance
        ),
        convergence_consecutive_checks=args.convergence_consecutive_checks,
        device=args.device,
        joint_dtype=args.joint_dtype,
        gas_number_of_starts=args.gas_number_of_starts,
        gas_options={
            "maxiter": args.gas_maxiter,
            "ftol": args.gas_ftol,
            "gtol": args.gas_gtol,
            "maxls": args.gas_maxls,
        },
        variance_floor=args.variance_floor,
        variance_ceiling=args.variance_ceiling,
        tail_rate_floor=args.tail_rate_floor,
        raw_variance_floor=args.raw_variance_floor,
        score_grid_min=args.score_grid_min,
        score_grid_max=args.score_grid_max,
        score_grid_points=args.score_grid_points,
    )


def main() -> None:
    args = parse_arguments()
    config = configuration_from_arguments(args)
    payload = run_simulation_study(
        config,
        repository_root=REPOSITORY_ROOT,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        figure_dir=args.figure_dir,
        resume=args.resume,
    )
    aggregation = payload["aggregation"]
    print("\nSimulation complete.")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(
        "Completed DGP replications: "
        f"{aggregation['completed_replication_count']}"
    )
    print(f"Five-model result rows: {aggregation['result_row_count']}")
    print(
        "Model-timer compute total (shared one-step trajectory adjusted): "
        f"{aggregation['actual_compute_runtime_seconds_from_model_timers']:.1f}s"
    )
    print("Frozen protocols:")
    print(json.dumps(payload.get("frozen_protocols", {}), indent=2))


if __name__ == "__main__":
    main()
