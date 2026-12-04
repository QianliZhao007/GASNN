"""Lightweight correctness tests for the GAS-NN simulation study.

These tests deliberately avoid model fitting.  They cover simulation truth,
the shared parametric density convention, protocol invariants, deterministic
latent-path metrics, and the custom joint-likelihood adjoint on a tiny path.
"""

from __future__ import annotations

import copy
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.gas import GasModel
from src.gas_simulation import (
    DGP_ORDER,
    SimulationConfig,
    latent_recovery_metrics,
    run_simulation_study,
    simulate_gas_dgp,
    true_density_score,
    true_log_density,
)
from src.joint_gas_nn import JointGasNN, JointGasNNConfig
from src.score_nn import NegativeLogDensityDerivativeNN, ScoreNetworkConfig


class GasDgpSimulationTests(unittest.TestCase):
    """Check retained truth against the canonical log-variance recursion."""

    @staticmethod
    def _assert_path_arrays_equal(left: object, right: object) -> None:
        for field_name in (
            "time_index",
            "returns",
            "innovations",
            "density_scores",
            "gas_scores",
            "log_variance",
            "conditional_variance",
            "conditional_volatility",
        ):
            np.testing.assert_array_equal(
                getattr(left, field_name),
                getattr(right, field_name),
                err_msg=field_name,
            )

    def test_counts_and_canonical_equations_for_both_dgps(self) -> None:
        omega = -0.02
        alpha = 0.12
        beta = 0.80
        nu = 7.0
        sample_size = 19

        for dgp in DGP_ORDER:
            with self.subTest(dgp=dgp):
                path = simulate_gas_dgp(
                    dgp,
                    seed=42,
                    omega=omega,
                    alpha=alpha,
                    beta=beta,
                    nu=nu,
                    burn_in=11,
                    sample_size=sample_size,
                )

                self.assertEqual(path.dgp, dgp)
                self.assertEqual(path.seed, 42)
                self.assertEqual(path.burn_in, 11)
                np.testing.assert_array_equal(
                    path.time_index,
                    np.arange(1, sample_size + 1, dtype=np.int64),
                )
                for values in (
                    path.returns,
                    path.innovations,
                    path.density_scores,
                    path.gas_scores,
                    path.log_variance,
                    path.conditional_variance,
                    path.conditional_volatility,
                ):
                    self.assertEqual(values.shape, (sample_size,))
                    self.assertTrue(np.all(np.isfinite(values)))

                expected_psi = true_density_score(path.innovations, dgp, nu=nu)
                expected_scores = 0.5 * (
                    path.innovations * expected_psi - 1.0
                )
                np.testing.assert_allclose(
                    path.density_scores, expected_psi, rtol=0.0, atol=0.0
                )
                np.testing.assert_allclose(
                    path.gas_scores, expected_scores, rtol=0.0, atol=0.0
                )
                np.testing.assert_allclose(
                    path.conditional_variance,
                    np.exp(path.log_variance),
                    rtol=2e-15,
                    atol=0.0,
                )
                np.testing.assert_allclose(
                    path.conditional_volatility,
                    np.sqrt(path.conditional_variance),
                    rtol=0.0,
                    atol=0.0,
                )
                np.testing.assert_allclose(
                    path.returns,
                    path.conditional_volatility * path.innovations,
                    rtol=2e-15,
                    atol=0.0,
                )
                np.testing.assert_allclose(
                    path.log_variance[1:],
                    omega
                    + alpha * path.gas_scores[:-1]
                    + beta * path.log_variance[:-1],
                    rtol=2e-15,
                    atol=2e-15,
                )
                self.assertTrue(np.all(path.conditional_variance > 0.0))

    def test_burn_in_is_discarded_after_evolving_the_same_full_path(self) -> None:
        burn_in = 9
        retained_size = 13
        common = {
            "dgp": "student_t",
            "seed": 981,
            "omega": 0.01,
            "alpha": 0.15,
            "beta": 0.91,
            "nu": 8.0,
        }
        full_path = simulate_gas_dgp(
            **common,
            burn_in=0,
            sample_size=burn_in + retained_size,
        )
        retained_path = simulate_gas_dgp(
            **common,
            burn_in=burn_in,
            sample_size=retained_size,
        )

        for field_name in (
            "returns",
            "innovations",
            "density_scores",
            "gas_scores",
            "log_variance",
            "conditional_variance",
            "conditional_volatility",
        ):
            np.testing.assert_array_equal(
                getattr(retained_path, field_name),
                getattr(full_path, field_name)[burn_in:],
                err_msg=field_name,
            )
        np.testing.assert_array_equal(
            retained_path.time_index,
            np.arange(1, retained_size + 1, dtype=np.int64),
        )

    def test_simulation_is_exactly_reproducible_for_a_fixed_seed(self) -> None:
        for dgp in DGP_ORDER:
            with self.subTest(dgp=dgp):
                first = simulate_gas_dgp(
                    dgp, seed=20260903, burn_in=5, sample_size=17
                )
                second = simulate_gas_dgp(
                    dgp, seed=20260903, burn_in=5, sample_size=17
                )
                self._assert_path_arrays_equal(first, second)

                different_seed = simulate_gas_dgp(
                    dgp, seed=20260904, burn_in=5, sample_size=17
                )
                self.assertFalse(
                    np.array_equal(first.innovations, different_seed.innovations)
                )


class ParametricTruthAgreementTests(unittest.TestCase):
    def test_standardized_student_t_truth_matches_gas_model(self) -> None:
        nu = 7.0
        z_values = np.asarray([-5.0, -1.25, 0.0, 0.4, 2.75], dtype=np.float64)
        psi = true_density_score(z_values, "student_t", nu=nu)
        log_density = true_log_density(z_values, "student_t", nu=nu)
        gas_model = GasModel("student_t")
        parameters = {
            "omega": 0.0,
            "alpha": 0.2,
            "beta": 0.98,
            "degrees_of_freedom": nu,
        }

        for index, z_value in enumerate(z_values):
            with self.subTest(z=float(z_value)):
                gas_score, gas_logpdf = gas_model._score_and_logpdf(
                    float(z_value), parameters
                )
                expected_gas_score = 0.5 * (z_value * psi[index] - 1.0)
                self.assertAlmostEqual(gas_score, expected_gas_score, places=14)
                self.assertAlmostEqual(gas_logpdf, log_density[index], places=14)

        expected_psi = (nu + 1.0) * z_values / (
            nu - 2.0 + np.square(z_values)
        )
        np.testing.assert_allclose(psi, expected_psi, rtol=2e-15, atol=0.0)


class LatentRecoveryMetricTests(unittest.TestCase):
    def test_identical_nonconstant_paths_have_exact_recovery(self) -> None:
        truth = np.asarray([1.0, 4.0, 9.0], dtype=np.float64)
        metrics = latent_recovery_metrics(truth.copy(), truth)

        self.assertEqual(metrics["volatility_rmse"], 0.0)
        self.assertEqual(metrics["volatility_mae"], 0.0)
        self.assertAlmostEqual(metrics["volatility_correlation"], 1.0)
        self.assertEqual(metrics["variance_rmse"], 0.0)
        self.assertEqual(metrics["variance_mae"], 0.0)
        self.assertAlmostEqual(metrics["variance_correlation"], 1.0)
        self.assertAlmostEqual(
            metrics["variance_qlike"],
            float(np.mean(np.log(truth) + 1.0)),
            places=15,
        )

    def test_constant_multiplicative_error_has_known_metrics(self) -> None:
        estimated = np.full(4, 4.0, dtype=np.float64)
        truth = np.ones(4, dtype=np.float64)
        metrics = latent_recovery_metrics(estimated, truth)

        self.assertEqual(metrics["volatility_rmse"], 1.0)
        self.assertEqual(metrics["volatility_mae"], 1.0)
        self.assertTrue(math.isnan(metrics["volatility_correlation"]))
        self.assertEqual(metrics["variance_rmse"], 3.0)
        self.assertEqual(metrics["variance_mae"], 3.0)
        self.assertTrue(math.isnan(metrics["variance_correlation"]))
        self.assertAlmostEqual(
            metrics["variance_qlike"], math.log(4.0) + 0.25, places=15
        )

    def test_invalid_latent_paths_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            latent_recovery_metrics(
                np.asarray([1.0, 2.0]), np.asarray([1.0])
            )
        with self.assertRaises(ValueError):
            latent_recovery_metrics(
                np.asarray([1.0, 0.0]), np.asarray([1.0, 2.0])
            )


class SimulationConfigTests(unittest.TestCase):
    def test_default_protocol_counts_and_stopping_rule_are_consistent(self) -> None:
        config = SimulationConfig()

        self.assertEqual(config.selection_training_size, 4_013)
        self.assertEqual(config.validation_size, 1_259)
        self.assertEqual(config.final_fit_size, 5_272)
        self.assertEqual(config.test_size, 1_357)
        self.assertEqual(config.sample_size, 6_629)
        self.assertEqual(
            config.selection_training_size + config.validation_size,
            config.final_fit_size,
        )
        self.assertEqual(
            config.final_fit_size + config.test_size, config.sample_size
        )
        self.assertEqual(config.fixed_one_step_epochs, 50)
        self.assertEqual(config.boundary_threshold, 0.01)
        self.assertGreaterEqual(
            config.converged_min_epochs, config.fixed_one_step_epochs
        )
        self.assertEqual(
            config.fixed_one_step_epochs % config.convergence_check_every, 0
        )
        self.assertFalse(config.estimate_mean)
        self.assertEqual(
            config.omega_true / (1.0 - config.beta_true), 0.0
        )

    def test_protocol_invariant_violations_are_rejected(self) -> None:
        valid = SimulationConfig()
        invalid_overrides = (
            {"selection_training_size": 4_012},
            {"test_size": 1_356},
            {"fixed_one_step_epochs": 49},
            {"converged_min_epochs": 49},
            {"converged_max_epochs": 495},
            {"convergence_check_every": 20},
            {"integration_points": 1_000},
            {"odd_symmetry": True},
            {"dgps": ("normal", "normal")},
        )

        for overrides in invalid_overrides:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    replace(valid, **overrides)


class SimulationDirectoryTests(unittest.TestCase):
    def test_rejects_overlapping_artifact_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "directories must be separate"):
                run_simulation_study(
                    SimulationConfig(device="cpu"),
                    repository_root=root,
                    output_dir=root / "results",
                    checkpoint_dir=root / "results" / "checkpoints",
                    figure_dir=root / "figures",
                )

    def test_fresh_run_refuses_to_overwrite_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint_dir = root / "checkpoints"
            checkpoint_dir.mkdir()
            artifact = checkpoint_dir / "existing.txt"
            artifact.write_text("existing artifact", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                run_simulation_study(
                    SimulationConfig(device="cpu"),
                    repository_root=root,
                    output_dir=root / "results",
                    checkpoint_dir=checkpoint_dir,
                    figure_dir=root / "figures",
                )
            self.assertEqual(artifact.read_text(encoding="utf-8"), "existing artifact")
            self.assertFalse((root / "results").exists())


class JointGasAdjointTests(unittest.TestCase):
    @staticmethod
    def _make_model() -> JointGasNN:
        score_model = NegativeLogDensityDerivativeNN(
            ScoreNetworkConfig(
                hidden_size=3,
                hidden_layers=1,
                odd_symmetry=False,
            )
        ).to(dtype=torch.float64)
        linear_layers = [
            module
            for module in score_model.network
            if isinstance(module, torch.nn.Linear)
        ]
        with torch.no_grad():
            linear_layers[0].weight.copy_(
                torch.tensor([[0.7], [-0.4], [0.2]], dtype=torch.float64)
            )
            linear_layers[0].bias.copy_(
                torch.tensor([0.1, -0.2, 0.05], dtype=torch.float64)
            )
            linear_layers[1].weight.copy_(
                torch.tensor([[0.9, -0.5, 0.4]], dtype=torch.float64)
            )
            linear_layers[1].bias.fill_(0.02)

        return JointGasNN(
            score_model,
            initial_gas_parameters={
                "omega": 0.01,
                "alpha": 0.15,
                "beta": 0.93,
            },
            config=JointGasNNConfig(
                boundary=5.0,
                integration_points=1_001,
                boundary_threshold=0.1,
                boundary_penalty_weight=0.1,
            ),
        ).to(dtype=torch.float64)

    def test_custom_adjoint_matches_reference_autograd(self) -> None:
        reference_model = self._make_model()
        adjoint_model = copy.deepcopy(reference_model)
        returns = torch.tensor(
            [0.2, -0.7, 1.1, -0.3, 0.6], dtype=torch.float64
        )
        initial_variance = 1.2

        reference_evaluation = reference_model.evaluate(
            returns, initial_variance=initial_variance
        )
        self.assertFalse(bool(reference_evaluation.variance_bound_hits.any()))
        self.assertEqual(
            int(reference_evaluation.density.tail_safeguard_hit_count), 0
        )
        self.assertEqual(
            int(reference_evaluation.density.raw_variance_safeguard_hit_count),
            0,
        )
        reference_loss = reference_evaluation.data_total_nll
        reference_loss.backward()

        adjoint_loss = adjoint_model.likelihood_totals(
            returns, initial_variance=initial_variance
        ).data_total_nll
        adjoint_loss.backward()

        torch.testing.assert_close(
            adjoint_loss.detach(),
            reference_loss.detach(),
            rtol=1e-12,
            atol=1e-12,
        )
        reference_parameters = dict(reference_model.named_parameters())
        adjoint_parameters = dict(adjoint_model.named_parameters())
        self.assertEqual(reference_parameters.keys(), adjoint_parameters.keys())
        for name in reference_parameters:
            with self.subTest(parameter=name):
                reference_gradient = reference_parameters[name].grad
                adjoint_gradient = adjoint_parameters[name].grad
                self.assertIsNotNone(reference_gradient)
                self.assertIsNotNone(adjoint_gradient)
                torch.testing.assert_close(
                    adjoint_gradient,
                    reference_gradient,
                    rtol=1e-9,
                    atol=1e-10,
                )


if __name__ == "__main__":
    unittest.main()
