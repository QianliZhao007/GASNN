"""Focused protocol tests for the shared in-sample architecture study."""

from __future__ import annotations

import math
import unittest
from unittest import mock

import numpy as np
import torch

from src.insample_architecture import (
    ARCHITECTURE_SPECS,
    ConvergenceTracker,
    InSampleArchitectureConfig,
    TwoStepEarlyStoppingTracker,
    architecture_parameter_count,
    architecture_spec,
    make_warm_started_joint_model,
    nn_parameter_count,
    relative_nll_change,
    select_shared_architecture,
    select_two_step_architecture,
    state_checksum,
    train_one_step_for_fixed_epochs,
    train_one_step_to_convergence,
)
from src.score_nn import NegativeLogDensityDerivativeNN


class ArchitectureCandidateTests(unittest.TestCase):
    def test_exact_candidates_and_actual_parameter_counts(self) -> None:
        expected = (
            ("A1", "1-8-1", (8,), 25),
            ("A2", "1-16-1", (16,), 49),
            ("A3", "1-8-8-1", (8, 8), 97),
            ("A4", "1-16-16-1", (16, 16), 321),
            ("A5", "1-32-32-1", (32, 32), 1_153),
        )
        observed = []
        for spec in ARCHITECTURE_SPECS:
            model = NegativeLogDensityDerivativeNN(spec.network_config)
            observed.append(
                (
                    spec.key,
                    spec.label,
                    spec.hidden_widths,
                    nn_parameter_count(model),
                )
            )
            self.assertFalse(model.config.odd_symmetry)
        self.assertEqual(tuple(observed), expected)

    def test_architecture_resolution_is_exact(self) -> None:
        self.assertEqual(architecture_spec("a1").label, "1-8-1")
        self.assertEqual(architecture_spec("1-32-32-1").key, "A5")
        with self.assertRaises(ValueError):
            architecture_spec("1-32-1")

    def test_count_helper_preserves_torch_rng_state(self) -> None:
        torch.manual_seed(782)
        before = torch.random.get_rng_state().clone()
        self.assertEqual(architecture_parameter_count("A4"), 321)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_fixed_protocol_defaults_have_no_minimum_epoch(self) -> None:
        config = InSampleArchitectureConfig()
        self.assertEqual(config.two_step_max_epochs, 1_000)
        self.assertEqual(config.two_step_validation_every, 10)
        self.assertEqual(config.two_step_patience, 10)
        self.assertEqual(config.two_step_patience_valid_checks, 10)
        self.assertEqual(config.two_step_min_improvement, 1e-4)
        self.assertEqual(config.two_step_relative_min_delta, 1e-4)
        self.assertEqual(config.two_step_nominal_patience_epochs, 100)
        self.assertEqual(config.one_step_max_epochs, 1_000)
        self.assertEqual(config.one_step_validation_every, 10)
        self.assertEqual(config.one_step_patience, 10)
        self.assertEqual(config.one_step_min_improvement, 1e-4)
        self.assertEqual(config.architecture_tie_tolerance, 1e-4)
        self.assertEqual(config.convergence_check_every, 10)
        self.assertEqual(config.convergence_consecutive_checks, 3)
        self.assertEqual(config.convergence_relative_nll_tolerance, 1e-5)
        self.assertFalse(hasattr(config, "minimum_epochs"))
        self.assertFalse(hasattr(config, "min_epochs"))


class TwoStepEarlyStoppingRuleTests(unittest.TestCase):
    def test_tenth_valid_nonimproving_check_triggers_patience(self) -> None:
        tracker = TwoStepEarlyStoppingTracker(
            relative_min_delta=1e-4,
            patience_valid_checks=10,
        )
        initial = tracker.observe(1.0, valid=True)
        self.assertTrue(initial.material_validation_improvement)
        self.assertFalse(initial.early_stopping_triggered)
        for index in range(1, 10):
            observation = tracker.observe(1.0, valid=True)
            self.assertEqual(observation.valid_checks_without_improvement, index)
            self.assertFalse(observation.early_stopping_triggered)
        observation = tracker.observe(1.0, valid=True)
        self.assertEqual(observation.valid_checks_without_improvement, 10)
        self.assertTrue(observation.early_stopping_triggered)

    def test_invalid_checks_do_not_consume_patience_or_move_reference(self) -> None:
        tracker = TwoStepEarlyStoppingTracker(
            relative_min_delta=1e-4,
            patience_valid_checks=2,
        )
        tracker.observe(2.0, valid=True)
        first_miss = tracker.observe(1.9999, valid=True)
        invalid = tracker.observe(math.inf, valid=False)
        self.assertEqual(first_miss.valid_checks_without_improvement, 1)
        self.assertEqual(invalid.valid_checks_without_improvement, 1)
        self.assertEqual(invalid.valid_validation_check_count, 2)
        self.assertEqual(invalid.patience_reference_nll, 2.0)
        self.assertFalse(invalid.early_stopping_triggered)
        self.assertTrue(tracker.observe(2.1, valid=True).early_stopping_triggered)

    def test_cumulative_relative_improvement_resets_reference(self) -> None:
        tracker = TwoStepEarlyStoppingTracker(
            relative_min_delta=1e-4,
            patience_valid_checks=10,
        )
        tracker.observe(1.0, valid=True)
        small = tracker.observe(0.99995, valid=True)
        material = tracker.observe(0.99989, valid=True)
        self.assertFalse(small.material_validation_improvement)
        self.assertEqual(small.valid_checks_without_improvement, 1)
        self.assertTrue(material.material_validation_improvement)
        self.assertEqual(material.valid_checks_without_improvement, 0)
        self.assertEqual(material.patience_reference_nll, 0.99989)

    def test_exact_relative_min_delta_does_not_reset_patience(self) -> None:
        tracker = TwoStepEarlyStoppingTracker(
            relative_min_delta=1e-4,
            patience_valid_checks=1,
        )
        tracker.observe(1.0, valid=True)
        observation = tracker.observe(0.9999, valid=True)
        self.assertAlmostEqual(
            observation.relative_improvement_from_patience_reference,
            1e-4,
        )
        self.assertFalse(observation.material_validation_improvement)
        self.assertTrue(observation.early_stopping_triggered)

    def test_selector_restores_strict_best_below_material_delta(self) -> None:
        nll_by_epoch = {1: 1.0, 2: 0.99995, 3: 1.0002}
        state_by_epoch: dict[int, str] = {}

        def fake_checkpoint(model, *_args, **kwargs):
            epoch = int(kwargs["epoch"])
            state_by_epoch[epoch] = state_checksum(model)
            return {
                "epoch": epoch,
                "validation_raw_density_mean_nll": nll_by_epoch[epoch],
                "density_valid": True,
                "boundary_valid": True,
                "selected_epoch": False,
            }

        config = InSampleArchitectureConfig(
            integration_points=1_001,
            two_step_max_epochs=4,
            one_step_max_epochs=4,
            two_step_validation_every=1,
            one_step_validation_every=1,
            two_step_patience=2,
            one_step_patience=2,
            two_step_min_improvement=1e-4,
        )
        with mock.patch(
            "src.insample_architecture._two_step_checkpoint_record",
            side_effect=fake_checkpoint,
        ):
            result = select_two_step_architecture(
                architecture_spec("A1"),
                [-1.0, -0.2, 0.1, 0.4, 1.2],
                [-0.8, 0.3, 0.9],
                config=config,
                device=torch.device("cpu"),
            )

        self.assertEqual(result.selected_epoch, 2)
        self.assertEqual(result.termination_epoch, 3)
        self.assertEqual(result.termination_reason, "validation_patience")
        self.assertTrue(result.early_stopping_triggered)
        self.assertTrue(result.stopped_early)
        self.assertEqual(result.final_valid_checks_without_improvement, 2)
        self.assertEqual(state_checksum(result.model), state_by_epoch[2])
        self.assertTrue(result.history[1]["strict_best_validation_improvement"])
        self.assertTrue(result.history[-1]["training_terminated"])
        self.assertEqual(result.history[-1]["termination_reason"], "validation_patience")

    def test_selector_reports_maximum_epoch_termination(self) -> None:
        nll_by_epoch = {1: 1.0, 2: 0.9}

        def fake_checkpoint(_model, *_args, **kwargs):
            epoch = int(kwargs["epoch"])
            return {
                "epoch": epoch,
                "validation_raw_density_mean_nll": nll_by_epoch[epoch],
                "density_valid": True,
                "boundary_valid": True,
                "selected_epoch": False,
            }

        config = InSampleArchitectureConfig(
            integration_points=1_001,
            two_step_max_epochs=2,
            one_step_max_epochs=2,
            two_step_validation_every=1,
            one_step_validation_every=1,
            two_step_patience=10,
            one_step_patience=10,
            two_step_min_improvement=1e-4,
        )
        with mock.patch(
            "src.insample_architecture._two_step_checkpoint_record",
            side_effect=fake_checkpoint,
        ):
            result = select_two_step_architecture(
                architecture_spec("A1"),
                [-1.0, -0.2, 0.1, 0.4, 1.2],
                [-0.8, 0.3, 0.9],
                config=config,
                device=torch.device("cpu"),
            )

        self.assertEqual(result.selected_epoch, 2)
        self.assertEqual(result.termination_epoch, 2)
        self.assertEqual(result.termination_reason, "maximum_epochs")
        self.assertFalse(result.early_stopping_triggered)
        self.assertFalse(result.stopped_early)
        self.assertTrue(result.history[-1]["training_terminated"])
        self.assertEqual(result.history[-1]["termination_reason"], "maximum_epochs")

    def test_patience_threshold_at_epoch_cap_is_not_reported_as_early_stop(self) -> None:
        def fake_checkpoint(_model, *_args, **kwargs):
            epoch = int(kwargs["epoch"])
            return {
                "epoch": epoch,
                "validation_raw_density_mean_nll": 1.0,
                "density_valid": True,
                "boundary_valid": True,
                "selected_epoch": False,
            }

        config = InSampleArchitectureConfig(
            integration_points=1_001,
            two_step_max_epochs=2,
            one_step_max_epochs=2,
            two_step_validation_every=1,
            one_step_validation_every=1,
            two_step_patience=1,
            one_step_patience=1,
            two_step_min_improvement=1e-4,
        )
        with mock.patch(
            "src.insample_architecture._two_step_checkpoint_record",
            side_effect=fake_checkpoint,
        ):
            result = select_two_step_architecture(
                architecture_spec("A1"),
                [-1.0, -0.2, 0.1, 0.4, 1.2],
                [-0.8, 0.3, 0.9],
                config=config,
                device=torch.device("cpu"),
            )

        self.assertEqual(result.termination_epoch, 2)
        self.assertEqual(result.termination_reason, "maximum_epochs")
        self.assertFalse(result.early_stopping_triggered)
        self.assertFalse(result.stopped_early)
        self.assertFalse(result.history[-1]["early_stopping_triggered"])


class ConvergenceRuleTests(unittest.TestCase):
    def test_relative_nll_change_uses_unit_denominator_floor(self) -> None:
        self.assertTrue(math.isnan(relative_nll_change(0.5, None)))
        self.assertAlmostEqual(relative_nll_change(0.51, 0.5), 0.01)
        self.assertAlmostEqual(relative_nll_change(11.0, 10.0), 0.1)
        self.assertTrue(math.isinf(relative_nll_change(math.nan, 1.0)))

    def test_three_adjacent_valid_checks_can_stop_at_epoch_30(self) -> None:
        tracker = ConvergenceTracker(
            tolerance=1e-5,
            required_consecutive_checks=3,
        )
        initial = tracker.observe(1.0, valid=True)
        at_10 = tracker.observe(1.0 + 1e-6, valid=True)
        at_20 = tracker.observe(1.0 + 2e-6, valid=True)
        at_30 = tracker.observe(1.0 + 3e-6, valid=True)
        self.assertFalse(initial.convergence_pass)
        self.assertEqual(at_10.consecutive_pass_count, 1)
        self.assertEqual(at_20.consecutive_pass_count, 2)
        self.assertTrue(at_30.convergence_reached)

    def test_invalid_checkpoint_resets_consecutive_passes(self) -> None:
        tracker = ConvergenceTracker(1e-5, 3)
        tracker.observe(1.0, valid=True)
        self.assertTrue(tracker.observe(1.0, valid=True).convergence_pass)
        failed = tracker.observe(1.0, valid=False)
        self.assertFalse(failed.convergence_pass)
        self.assertEqual(failed.consecutive_pass_count, 0)


class FixedHorizonOneStepTests(unittest.TestCase):
    @staticmethod
    def _valid_score_model():
        """Create a deterministic A1 score with valid signed boundary tails."""

        score_model = NegativeLogDensityDerivativeNN(
            architecture_spec("A1").network_config
        )
        linear_layers = [
            module
            for module in score_model.network
            if isinstance(module, torch.nn.Linear)
        ]
        with torch.no_grad():
            for parameter in score_model.parameters():
                parameter.zero_()
            linear_layers[0].weight[0, 0] = 0.1
            linear_layers[-1].weight[0, 0] = 1.0
        return score_model

    def test_fixed_horizon_continues_after_convergence_rule_is_met(self) -> None:
        config = InSampleArchitectureConfig(
            integration_points=1_001,
            two_step_max_epochs=10,
            one_step_max_epochs=10,
            convergence_check_every=1,
            convergence_relative_nll_tolerance=1e6,
            convergence_consecutive_checks=3,
        )
        score_model = self._valid_score_model()
        gas_parameters = {"omega": -0.02, "alpha": 0.1, "beta": 0.9}
        fixed_model, fixed_audit = make_warm_started_joint_model(
            "A1",
            score_model,
            gas_parameters,
            config=config,
            device=torch.device("cpu"),
        )
        stopping_model, stopping_audit = make_warm_started_joint_model(
            "A1",
            score_model,
            gas_parameters,
            config=config,
            device=torch.device("cpu"),
        )
        self.assertTrue(fixed_audit.valid)
        self.assertTrue(stopping_audit.valid)
        returns = np.asarray([-1.0, 0.2, 0.8, -0.4, 1.1, -0.7, 0.3, 0.5])

        stopped = train_one_step_to_convergence(
            stopping_model,
            returns,
            spec=architecture_spec("A1"),
            stage="selection_training",
            config=config,
        )
        fixed = train_one_step_for_fixed_epochs(
            fixed_model,
            returns,
            spec=architecture_spec("A1"),
            stage="final_refit",
            config=config,
            epochs=5,
        )

        self.assertEqual(stopped.final_epoch, 3)
        self.assertTrue(stopped.convergence_reached)
        self.assertEqual(fixed.final_epoch, 5)
        self.assertEqual([row["epoch"] for row in fixed.history], list(range(6)))
        self.assertTrue(any(row["convergence_reached"] for row in fixed.history[:-1]))
        self.assertTrue(fixed.final_record["validity_checks_passed"])
        self.assertNotEqual(state_checksum(stopped.model), state_checksum(fixed.model))

    def test_fixed_horizon_must_fit_within_configured_budget(self) -> None:
        config = InSampleArchitectureConfig(
            integration_points=1_001,
            two_step_max_epochs=10,
            one_step_max_epochs=10,
        )
        model, audit = make_warm_started_joint_model(
            "A1",
            self._valid_score_model(),
            {"omega": -0.02, "alpha": 0.1, "beta": 0.9},
            config=config,
            device=torch.device("cpu"),
        )
        self.assertTrue(audit.valid)
        returns = np.asarray([-1.0, 0.2, 0.8, -0.4])
        for epochs in (0, 11):
            with self.subTest(epochs=epochs), self.assertRaises(ValueError):
                train_one_step_for_fixed_epochs(
                    model,
                    returns,
                    spec=architecture_spec("A1"),
                    stage="final_refit",
                    config=config,
                    epochs=epochs,
                )


class WarmStartTests(unittest.TestCase):
    def test_same_architecture_warm_start_matches_values_shapes_and_gas(self) -> None:
        source = NegativeLogDensityDerivativeNN(
            architecture_spec("A3").network_config
        )
        source_checksum = state_checksum(source)
        joint, audit = make_warm_started_joint_model(
            "A3",
            source,
            {"omega": -0.2, "alpha": 0.1, "beta": 0.95},
            config=InSampleArchitectureConfig(integration_points=1_001),
        )
        self.assertTrue(audit.valid)
        self.assertEqual(audit.source_checksum, source_checksum)
        self.assertEqual(audit.source_checksum, audit.joint_checksum)
        self.assertEqual(audit.maximum_score_absolute_difference, 0.0)
        self.assertLessEqual(audit.maximum_gas_absolute_difference, 1e-12)
        self.assertEqual(joint.score_model.config, source.config)
        self.assertEqual(next(joint.parameters()).dtype, torch.float64)

    def test_cross_architecture_warm_start_is_rejected(self) -> None:
        source = NegativeLogDensityDerivativeNN(
            architecture_spec("A1").network_config
        )
        with self.assertRaises(ValueError):
            make_warm_started_joint_model(
                "A2",
                source,
                {"omega": -0.2, "alpha": 0.1, "beta": 0.95},
                config=InSampleArchitectureConfig(integration_points=1_001),
            )


class SharedSelectionTests(unittest.TestCase):
    @staticmethod
    def rows() -> list[dict[str, float | int | str]]:
        return [
            {
                "architecture": spec.key,
                "nn_parameter_count": architecture_parameter_count(spec),
                "two_step_validation_mean_nll": 1.0 + 0.1 * spec.order,
                "one_step_validation_mean_nll": 1.0 + 0.1 * spec.order,
            }
            for spec in ARCHITECTURE_SPECS
        ]

    def test_shared_tie_uses_parameter_count_then_depth_then_order(self) -> None:
        rows = self.rows()
        rows[0]["two_step_validation_mean_nll"] = 1.0
        rows[0]["one_step_validation_mean_nll"] = 1.0
        rows[1]["two_step_validation_mean_nll"] = 0.9999995
        rows[1]["one_step_validation_mean_nll"] = 0.9999995
        selection = select_shared_architecture(rows, tie_tolerance=1e-6)
        self.assertEqual(selection.selected_spec.key, "A1")
        self.assertEqual(selection.best_two_step_spec.key, "A2")
        self.assertEqual(selection.best_one_step_spec.key, "A2")
        self.assertEqual(selection.tied_architectures, ("1-8-1", "1-16-1"))
        selected_rows = [
            row for row in selection.rows if row["selected_shared_architecture"]
        ]
        self.assertEqual(len(selected_rows), 1)
        self.assertEqual(selected_rows[0]["architecture"], "1-8-1")

    def test_requires_each_exact_candidate_once(self) -> None:
        with self.assertRaises(ValueError):
            select_shared_architecture(self.rows()[:-1])

    def test_rejects_reported_parameter_count_mismatch(self) -> None:
        rows = self.rows()
        rows[2]["nn_parameter_count"] = 90
        with self.assertRaises(ValueError):
            select_shared_architecture(rows)


if __name__ == "__main__":
    unittest.main()
