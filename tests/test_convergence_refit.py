"""Focused v3 tests: separation, trajectory preservation, stopping and provenance."""

import copy
import inspect
import json
import math
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from src import convergence_refit as refit
from src.insample_architecture import InSampleArchitectureConfig, architecture_spec, make_warm_started_joint_model, state_checksum
from src.score_nn import NegativeLogDensityDerivativeNN
from src.refit_stopping import (
    TrainingCheckpoint, PlateauMonitor, replay, select_rule, relative_change,
    freeze_protocol, load_protocol, PROTOCOL_VERSION,
)


def point(epoch, data=1., objective=None, valid=True):
    return TrainingCheckpoint(epoch, data, data if objective is None else objective, valid, str(epoch))


def valid_joint(config):
    score = NegativeLogDensityDerivativeNN(architecture_spec("A1").network_config).double()
    layers = [m for m in score.network if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for p in score.parameters():
            p.zero_()
        layers[0].weight[0, 0] = .1
        layers[-1].weight[0, 0] = 1.
    joint, _ = make_warm_started_joint_model("A1", score, dict(omega=-.01, alpha=.15, beta=.97), config=config)
    return joint


class PlateauTests(unittest.TestCase):
    def test_negative_values_and_strict_threshold(self):
        self.assertEqual(relative_change(-2.5, -2), .25)
        m = replay([point(0, 0), point(10, .125), point(20, .25), point(30, .375)], .125)
        self.assertIsNone(m.stop_epoch)

    def test_epoch_zero_earliest_30_and_three_comparisons(self):
        m = replay([point(e) for e in range(0, 31, 10)], 1e-3)
        self.assertEqual(m.stop_epoch, 30)
        self.assertEqual(m.returned.epoch, 0)
        self.assertEqual([r["streak"] for r in m.history], [0, 1, 2, 3])

    def test_first_valid_at_30_stops_at_60(self):
        m = replay([point(e, valid=e >= 30) for e in range(0, 61, 10)], 1e-3)
        self.assertEqual(m.stop_epoch, 60)

    def test_missing_checkpoint_and_invalid_checkpoint_reset(self):
        for history in ([point(0), point(10), point(30), point(40), point(50), point(60)],
                        [point(0), point(10), point(20, valid=False), point(30), point(40), point(50), point(60)]):
            self.assertEqual(replay(history, 1e-3).stop_epoch, 60)

    def test_data_and_objective_both_required(self):
        m = replay([point(e, 1., e) for e in range(0, 41, 10)], 1e-3)
        self.assertTrue(m.history[-1]["data_only_pass"])
        self.assertFalse(m.history[-1]["objective_only_pass"])
        self.assertIsNone(m.stop_epoch)

    def test_invalid_nonfinite_values_cannot_pass(self):
        m = replay([point(0), point(10, math.nan), point(20), point(30), point(40)], 1e-3)
        self.assertIsNone(m.stop_epoch)

    def test_frozen_prefix_return_and_exact_tie(self):
        history = [point(0), point(10, .9999), point(20, .9999), point(30, 1.), point(40, -5)]
        m = replay(history, 1e-3)
        self.assertEqual(m.stop_epoch, 30)
        self.assertEqual(m.returned.epoch, 10)
        self.assertEqual(m.result()["returned_epoch"], 10)
        self.assertEqual(m.result()["observed_updates_after_stop"], 10)

    def test_online_replay_identical(self):
        history = [point(e, 1 - .00001 * e) for e in range(0, 101, 10)]
        online = PlateauMonitor(1e-3)
        for p in history:
            online.observe(p)
            if online.stop_epoch:
                break
        offline = replay(history, 1e-3)
        self.assertEqual(online.stop_epoch, offline.stop_epoch)
        self.assertEqual(online.returned, offline.returned)

    def test_censoring_not_final_row_convergence(self):
        result = replay([point(0), point(10), point(20)], 1e-3).result()
        self.assertEqual(result["status"], "not_reached_within_observed_history")
        self.assertIsNone(result["stop_epoch"])
        self.assertIsNone(result["returned_epoch"])

    def test_validation_fields_cannot_change_training_stopping(self):
        rows = [dict(epoch=e, data_loss=1., effective_objective=1., training_rule_valid=True, checksum=str(e),
                     validation_valid=False, training_gas_valid=False) for e in range(0, 31, 10)]
        before = replay([refit.training_point(r) for r in rows], 1e-3).result()
        for r in rows:
            r.update(validation_valid=True, validation_predictive_mean_nll=-1000, training_gas_valid=True)
        self.assertEqual(before, replay([refit.training_point(r) for r in rows], 1e-3).result())

    def test_unscheduled_or_nonchronological_rejected(self):
        with self.assertRaises(ValueError):
            replay([point(1)], 1e-3)
        with self.assertRaises(ValueError):
            replay([point(10), point(0)], 1e-3)


class SelectionTests(unittest.TestCase):
    def row(self, epoch, nll, epsilon=.001, valid=True, **kw):
        return dict(stop_epoch=epoch, returned_validation_nll=nll, epsilon=epsilon,
                    numerically_valid=valid, **kw)

    def test_four_quality_tiers_and_speed_precedence(self):
        rows = [self.row(180, 1.), self.row(150, 1.0005)]
        selected, _ = select_rule(rows, 1.)
        self.assertEqual(selected["quality_tier"], 2)
        self.assertEqual(selected["stop_epoch"], 150)
        rows.append(self.row(140, 1.00005))
        self.assertEqual(select_rule(rows, 1.)[0]["quality_tier"], 1)
        self.assertEqual(select_rule(rows[:1], 1.)[0]["quality_tier"], 3)
        self.assertEqual(select_rule([self.row(160, 1.0005)], 1.)[0]["quality_tier"], 4)

    def test_deterministic_ties(self):
        rows = [self.row(40, 1., .001), self.row(30, 1.00002, .001),
                self.row(30, 1., .001), self.row(30, 1., .0001)]
        selected, _ = select_rule(rows, 1.)
        self.assertEqual(selected["candidate_order"], 3)

    def test_no_qualifying_rule_and_non_deployable_diagnostic(self):
        rows = [self.row(None, 1.), self.row(30, 1.1), self.row(30, 1., valid=False),
                self.row(30, 1., deployment_eligible=False)]
        self.assertIsNone(select_rule(rows, 1.)[0])


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.config = InSampleArchitectureConfig(integration_points=1001)
        self.model = valid_joint(self.config)
        self.returns = np.random.default_rng(3).normal(size=70)

    def test_frozen_filter_matches_canonical_torch_paths_and_terminal(self):
        density = refit.prepare_joint_density(self.model, self.config)
        initial = float(np.mean(self.returns ** 2))
        path = refit.frozen_filter(self.returns, density, self.model.constrained_parameters_as_floats(),
            initial_log_variance=math.log(initial), config=self.config)
        with torch.no_grad():
            canonical = self.model.evaluate(torch.tensor(self.returns), initial_variance=initial)
        for attr in ("log_variance", "conditional_variance", "standardized_residuals", "scores", "loglikelihood_contributions"):
            np.testing.assert_allclose(getattr(path, attr), getattr(canonical, attr).numpy(), rtol=2e-12, atol=2e-12)
        p = self.model.constrained_parameters_as_floats()
        terminal = p["omega"] + p["alpha"] * float(canonical.scores[-1]) + p["beta"] * float(canonical.log_variance[-1])
        self.assertAlmostEqual(path.terminal_next_log_variance, terminal, places=12)

    def test_training_continuation_equals_single_path(self):
        density = refit.prepare_joint_density(self.model, self.config)
        p = self.model.constrained_parameters_as_floats()
        first = refit.frozen_filter(self.returns[:40], density, p, initial_log_variance=0., config=self.config)
        later = refit.frozen_filter(self.returns[40:], density, p, initial_log_variance=first.terminal_next_log_variance, config=self.config)
        combined = refit.frozen_filter(self.returns, density, p, initial_log_variance=0., config=self.config)
        np.testing.assert_array_equal(np.concatenate((first.log_variance, later.log_variance)), combined.log_variance)

    def test_objective_accounting_and_diagnostic_purity(self):
        for p in self.model.parameters():
            p.grad = torch.ones_like(p)
        grads = [p.grad.clone() for p in self.model.parameters()]
        rng, checksum = torch.get_rng_state().clone(), state_checksum(self.model)
        row, _, _ = refit.joint_checkpoint(self.model, self.returns, 0, self.config, refit.TimingLedger())
        l2 = .5 * self.config.nn_weight_decay * sum(float(p.detach().square().sum()) for p in self.model.score_model.parameters())
        self.assertAlmostEqual(row["nn_l2_penalty"], l2, places=14)
        self.assertAlmostEqual(row["effective_objective"], row["data_loss"] + row["weighted_boundary_penalty"] + l2)
        self.assertEqual(checksum, state_checksum(self.model))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for old, p in zip(grads, self.model.parameters()):
            self.assertTrue(torch.equal(old, p.grad))

    def test_diagnostics_preserve_score_updates_rng_and_optimizer(self):
        a = refit.TrainingSession("A1", self.returns, config=self.config, device=torch.device("cpu"))
        for _ in range(40):
            a.update()
        rng = torch.get_rng_state().clone()
        b = refit.TrainingSession("A1", self.returns, config=self.config, device=torch.device("cpu"))
        list(b.advance_to(40))
        self.assertEqual(state_checksum(a.model), state_checksum(b.model))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for key, state in a.optimizer.state_dict()["state"].items():
            for name, value in state.items():
                self.assertTrue(torch.equal(value, b.optimizer.state_dict()["state"][key][name]))

    def test_one_step_diagnostics_preserve_updates_and_fresh_adam(self):
        a = refit.TrainingSession("A1", self.returns, config=self.config, device=torch.device("cpu"), joint_model=copy.deepcopy(self.model))
        b = refit.TrainingSession("A1", self.returns, config=self.config, device=torch.device("cpu"), joint_model=copy.deepcopy(self.model))
        self.assertEqual(len(a.optimizer.state), 0)
        for _ in range(10):
            a.update()
        list(b.advance_to(10))
        self.assertEqual(state_checksum(a.model), state_checksum(b.model))

    def test_terminal_bound_is_training_invalid(self):
        density = refit.prepare_joint_density(self.model, self.config)
        path = refit.frozen_filter(np.array([.2]), density, dict(omega=100., alpha=.1, beta=.8),
                                  initial_log_variance=0., config=self.config)
        self.assertFalse(path.variance_bound_hits.any())
        self.assertTrue(path.terminal_next_variance_bound_hit)
        self.assertFalse(path.valid)


class PolicyAndProtocolTests(unittest.TestCase):
    def policy(self):
        return dict(status="validated", protocol_version=PROTOCOL_VERSION,
                    one_step_policy=dict(epsilon=1e-3))

    def test_immutable_protocol_hash_and_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "protocol.json"
            digest = freeze_protocol(path, self.policy())
            self.assertEqual(load_protocol(path, digest), self.policy())
            with self.assertRaises(FileExistsError):
                freeze_protocol(path, self.policy())
            with self.assertRaises(ValueError):
                load_protocol(path, "wrong")
            with self.assertRaises(ValueError):
                freeze_protocol(Path(d) / "invalid.json", dict(status="no_validated_cheap_one_step_rule"))

    def test_no_validation_or_future_arrays_in_active_interfaces(self):
        for function in (PlateauMonitor.observe, refit.TrainingSession, refit.run_training_policy, refit.fit_window):
            parameters = inspect.signature(function).parameters
            self.assertFalse(any("validation" in name or "future" in name for name in parameters))

    def test_training_point_never_uses_validation_validity_or_gas_success(self):
        # Two-step deployable validity is independent of a costly intermediate fit.
        row = dict(epoch=30, data_loss=-.2, effective_objective=-.19,
                   training_rule_valid=True, checksum="same", gas_optimizer_success=False,
                   validation_valid=False, training_gas_valid=False)
        self.assertTrue(refit.training_point(row).eligible)
        self.assertFalse(refit.training_point(row, gas_nll=True).eligible)

    def test_budget_exhaustion_no_valid_checkpoint_and_fatal_distinct(self):
        config = InSampleArchitectureConfig()
        def session():
            return refit.TrainingSession("A1", np.array([-.2, .3, -.4, .8]), config=config, device=torch.device("cpu"), joint_model=valid_joint(config))
        s = session()
        summary = refit.run_training_policy(s, epsilon=1e-20, maximum_epochs=10)
        self.assertEqual(summary["stop_reason"], "max_epochs_reached")
        self.assertFalse(summary["convergence_reached"])
        self.assertFalse(summary["speed_target_met"])
        self.assertIsNotNone(summary["returned_epoch"])
        s = session()
        with mock.patch.object(s, "update", side_effect=FloatingPointError("test fatal")):
            summary = refit.run_training_policy(s, epsilon=1e-3, maximum_epochs=10)
        self.assertEqual(summary["stop_reason"], "fatal_numerical_failure")
        self.assertFalse(summary["training_success"])
        s = session()
        with mock.patch("src.convergence_refit.density_valid", return_value=False):
            summary = refit.run_training_policy(s, epsilon=1e-3, maximum_epochs=10)
        self.assertEqual(summary["stop_reason"], "no_valid_checkpoint")

    def test_window_estimator_one_three_start_fit_no_joint_optimizer_call(self):
        config = InSampleArchitectureConfig(integration_points=1001)
        payload = dict(self.policy(), architecture="A1", training_config=asdict(config),
                       maximum_refit_epochs=1000, two_step_policy=dict(epsilon=1.))
        original_run = refit.run_training_policy
        def quick(session, **kwargs):
            return original_run(session, maximum_epochs=100, **kwargs)
        fit_calls = []
        def fitted(gas_model, values, *, number_of_starts):
            fit_calls.append(number_of_starts)
            return gas_model.filter(values, parameters=dict(omega=-.01, alpha=.1, beta=.95))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "protocol.json"
            digest = freeze_protocol(path, payload)
            with mock.patch("src.convergence_refit.run_training_policy", side_effect=quick), mock.patch.object(refit.GasModel, "fit", fitted):
                result = refit.fit_window(np.random.default_rng(4).normal(size=40), path,
                                         expected_protocol_hash=digest, device=torch.device("cpu"))
        self.assertEqual(fit_calls, [3])
        self.assertTrue(result["warm_start_audit"]["values_match"])
        self.assertTrue(result["warm_start_audit"]["gas_parameters_match"])
        self.assertTrue(all(not r["optimizer_state_warm_started"] for r in result["one_step"].history))


if __name__ == "__main__":
    unittest.main()
