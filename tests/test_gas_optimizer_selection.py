"""Regression checks for GAS multistart selection without optimizer runs.

These checks mock the optimizer and use synthetic filter paths for exact loss
ordering and malformed-path cases.
"""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult

from src.gas import GasModel


RETURNS = np.array([-1.0, 0.4, 0.6], dtype=np.float64)


def _optimizer_result(raw, loss, *, success=True, message=None):
    return OptimizeResult(
        x=np.asarray(raw, dtype=np.float64), fun=float(loss), success=success,
        message=message or ("CONVERGENCE" if success else "ABNORMAL_TERMINATION_IN_LNSRCH"),
        status=0 if success else 2, nit=7, nfev=24, njev=6,
    )


def _raw(model, omega):
    parameters = dict(omega=omega, alpha=0.1, beta=0.9)
    if model.distribution == "student_t":
        parameters["degrees_of_freedom"] = 8.0
    return model.inverse_transform_parameters(parameters)


def _path(loss, *, clipped=False, finite=True):
    """A tiny valid path with a specified total negative log-likelihood."""
    size = len(RETURNS)
    scores = np.zeros(size, dtype=np.float64)
    if not finite:
        scores[-1] = np.nan
    hits = np.zeros(size, dtype=np.bool_)
    hits[-1] = clipped
    return (np.ones(size), np.zeros(size), RETURNS.copy(), scores,
            np.full(size, -loss / size), hits)


class GasOptimizerSelectionTests(unittest.TestCase):
    def _fit_candidates(self, model, candidates, paths=None):
        if paths is None:
            paths = {float(candidate.x[0]): _path(candidate.fun)
                     for candidate in candidates if np.isfinite(candidate.x[0])}

        def filter_candidate(raw, values):
            np.testing.assert_array_equal(values, RETURNS)
            return paths[float(raw[0])]

        with patch("src.gas.minimize", side_effect=candidates) as optimizer:
            with patch.object(model, "_filter_raw", side_effect=filter_candidate):
                result = model.fit(RETURNS, number_of_starts=len(candidates))
        return result, optimizer

    def test_failed_marginally_lower_loss_does_not_beat_converged_fit(self):
        losses = (15.00000002, 15.00000001, 15.00000003)
        for distribution in ("normal", "student_t"):
            with self.subTest(distribution=distribution):
                model = GasModel(distribution)
                candidates = [_optimizer_result(_raw(model, i / 100), loss,
                              success=i != 1) for i, loss in enumerate(losses)]
                result, optimizer = self._fit_candidates(model, candidates)
                np.testing.assert_array_equal(result.raw_parameters, candidates[0].x)
                self.assertTrue(result.success)
                self.assertEqual(result.message, "CONVERGENCE")
                self.assertAlmostEqual(result.negative_loglikelihood, losses[0], places=10)
                self.assertEqual(optimizer.call_count, 3)
                self.assertIs(model.result_, result)
                self.assertEqual(len(result.optimizer_attempts), 3)
                self.assertEqual([attempt["success"] for attempt in result.optimizer_attempts],
                                 [True, False, True])
                self.assertEqual([attempt["eligible"] for attempt in result.optimizer_attempts],
                                 [True, False, True])
                self.assertEqual(result.optimizer_selection["selected_start"], 1)
                self.assertEqual(result.optimizer_selection["number_of_starts"], 3)
                self.assertEqual(result.optimizer_selection["lowest_finite_objective"], losses[1])
                self.assertAlmostEqual(
                    result.optimizer_selection["selected_minus_lowest_finite_objective"],
                    losses[0] - losses[1], places=11)
                json.dumps(result.optimizer_attempts, allow_nan=False)
                json.dumps(result.optimizer_selection, allow_nan=False)

    def test_lowest_converged_loss_wins_even_when_not_first(self):
        model = GasModel("normal")
        candidates = [_optimizer_result(_raw(model, i / 100), loss)
                      for i, loss in enumerate((30.0, 10.0, 20.0))]
        result, optimizer = self._fit_candidates(model, candidates)
        np.testing.assert_array_equal(result.raw_parameters, candidates[1].x)
        self.assertEqual(result.negative_loglikelihood, 10.0)
        self.assertEqual(result.optimizer_selection["selected_start"], 2)
        self.assertEqual(optimizer.call_count, 3)

    def test_no_converged_start_raises_with_optimizer_failure_details(self):
        model = GasModel("student_t")
        candidates = [_optimizer_result(_raw(model, i / 100), 10.0 + i,
                      success=False) for i in range(3)]
        with self.assertRaisesRegex(RuntimeError, "ABNORMAL_TERMINATION_IN_LNSRCH"):
            self._fit_candidates(model, candidates)
        self.assertIsNone(model.result_)

    def test_nonfinite_objective_and_parameters_cannot_be_selected(self):
        model = GasModel("normal")
        bad_raw = _raw(model, 0.01)
        bad_raw[1] = np.nan
        candidates = [
            _optimizer_result(_raw(model, 0.0), np.nan),
            _optimizer_result(bad_raw, 1.0),
            _optimizer_result(_raw(model, 0.02), 20.0),
        ]
        result, _ = self._fit_candidates(model, candidates)
        np.testing.assert_array_equal(result.raw_parameters, candidates[2].x)
        self.assertEqual(len(result.optimizer_attempts), 3)
        json.dumps(result.optimizer_attempts, allow_nan=False)

    def test_nonfinite_filtered_state_excludes_otherwise_converged_start(self):
        model = GasModel("normal")
        candidates = [_optimizer_result(_raw(model, i / 100), loss)
                      for i, loss in enumerate((1.0, 2.0, 3.0))]
        paths = {0.0: _path(1.0, finite=False), 0.01: _path(2.0), 0.02: _path(3.0)}
        result, _ = self._fit_candidates(model, candidates, paths)
        np.testing.assert_array_equal(result.raw_parameters, candidates[1].x)

    def test_real_variance_clipping_excludes_lower_objective_candidate(self):
        model = GasModel("normal", variance_ceiling=1.1)
        raw_candidates = [_raw(model, omega) for omega in (5.0, -2.0, -3.0)]
        candidates = [_optimizer_result(raw, -np.sum(model._filter_raw(raw, RETURNS)[4]))
                      for raw in raw_candidates]
        self.assertLess(candidates[0].fun, candidates[1].fun)
        self.assertGreater(np.count_nonzero(model._filter_raw(candidates[0].x, RETURNS)[5]), 0)
        self.assertEqual(np.count_nonzero(model._filter_raw(candidates[1].x, RETURNS)[5]), 0)
        with patch("src.gas.minimize", side_effect=candidates):
            result = model.fit(RETURNS)
        np.testing.assert_array_equal(result.raw_parameters, candidates[1].x)
        self.assertEqual(result.variance_bound_hit_count, 0)
        self.assertFalse(result.optimizer_attempts[0]["eligible"])
        self.assertEqual(result.optimizer_attempts[0]["variance_bound_hits"], 2)

    def test_all_converged_but_clipped_starts_still_fail(self):
        model = GasModel("normal")
        candidates = [_optimizer_result(_raw(model, i / 100), 10.0 + i)
                      for i in range(3)]
        paths = {float(candidate.x[0]): _path(candidate.fun, clipped=True)
                 for candidate in candidates}
        with self.assertRaises(RuntimeError):
            self._fit_candidates(model, candidates, paths)
        self.assertIsNone(model.result_)

    def test_three_distinct_deterministic_starts_preserve_gradient_dispatch(self):
        neural_density = SimpleNamespace(standardize=True, second_moment=1.0)
        for distribution in ("normal", "student_t", "neural"):
            with self.subTest(distribution=distribution):
                model = GasModel(distribution, **({"neural_innovation": neural_density}
                                 if distribution == "neural" else {}))
                candidates = [_optimizer_result(_raw(model, i / 100), 10.0 + i)
                              for i in range(3)]
                _, optimizer = self._fit_candidates(model, candidates)
                starts = [call.args[1] for call in optimizer.call_args_list]
                self.assertEqual(len(starts), 3)
                self.assertEqual(len({tuple(start) for start in starts}), 3)
                for call in optimizer.call_args_list:
                    self.assertEqual(call.kwargs["method"], "L-BFGS-B")
                    self.assertEqual(call.kwargs["jac"], True if distribution == "neural" else None)
                    self.assertEqual(call.kwargs["options"],
                                     dict(maxiter=1000, ftol=1e-10, gtol=1e-6, maxls=40))

    def test_plain_filter_result_has_separate_empty_diagnostics_defaults(self):
        model = GasModel("normal")
        parameters = dict(omega=0.0, alpha=0.1, beta=0.9)
        first = model.filter(RETURNS, parameters)
        second = model.filter(RETURNS, parameters)
        self.assertEqual(first.optimizer_attempts, [])
        self.assertEqual(first.optimizer_selection, {})
        self.assertIsNot(first.optimizer_attempts, second.optimizer_attempts)
        self.assertIsNot(first.optimizer_selection, second.optimizer_selection)


if __name__ == "__main__":
    unittest.main()
