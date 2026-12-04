"""Independent distribution/integration and dependent-loss inference checks."""
import math
import unittest

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import norm, t as student_t

from src.forecast_evaluation import (
    _loglinear_cell_integrals, _range_mcs, _stationary_bootstrap_indices,
    aergarch_al_joint_loss, asymmetric_laplace_loss, model_confidence_set, neural_var_es,
    parametric_var_es, quantile_loss,
)


class ForecastEvaluationTests(unittest.TestCase):
    def test_parametric_var_es_against_density_integrals(self):
        alpha = .025
        for name, nu in [("normal", None), ("student_t", 5.), ("student_t", 2.1), ("student_t", 30.)]:
            q, es = parametric_var_es(name, alpha=alpha, degrees_of_freedom=nu)
            if nu is None:
                cdf, pdf = norm.cdf, norm.pdf
            else:
                scale = math.sqrt((nu - 2) / nu)
                cdf = lambda z: student_t.cdf(z / scale, nu)
                pdf = lambda z: student_t.pdf(z / scale, nu) / scale
            self.assertAlmostEqual(float(cdf(q)), alpha, places=10)
            numeric_es = quad(lambda z: z * pdf(z), -np.inf, q, epsabs=1e-10)[0] / alpha
            self.assertAlmostEqual(es, numeric_es, places=8)
            self.assertLess(es, q)

    def test_loglinear_cell_integrals_match_independent_quad(self):
        for delta in [-100., -3., -.001, -1e-9, 0., 1e-9, .001, 3., 100.]:
            left, right = -1.7, .35
            lp_left = -max(delta, 0.)
            lp_right = lp_left + delta
            mass, first = _loglinear_cell_integrals(left, right, lp_left, lp_right)
            pdf = lambda z: math.exp(lp_left + delta * (z - left) / (right - left))
            self.assertAlmostEqual(float(mass), quad(pdf, left, right, epsabs=1e-12)[0], places=11)
            self.assertAlmostEqual(float(first), quad(lambda z: z * pdf(z), left, right, epsabs=1e-12)[0], places=11)

    def test_neural_laplace_risk_both_inside_grid_and_analytical_tail(self):
        # A unit-variance Laplace is exactly log-linear and has mean zero.
        rate = math.sqrt(2)
        expected_q = math.log(.05) / rate
        expected_es = expected_q - 1 / rate
        for boundary in (1., 5.):
            grid = np.array([-boundary, 0., boundary])
            logpdf = math.log(rate / 2) - rate * np.abs(grid)
            risk = neural_var_es(grid, logpdf, left_score=-rate, right_score=rate)
            self.assertAlmostEqual(risk["quantile"], expected_q, places=12)
            self.assertAlmostEqual(risk["expected_shortfall"], expected_es, places=12)
            self.assertAlmostEqual(risk["cdf_at_quantile"], .025, places=12)
            self.assertAlmostEqual(risk["exact_integral"], 1., places=12)
        self.assertEqual(neural_var_es([-1., 0., 1.], math.log(rate/2)-rate*np.abs([-1., 0., 1.]),
            left_score=-rate, right_score=rate)["quantile_region"], "analytical_left_tail")

    def test_neural_gaussian_grid_risk_matches_normal(self):
        grid = np.linspace(-9., 9., 18001)
        risk = neural_var_es(grid, norm.logpdf(grid), left_score=-9., right_score=9.)
        q, es = parametric_var_es("normal")
        self.assertAlmostEqual(risk["quantile"], q, places=7)
        self.assertAlmostEqual(risk["expected_shortfall"], es, places=7)
        self.assertAlmostEqual(risk["cdf_at_quantile"], .025, places=12)
        self.assertLess(abs(risk["mass_error"]), risk["mass_tolerance"])

    def test_neural_quantile_can_lie_in_analytical_right_tail(self):
        # Strongly asymmetric density: most mass is beyond the raw right knot.
        left_rate, right_rate, alpha = 100., .1, .025
        constant = left_rate*right_rate/(left_rate+right_rate)
        grid = np.array([-.1, 0., .1])
        lp = math.log(constant)+np.where(grid<0, left_rate*grid, -right_rate*grid)
        risk = neural_var_es(grid, lp, left_score=-left_rate, right_score=right_rate)
        q = -math.log((1-alpha)/(left_rate/(left_rate+right_rate)))/right_rate
        mean = 1/right_rate-1/left_rate
        es = (mean-(1-alpha)*(q+1/right_rate))/alpha
        self.assertEqual(risk["quantile_region"], "analytical_right_tail")
        self.assertAlmostEqual(risk["quantile"], q, places=11)
        self.assertAlmostEqual(risk["expected_shortfall"], es, places=10)

    def test_neural_risk_is_affine_equivariant_and_includes_whole_left_tail(self):
        rate = math.sqrt(2)
        grid = np.array([-5., 0., 5.])
        lp = math.log(rate/2) - rate*np.abs(grid)
        base = neural_var_es(grid, lp, left_score=-rate, right_score=rate)
        location, scale = 1.3, 2.4
        changed = neural_var_es(location+scale*grid, lp-math.log(scale), left_score=-rate/scale, right_score=rate/scale)
        self.assertAlmostEqual(changed["quantile"], location+scale*base["quantile"], places=12)
        self.assertAlmostEqual(changed["expected_shortfall"], location+scale*base["expected_shortfall"], places=12)

    def test_neural_normalization_correction_is_small_explicit_and_audited(self):
        grid = np.array([-5., 0., 5.])
        lp = math.log(.5)-np.abs(grid)
        exact = neural_var_es(grid, lp, left_score=-1., right_score=1.)
        corrected = neural_var_es(grid, lp+math.log(1+1e-6), left_score=-1., right_score=1.)
        self.assertAlmostEqual(corrected["exact_integral"], 1+1e-6, places=12)
        self.assertAlmostEqual(corrected["quantile"], exact["quantile"], places=12)
        with self.assertRaises(ValueError):
            neural_var_es(grid, lp+.01, left_score=-1., right_score=1.)
        with self.assertRaises(ValueError):
            neural_var_es(grid, lp, left_score=1., right_score=1.)

    def test_quantile_loss_breach_nonbreach_and_equality(self):
        np.testing.assert_allclose(quantile_loss([-3., 0., -2.], [-2., -2., -2.]), [.975, .05, 0.])

    def test_al_loss_equals_taylor_density_with_nonzero_origin_mean(self):
        y = np.array([-3., 0., 2.])
        q, e, mu, alpha = -2., -2.7, .08, .025
        b = alpha * (mu-e)
        rho = (y-q) * (alpha-(y<=q))
        density = alpha*(1-alpha)/b*np.exp(-rho/b)
        np.testing.assert_allclose(asymmetric_laplace_loss(y, q, e, conditional_mean=mu), -np.log(density), rtol=1e-14)
        np.testing.assert_allclose(asymmetric_laplace_loss(y, q, e, conditional_mean=mu),
            asymmetric_laplace_loss(y-mu, q-mu, e-mu), rtol=1e-14)
        with self.assertRaises(ValueError):
            asymmetric_laplace_loss(0., -2., -1.)

    def test_al_expected_score_minimized_at_known_normal_tail_risk(self):
        q, es = parametric_var_es("normal")
        # Independent analytical expectation of the Normal quantile loss.
        expected_rho = lambda v: norm.pdf(v) + v*(norm.cdf(v)-.025)
        score = lambda v,e: math.log(-e/.975) + expected_rho(v)/(-.025*e)
        optimal = score(q, es)
        for q_change, es_change in [(.2,0),(-.2,0),(0,.2),(0,-.2),(.1,-.1)]:
            self.assertGreater(score(q+q_change, es+es_change), optimal)

    def test_aergarch_eq18_matches_piecewise_al_density(self):
        # Independent piecewise exponential density, including r == VaR.
        y = np.array([-3., -2., 0.])
        q, e, a = -2., -2.7, .025
        b = -a*e
        pdf = np.array([a*(1-a)/b * math.exp((1-a)*(-3.-q)/b),
                        a*(1-a)/b,
                        a*(1-a)/b * math.exp(-a*(0.-q)/b)])
        result = aergarch_al_joint_loss(y, q, e, alpha=a)
        np.testing.assert_allclose(result, -np.log(pdf), rtol=1e-14)
        np.testing.assert_allclose(result, asymmetric_laplace_loss(y, q, e), rtol=1e-14)
        self.assertFalse(np.allclose(result,
            asymmetric_laplace_loss(y, q, e, conditional_mean=.08)))
        # Changing return units multiplies the AL scale, adding log(scale).
        np.testing.assert_allclose(aergarch_al_joint_loss(100*y, 100*q, 100*e),
                                   result+math.log(100), rtol=1e-14)

    def test_aergarch_eq18_rejects_invalid_signed_es(self):
        for q,e in [(-2.,0.),(-2.,1.),(-2.,-1.),(-2.,float('nan'))]:
            with self.assertRaises(ValueError):
                aergarch_al_joint_loss(0.,q,e)

    def test_smoke_mcs_is_deferred_and_does_not_report_survivors(self):
        result = model_confidence_set(pd.DataFrame(np.arange(20.).reshape(5,4), columns=list("ABCD")))
        self.assertEqual(result["status"], "deferred_insufficient_observations")
        self.assertEqual(result["included"], [])
        self.assertEqual(result["table"], [])
        self.assertEqual(result["metadata"]["test_size"], .25)

    def test_mcs_keeps_identical_models_and_excludes_dominated_model(self):
        rng = np.random.default_rng(812)
        shared = rng.standard_normal(80)
        losses = pd.DataFrame(dict(A=shared, B=shared, C=shared+4.))
        result = model_confidence_set(losses, bootstrap_replications=399)
        self.assertEqual(set(result["included"]), {"A", "B"})
        self.assertEqual([r["model"] for r in result["table"]][0], "C")
        pvalues = [r["mcs_pvalue"] for r in result["table"]]
        self.assertTrue(np.all(np.diff(pvalues)>=0))
        self.assertEqual(result, model_confidence_set(losses, bootstrap_replications=399))

    def test_mcs_constant_pairs_need_no_variance_jitter(self):
        losses = pd.DataFrame(dict(A=np.zeros(50), B=np.ones(50), C=np.ones(50)*2))
        result = model_confidence_set(losses, bootstrap_replications=199)
        self.assertEqual(result["included"], ["A"])
        self.assertEqual(result["table"][0]["range_statistic"], np.inf)
        identical = model_confidence_set(losses*0, bootstrap_replications=199)
        self.assertEqual(set(identical["included"]), {"A","B","C"})

    def test_mcs_retains_models_at_exact_significance_boundary(self):
        # Three Monte Carlo draws cannot produce an add-one p below .25.
        losses = pd.DataFrame(dict(A=np.zeros(50), B=np.ones(50)))
        result = model_confidence_set(losses, bootstrap_replications=3)
        self.assertEqual(result["table"][0]["mcs_pvalue"], .25)
        self.assertEqual(set(result["included"]), {"A", "B"})

    def test_two_model_range_bootstrap_matches_independent_pvalue_calculation(self):
        rng = np.random.default_rng(79)
        losses = rng.standard_normal((60,2)) + np.array([0., .2])
        indices = _stationary_bootstrap_indices(60, 199, 7., rng)
        differences = losses[:,0]-losses[:,1]
        mean = differences.mean()
        centered = np.array([differences[i].mean()-mean for i in indices])
        sd = math.sqrt(float(np.mean(centered**2)))
        independent_p = (1+np.count_nonzero(np.abs(centered/sd) >= abs(mean/sd)))/200
        records = _range_mcs(losses, indices)
        self.assertAlmostEqual(records[0]["step_pvalue"], independent_p, places=12)
        self.assertEqual(records[0]["model_index"], int(np.argmax(losses.mean(axis=0))))

    def test_stationary_bootstrap_preserves_blocks_and_common_origin_alignment(self):
        indices = _stationary_bootstrap_indices(200, 500, 10., np.random.default_rng(1234))
        self.assertEqual(indices.shape, (500,200))
        self.assertGreaterEqual(int(indices.min()), 0)
        self.assertLess(int(indices.max()), 200)
        continuation_rate = np.mean(indices[:,1:] == (indices[:,:-1]+1)%200)
        self.assertLess(abs(continuation_rate-.9005), .01)
        np.testing.assert_array_equal(indices, _stationary_bootstrap_indices(200,500,10.,np.random.default_rng(1234)))

    def test_mcs_rejects_missing_dates_and_missing_model_losses(self):
        with self.assertRaises(ValueError):
            model_confidence_set(pd.DataFrame(dict(A=[0.,np.nan],B=[1.,2.])))
        with self.assertRaises(ValueError):
            model_confidence_set(pd.DataFrame(dict(A=[0.,1.],B=[1.,2.]),index=[2,1]))


if __name__ == "__main__":
    unittest.main()
