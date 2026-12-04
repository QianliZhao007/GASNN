"""Check NIC scale/timing and native joint density evaluation independently."""
import unittest
import numpy as np

from src.gas import GasModel
from src.gas_diagnostics import news_impact_curve, prepared_density_values
from src.convergence_refit import PreparedDensity, frozen_filter
from src.insample_architecture import InSampleArchitectureConfig


class NewsImpactTests(unittest.TestCase):
    def test_gaussian_nic_matches_next_filtered_state(self):
        params = dict(omega=.02, alpha=.13, beta=.91)
        # This three-return path has mean square 4, giving the exact NIC baseline.
        values = np.array([-2., 2., 2.])
        path = GasModel('normal').filter(values, params)
        nic = news_impact_curve(values[:1], params, reference_variance=4., negative_score=lambda z:z)
        np.testing.assert_allclose(nic['next_volatility'], np.sqrt(path.conditional_variance[1:2]), rtol=1e-14)

    def test_symmetry_and_negative_shock_asymmetry(self):
        p = dict(omega=0., alpha=.2, beta=.9)
        r = np.array([-2., 0., 2.])
        normal = news_impact_curve(r, p, reference_variance=1., negative_score=lambda z:z)
        self.assertEqual(normal['next_volatility'][0],normal['next_volatility'][-1])
        # A smooth asymmetric negative-score callback tests sign mapping only.
        asym = news_impact_curve(r, p, reference_variance=1., negative_score=lambda z:z-.2)
        self.assertGreater(asym['next_volatility'][0],asym['next_volatility'][-1])
        self.assertAlmostEqual(asym['next_volatility'][1],np.exp(-.05))

    def test_prepared_density_and_nic_match_frozen_filter_in_both_tails(self):
        density = PreparedDensity(np.array([-2.,0.,2.]), np.array([-2.,0.,-2.]),
                                  .3, 1.7, 2., {}, 'test')
        config = InSampleArchitectureConfig()
        p = dict(omega=.01, alpha=.15, beta=.9)
        for z in [-5., -.2, 0., .7, 5.]:
            psi, lp = prepared_density_values(density,np.array([z]))
            path = frozen_filter(np.array([z]),density,p,initial_log_variance=0.,config=config)
            np.testing.assert_allclose(lp,path.loglikelihood_contributions,atol=1e-14)
            self.assertAlmostEqual(.5*(z*psi[0]-1),path.scores[0])
            nic = news_impact_curve([z],p,reference_variance=1.,negative_score=lambda v:prepared_density_values(density,v)[0])
            self.assertAlmostEqual(nic['next_log_variance'][0],path.terminal_next_log_variance)

    def test_bound_activation_is_explicit(self):
        nic = news_impact_curve([100.],dict(omega=0.,alpha=1.,beta=.9),reference_variance=1.,negative_score=lambda z:z)
        self.assertTrue(nic['variance_bound_hit'][0])
        self.assertAlmostEqual(nic['next_volatility'][0],1e4)
        self.assertGreater(nic['unbounded_next_log_variance'][0],np.log(1e8))


if __name__ == '__main__':
    unittest.main()
