"""Check denominator handling and the exact transition decomposition."""
import unittest
import numpy as np
from e4_transitions import summarize

class TransitionTests(unittest.TestCase):
    def test_conditional_rates_do_not_subtract_to_net_gain(self):
        r=summarize([[1,1,1,0]]*3,[[1,1,0,1]]*3,draws=80)
        self.assertEqual(r['metrics']['correction']['mean'],1)
        self.assertAlmostEqual(r['metrics']['regression']['mean'],1/3)
        self.assertEqual(r['metrics']['net_gain']['mean'],0)
        self.assertEqual(r['counts']['wrong_correct'],3)
        self.assertEqual(r['counts']['correct_wrong'],3)

    def test_missing_condition_is_undefined(self):
        r=summarize(np.ones((3,8)),np.ones((3,8)),draws=80)
        self.assertIsNone(r['metrics']['correction']['mean'])
        self.assertIsNone(r['metrics']['correction']['ci95'])
        self.assertEqual(r['metrics']['correction']['undefined_bootstrap_draws'],80)

    def test_mismatched_pairing_is_rejected(self):
        with self.assertRaises(ValueError):summarize(np.zeros((3,8)),np.zeros((3,7)))

    def test_no_observed_regression_does_not_imply_zero_uncertainty(self):
        r=summarize(np.ones((3,32)),np.ones((3,32)),draws=80)
        self.assertEqual(r['metrics']['regression']['bootstrap_ci95'],[0.,0.])
        self.assertGreater(r['metrics']['regression']['ci95'][1],0)
        self.assertEqual(r['metrics']['regression']['bound_identities'],32)

    def test_perfect_repair_and_point_identity(self):
        b=np.tile([0,0,1,1],(3,32));a=np.ones_like(b);r=summarize(b,a,draws=100)
        self.assertEqual(r['metrics']['correction']['mean'],1)
        self.assertEqual(r['metrics']['regression']['mean'],0)
        self.assertEqual(r['metrics']['net_gain']['mean'],.5)
        self.assertLess(r['metrics']['correction']['ci95'][0],1)
        self.assertEqual(sum(r['counts'][k] for k in ['correct_correct','correct_wrong','wrong_correct','wrong_wrong']),b.size)

if __name__=='__main__':unittest.main()
