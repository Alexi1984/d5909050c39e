import unittest

import numpy as np

from f7vt25v5.toy_scene_metric.t2b_convergence import sensitivity_decision


class SensitivityRuleTests(unittest.TestCase):
    def test_inclusive_boundaries(self):
        values = np.r_[np.full(50, .05), np.full(50, .2)]
        values[:51] = .05
        self.assertTrue(sensitivity_decision(values, np.zeros(100, bool), np.zeros(100, bool))["accept_existing_cache"])

    def test_median_tail_and_new_collision(self):
        for values in (np.full(100, .051), np.r_[np.zeros(90), np.ones(10)]):
            self.assertFalse(sensitivity_decision(values, np.zeros(100, bool), np.zeros(100, bool))["accept_existing_cache"])
        self.assertFalse(sensitivity_decision([0.], [False], [True])["accept_existing_cache"])
        self.assertTrue(sensitivity_decision([0.], [True], [False])["accept_existing_cache"])


if __name__ == "__main__":
    unittest.main()
