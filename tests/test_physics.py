import unittest
import numpy as np

from benchmark import split_target, score
from thermal import adapt, adapt_heat_loss, fit_models, response_delta, simulate


class ThermalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = simulate(14, 14)
        cls.local, cls.cal, cls.test = split_target(cls.rows)
        cls.models, cls.beta = fit_models(simulate(21, 33))

    def test_energy_balance(self):
        x = np.array([[20, 20, 0, 0, 0], [20, 10, 0, 0, 2.8]])
        np.testing.assert_allclose(response_delta(x), 0., atol=1e-12)

    def test_replay(self):
        np.testing.assert_array_equal(self.rows, simulate(14, 14))
        np.testing.assert_array_equal(self.rows[:-1, 5], self.rows[1:, 0])

    def test_chronological_split(self):
        self.assertEqual(list(map(len, split_target(self.rows))), [144, 192, 336])
        np.testing.assert_array_equal(self.local, self.rows[:144])
        np.testing.assert_array_equal(self.test, self.rows[-336:])
        with self.assertRaises(ValueError):
            split_target(self.rows[1:])

    def test_thermal_inertia(self):
        x = np.array([[20, 20, 0, 0, 5]])
        self.assertGreater(response_delta(x, 4)[0], response_delta(x, 6)[0])

    def test_structural_heating_response(self):
        x = self.test[:, :5].copy()
        other = x.copy()
        other[:, 4] += 5
        hybrid = self.models["RC + neural"]
        self.assertGreater(self.beta[1], 0)
        np.testing.assert_allclose(hybrid(other) - hybrid(x), 5*self.beta[1])

    def test_future_labels_cannot_affect_adaptation(self):
        perturbed = self.rows.copy()
        perturbed[144:, 5] += 100
        for fn in (adapt, adapt_heat_loss):
            a, _ = fn(self.models["RC"], self.local)
            b, _ = fn(self.models["RC"], split_target(perturbed)[0])
            np.testing.assert_allclose(a(self.test[:, :5]), b(self.test[:, :5]))

    def test_unidentifiable_adaptation(self):
        for fn in (adapt, adapt_heat_loss):
            with self.assertRaises(ValueError):
                fn(self.models["Persistence"], self.local)

    def test_exact_two_term_recovery(self):
        original = lambda x: x[:, 0] + response_delta(x)
        rows = self.local.copy()
        rows[:, 5] = rows[:, 0] + response_delta(rows[:, :5], 6, .48)
        adapted, _ = adapt_heat_loss(original, rows)
        x = self.test[:, :5]
        np.testing.assert_allclose(adapted(x), x[:, 0] + response_delta(x, 6, .48))

    def test_coverage_not_confused_with_effect(self):
        scores = score(self.models["Persistence"], self.cal, self.test, 4, .28)
        self.assertEqual(scores["nonpositive_rate"], 1.)
        self.assertGreater(scores["coverage"], 0.)
        self.assertGreater(scores["on_n"], 0)
