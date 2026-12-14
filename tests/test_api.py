import unittest

import numpy as np

import swapot
from swapot import SwapOTResult, solve
from swapot import _core


class PublicApiTests(unittest.TestCase):
    def test_solve_is_the_only_public_solver(self):
        self.assertIn("solve", swapot.__all__)
        self.assertFalse(hasattr(swapot, "stochastic_ot_swap"))
        self.assertEqual(set(swapot.__all__), {"solve", "SwapOTResult"})

    def setUp(self):
        rng = np.random.default_rng(27)
        self.x = rng.normal(size=(31, 4))
        self.y = rng.normal(size=(31, 4))

    def test_wrapper_matches_direct_core_for_both_dtypes_and_initializations(self):
        for dtype in ("float32", "float64"):
            for initialization in ({}, {"init_policy": "random"},
                                   {"init_policy": "sliced_1d"},
                                   {"initial_direction": np.array([1, 2, 3, 4])},
                                   {"init_policy": "sliced_1d", "initial_direction": np.array([1, 2, 3, 4])},
                                   {"initial_sigma": np.arange(len(self.x))}):
                with self.subTest(dtype=dtype, initialization=initialization):
                    wrapped = solve(self.x, self.y, max_iterations=3, random_state=200,
                                    compute_dtype=dtype, **initialization)
                    direct_init = dict(initialization)
                    if "initial_sigma" not in direct_init and "init_policy" not in direct_init:
                        direct_init["init_policy"] = "sliced_1d"
                    direct = _core.stochastic_ot_swap(self.x, self.y, max_iterations=3,
                                                directions_per_iteration=20, random_state=200,
                                                stopping_rule="fixed", compute_dtype=dtype, **direct_init)
                    self.assertIsInstance(wrapped, SwapOTResult)
                    for field in ("sigma", "iteration_history", "swaps_per_iteration",
                                  "proposal_pair_count_per_iteration", "accepted_delta_sum_per_iteration"):
                        np.testing.assert_array_equal(getattr(wrapped, field), getattr(direct, field))
                    self.assertEqual(wrapped.direction_steps_completed, 60)
                    self.assertEqual(wrapped.iterations_completed, 3)
                    self.assertEqual(wrapped.init_policy, direct.init_policy)

    def test_input_immutability_feasibility_and_cost(self):
        x, y = self.x.copy(), self.y.copy()
        result = solve(x, y, max_iterations=2, random_state=10, recompute_final_cost=True)
        np.testing.assert_array_equal(x, self.x)
        np.testing.assert_array_equal(y, self.y)
        np.testing.assert_array_equal(np.sort(result.sigma), np.arange(len(x)))
        np.testing.assert_allclose(result.final_cost, np.sum((x - y[result.sigma]) ** 2), rtol=1e-12)
        self.assertTrue(np.all(np.diff(result.iteration_history) <= 0))
        self.assertIsNotNone(result.recomputed_final_cost)

    def test_target_checked_after_whole_iteration(self):
        result = solve(self.x, self.y, max_iterations=3, target_cost=1e10, random_state=10)
        self.assertEqual(result.stopping_reason, "target_cost")
        self.assertEqual(result.iterations_completed, 1)
        self.assertEqual(result.direction_steps_completed, 20)

    def test_invalid_inputs_are_rejected(self):
        for x, y, kwargs in (
            (self.x, self.y[:-1], {}), (np.zeros((2, 0)), np.zeros((2, 0)), {}),
            (np.full((2, 1), np.nan), np.zeros((2, 1)), {}),
            (self.x.astype(complex), self.y, {}), (self.x[:1], self.y[:1], {}),
            (self.x, self.y, {"device": "mps"}), (self.x, self.y, {"compute_dtype": "float16"}),
            (self.x, self.y, {"max_iterations": 0}), (self.x, self.y, {"max_iterations": True}),
            (self.x, self.y, {"initial_sigma": np.zeros(len(self.x), dtype=int)}),
            (self.x, self.y, {"initial_sigma": np.arange(len(self.x)), "init_policy": "random"}),
            (self.x, self.y, {"initial_direction": np.ones(4), "init_policy": "random"}),
            (self.x, self.y, {"initial_direction": np.ones(4) + 1j}),
        ):
            with self.subTest(kwargs=kwargs, shape=x.shape), self.assertRaises(ValueError):
                solve(x, y, **kwargs)


if __name__ == "__main__":
    unittest.main()
