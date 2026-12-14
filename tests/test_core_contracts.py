from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from swapot import _core as swap_ot


def _clouds() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(8128)
    x = rng.normal(size=(25, 4))
    y = rng.normal(size=(25, 4)) + np.array([0.2, -0.1, 0.3, 0.05])
    return x, y


class InitializationContractTests(unittest.TestCase):
    def test_explicit_sliced_direction_matches_independent_sort(self) -> None:
        x, y = _clouds()
        initial_direction = np.array([2.0, -1.0, 0.5, 3.0])
        caller_copy = initial_direction.copy()
        normalized = initial_direction / np.linalg.norm(initial_direction)
        x_order = np.argsort(x @ normalized, kind="mergesort")
        y_order = np.argsort(y @ normalized, kind="mergesort")
        self.assertEqual(np.unique(x @ normalized).size, len(x))
        self.assertEqual(np.unique(y @ normalized).size, len(y))
        expected = np.empty(len(x), dtype=int)
        expected[x_order] = y_order

        actual = swap_ot.build_initial_permutation(
            x,
            y,
            np.random.default_rng(123),
            init_policy="sliced_1d",
            initial_direction=initial_direction,
        )

        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(initial_direction, caller_copy)

    def test_explicit_sliced_direction_uses_compute_dtype(self) -> None:
        x, y = _clouds()
        initial_direction = np.array([2.0, -1.0, 0.5, 3.0])
        original_build = swap_ot._sliced_1d_permutation_from_direction
        with mock.patch.object(
            swap_ot,
            "_sliced_1d_permutation_from_direction",
            wraps=original_build,
        ) as build:
            result = swap_ot.stochastic_ot_swap(
                x,
                y,
                max_iterations=1,
                directions_per_iteration=20,
                init_policy="sliced_1d",
                initial_direction=initial_direction,
                random_state=6789,
                stopping_rule="fixed",
                backend="numpy",
                compute_dtype="float32",
            )

        used_direction = build.call_args.args[2]
        self.assertEqual(used_direction.dtype, np.dtype(np.float32))
        self.assertTrue(used_direction.flags.c_contiguous)
        self.assertEqual(result.init_policy, "sliced_1d")

    def test_random_sliced_direction_path_is_unchanged(self) -> None:
        x, y = _clouds()
        seed = 24680
        expected_rng = np.random.default_rng(seed)
        direction = swap_ot._random_unit_direction(
            x.shape[1],
            expected_rng,
            compute_dtype=swap_ot.DEFAULT_COMPUTE_DTYPE,
        )
        expected = swap_ot._sliced_1d_permutation_from_direction(
            x,
            y,
            direction,
        )

        actual = swap_ot.build_initial_permutation(
            x,
            y,
            np.random.default_rng(seed),
            init_policy="sliced_1d",
        )

        np.testing.assert_array_equal(actual, expected)

    def test_explicit_sliced_direction_validation(self) -> None:
        x, y = _clouds()
        d = x.shape[1]
        invalid = {
            "short shape": np.ones(d - 1),
            "rank-two shape": np.ones((d, 1)),
            "zero": np.zeros(d),
            "nan": np.array([np.nan, *np.ones(d - 1)]),
            "positive infinity": np.array([np.inf, *np.ones(d - 1)]),
            "negative infinity": np.array([-np.inf, *np.ones(d - 1)]),
        }

        for label, initial_direction in invalid.items():
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, "initial_direction"):
                    swap_ot.build_initial_permutation(
                        x,
                        y,
                        np.random.default_rng(123),
                        init_policy="sliced_1d",
                        initial_direction=initial_direction,
                    )

    def test_explicit_sliced_direction_rejects_conflicting_initializers(
        self,
    ) -> None:
        x, y = _clouds()
        initial_direction = np.ones(x.shape[1])
        conflicts = (
            {},
            {"init_policy": "random"},
            {"init": "random", "init_policy": "sliced_1d"},
        )

        for conflict in conflicts:
            with self.subTest(conflict=conflict):
                with self.assertRaisesRegex(ValueError, "initial_direction"):
                    swap_ot.stochastic_ot_swap(
                        x,
                        y,
                        max_iterations=1,
                        directions_per_iteration=20,
                        initial_direction=initial_direction,
                        stopping_rule="fixed",
                        backend="numpy",
                        **conflict,
                    )

    def test_provided_initial_sigma_is_copied_and_reported(self) -> None:
        x, y = _clouds()
        initial_sigma = np.roll(np.arange(x.shape[0], dtype=np.int32), 3)
        caller_copy = initial_sigma.copy()
        expected_initial_cost = swap_ot.compute_total_cost(x, y, initial_sigma)

        result = swap_ot.stochastic_ot_swap(
            x,
            y,
            max_iterations=1,
            directions_per_iteration=20,
            initial_sigma=initial_sigma,
            random_state=6789,
            stopping_rule="fixed",
            backend="numpy",
        )

        np.testing.assert_array_equal(initial_sigma, caller_copy)
        self.assertFalse(np.shares_memory(result.sigma, initial_sigma))
        np.testing.assert_array_equal(np.sort(result.sigma), np.arange(len(x)))
        self.assertEqual(result.init_policy, "provided")
        self.assertEqual(result.initial_cost, expected_initial_cost)

    def test_provided_identity_matches_ordinary_identity_start(self) -> None:
        x, y = _clouds()
        common = dict(
            max_iterations=2,
            directions_per_iteration=20,
            random_state=6789,
            stopping_rule="fixed",
            backend="numpy",
        )
        ordinary = swap_ot.stochastic_ot_swap(x, y, **common)
        provided = swap_ot.stochastic_ot_swap(
            x,
            y,
            initial_sigma=np.arange(x.shape[0], dtype=np.int64),
            **common,
        )

        np.testing.assert_array_equal(provided.sigma, ordinary.sigma)
        self.assertEqual(provided.iteration_history, ordinary.iteration_history)
        self.assertEqual(
            provided.proposal_pair_count_per_iteration,
            ordinary.proposal_pair_count_per_iteration,
        )
        self.assertEqual(
            provided.swaps_per_iteration,
            ordinary.swaps_per_iteration,
        )
        self.assertEqual(provided.init_policy, "provided")
        self.assertEqual(ordinary.init_policy, "identity")

    def test_provided_initial_sigma_validation(self) -> None:
        x, y = _clouds()
        n = x.shape[0]
        invalid = {
            "short shape": np.arange(n - 1, dtype=np.int64),
            "rank-two shape": np.arange(n, dtype=np.int64)[:, None],
            "floating dtype": np.arange(n, dtype=np.float64),
            "negative index": np.array([-1, *range(1, n)], dtype=np.int64),
            "large index": np.array([*range(n - 1), n], dtype=np.int64),
            "duplicate": np.array([0, 0, *range(2, n)], dtype=np.int64),
        }

        for label, initial_sigma in invalid.items():
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, "initial_sigma"):
                    swap_ot.stochastic_ot_swap(
                        x,
                        y,
                        max_iterations=1,
                        directions_per_iteration=20,
                        initial_sigma=initial_sigma,
                        stopping_rule="fixed",
                        backend="numpy",
                    )

    def test_provided_initial_sigma_rejects_other_initializers(self) -> None:
        x, y = _clouds()
        initial_sigma = np.arange(x.shape[0], dtype=np.int64)
        conflicts = (
            {"init": "random"},
            {"init_policy": "random"},
            {"init_policy": "sliced_1d"},
        )

        for conflict in conflicts:
            with self.subTest(conflict=conflict):
                with self.assertRaisesRegex(ValueError, "initial_sigma"):
                    swap_ot.stochastic_ot_swap(
                        x,
                        y,
                        max_iterations=1,
                        directions_per_iteration=20,
                        initial_sigma=initial_sigma,
                        stopping_rule="fixed",
                        backend="numpy",
                        **conflict,
                    )

        with self.assertRaisesRegex(ValueError, "initial_sigma"):
            swap_ot.stochastic_ot_swap(
                x,
                y,
                max_iterations=1,
                directions_per_iteration=20,
                initial_sigma=initial_sigma,
                initial_direction=np.ones(x.shape[1]),
                stopping_rule="fixed",
                backend="numpy",
            )

    def test_random_policy_matches_the_existing_random_initializer(self) -> None:
        x, y = _clouds()
        seed = 12345
        existing = swap_ot.initialize_permutation(
            x.shape[0],
            np.random.default_rng(seed),
            init="random",
        )
        canonical = swap_ot.build_initial_permutation(
            x,
            y,
            np.random.default_rng(seed),
            init_policy="random",
        )

        np.testing.assert_array_equal(canonical, existing)
        np.testing.assert_array_equal(np.sort(canonical), np.arange(x.shape[0]))

    def test_supported_initializations_are_deterministic_valid_and_finite(self) -> None:
        x, y = _clouds()
        for policy in ("random", "sliced_1d"):
            with self.subTest(policy=policy):
                first = swap_ot.stochastic_ot_swap(
                    x,
                    y,
                    max_iterations=1,
                    directions_per_iteration=20,
                    init_policy=policy,
                    random_state=6789,
                    stopping_rule="fixed",
                    backend="numpy",
                )
                second = swap_ot.stochastic_ot_swap(
                    x,
                    y,
                    max_iterations=1,
                    directions_per_iteration=20,
                    init_policy=policy,
                    random_state=6789,
                    stopping_rule="fixed",
                    backend="numpy",
                )

                np.testing.assert_array_equal(first.sigma, second.sigma)
                self.assertEqual(first.iteration_history, second.iteration_history)
                np.testing.assert_array_equal(
                    np.sort(first.sigma),
                    np.arange(x.shape[0]),
                )
                self.assertTrue(np.isfinite(first.initial_cost))
                self.assertTrue(np.isfinite(first.final_cost))
                self.assertEqual(first.init_policy, policy)
                self.assertGreaterEqual(first.initialization_runtime, 0.0)

    def test_numpy_public_entry_validates_point_clouds_once(self) -> None:
        x, y = _clouds()
        original_validate = swap_ot._validate_point_clouds
        with mock.patch.object(
            swap_ot,
            "_validate_point_clouds",
            wraps=original_validate,
        ) as validate:
            result = swap_ot.stochastic_ot_swap(
                x,
                y,
                max_iterations=1,
                directions_per_iteration=20,
                init_policy="random",
                random_state=6789,
                stopping_rule="fixed",
                backend="numpy",
            )
        self.assertEqual(validate.call_count, 1)
        np.testing.assert_array_equal(np.sort(result.sigma), np.arange(len(x)))

    def test_public_initializer_keeps_its_own_shape_validation(self) -> None:
        x, y = _clouds()
        with self.assertRaisesRegex(ValueError, "same shape"):
            swap_ot.build_initial_permutation(
                x,
                y[:-1],
                np.random.default_rng(6789),
                init_policy="random",
            )


try:
    import torch
except ImportError:  # pragma: no cover - optional production dependency
    torch = None


@unittest.skipUnless(
    torch is not None
    and torch.cuda.is_available()
    and swap_ot._triton is not None,
    "CUDA and Triton are required",
)
class CudaValidationBoundaryTests(unittest.TestCase):
    def test_explicit_sliced_direction_matches_numpy(self) -> None:
        rng = np.random.default_rng(20260907)
        x = rng.normal(size=(32, 4)).astype(np.float32)
        intended_sigma = np.roll(np.arange(len(x), dtype=np.int64), 5)
        y = np.empty_like(x)
        y[intended_sigma] = x
        initial_direction = np.array([2.0, -1.0, 0.5, 3.0], dtype=np.float32)
        common = dict(
            max_iterations=1,
            directions_per_iteration=20,
            init_policy="sliced_1d",
            initial_direction=initial_direction,
            random_state=6789,
            stopping_rule="fixed",
            compute_dtype="float32",
        )

        numpy_result = swap_ot.stochastic_ot_swap(
            x,
            y,
            backend="numpy",
            **common,
        )
        cuda_result = swap_ot.stochastic_ot_swap(
            x,
            y,
            backend="cuda",
            device="cuda",
            **common,
        )

        np.testing.assert_array_equal(numpy_result.sigma, intended_sigma)
        np.testing.assert_array_equal(cuda_result.sigma, intended_sigma)
        self.assertEqual(numpy_result.init_policy, "sliced_1d")
        self.assertEqual(cuda_result.init_policy, "sliced_1d")
        self.assertEqual(numpy_result.initial_cost, 0.0)
        self.assertEqual(cuda_result.initial_cost, 0.0)

    def test_provided_initial_sigma_matches_numpy(self) -> None:
        rng = np.random.default_rng(20260907)
        x = rng.normal(size=(32, 4)).astype(np.float32)
        initial_sigma = np.roll(np.arange(len(x), dtype=np.int64), 5)
        y = np.empty_like(x)
        y[initial_sigma] = x
        common = dict(
            max_iterations=1,
            directions_per_iteration=20,
            initial_sigma=initial_sigma,
            random_state=6789,
            stopping_rule="fixed",
            compute_dtype="float32",
        )

        numpy_result = swap_ot.stochastic_ot_swap(
            x,
            y,
            backend="numpy",
            **common,
        )
        cuda_result = swap_ot.stochastic_ot_swap(
            x,
            y,
            backend="cuda",
            device="cuda",
            **common,
        )

        np.testing.assert_array_equal(numpy_result.sigma, initial_sigma)
        np.testing.assert_array_equal(cuda_result.sigma, initial_sigma)
        self.assertEqual(numpy_result.init_policy, "provided")
        self.assertEqual(cuda_result.init_policy, "provided")
        self.assertEqual(numpy_result.initial_cost, 0.0)
        self.assertEqual(cuda_result.initial_cost, 0.0)

    def test_cuda_public_entry_validates_point_clouds_once(self) -> None:
        x, y = _clouds()
        original_validate = swap_ot._validate_point_clouds
        with mock.patch.object(
            swap_ot,
            "_validate_point_clouds",
            wraps=original_validate,
        ) as validate:
            result = swap_ot.stochastic_ot_swap(
                x,
                y,
                max_iterations=1,
                directions_per_iteration=20,
                init_policy="random",
                random_state=6789,
                stopping_rule="fixed",
                backend="cuda",
                device="cuda",
                compute_dtype="float32",
            )
        self.assertEqual(validate.call_count, 1)
        np.testing.assert_array_equal(np.sort(result.sigma), np.arange(len(x)))


class MutualBestOrderR3ContractTests(unittest.TestCase):
    def test_three_round_selector_has_the_frozen_pair_set(self) -> None:
        entry = swap_ot._build_sliced_direction_order_entry(
            np.arange(8, dtype=int),
            np.roll(np.arange(8, dtype=int), -1),
        )
        pairs, disagreement = (
            swap_ot.sliced_1d_precomputed_mutual_best_order_r3_pairs(
                entry,
                np.arange(8, dtype=int),
            )
        )

        np.testing.assert_array_equal(
            pairs,
            np.array([[0, 1], [2, 3], [4, 5]], dtype=int),
        )
        self.assertEqual(disagreement, 1.0)


if __name__ == "__main__":
    unittest.main()
