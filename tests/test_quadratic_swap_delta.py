from __future__ import annotations

import unittest

import numpy as np

from swapot import _core as swap_ot


_NEAR_ZERO_EPS = 2.0**-30
_PAIR_CASES = (
    ("improving", np.array([0.0, 0.0]), np.array([1.0, 0.0]), True),
    ("non_improving", np.array([1.0, 0.0]), np.array([0.0, 0.0]), False),
    ("exact_zero", np.array([0.0, 1.0]), np.array([0.0, 0.0]), False),
    (
        "near_zero_improving",
        np.array([-_NEAR_ZERO_EPS, 1.0]),
        np.array([0.0, 0.0]),
        True,
    ),
    (
        "near_zero_non_improving",
        np.array([_NEAR_ZERO_EPS, 1.0]),
        np.array([0.0, 0.0]),
        False,
    ),
)


def _pair_case(
    y_left: np.ndarray,
    y_right: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    y = np.stack((y_left, y_right)).astype(np.float64, copy=False)
    return x, y


def _batched_case() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_blocks = []
    y_blocks = []
    accepted = []
    for _name, y_left, y_right, is_accepted in _PAIR_CASES:
        x_block, y_block = _pair_case(y_left, y_right)
        x_blocks.append(x_block)
        y_blocks.append(y_block)
        accepted.append(is_accepted)

    x = np.vstack(x_blocks)
    y = np.vstack(y_blocks)
    pairs = np.arange(x.shape[0], dtype=np.int64).reshape(-1, 2)
    return x, y, pairs, np.asarray(accepted, dtype=bool)


def _inner_product_delta(
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    i: int,
    j: int,
) -> float:
    return float(
        2.0
        * np.dot(
            x[i] - x[j],
            y[sigma[i]] - y[sigma[j]],
        )
    )


def _brute_force_delta(
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    i: int,
    j: int,
) -> float:
    cost_before = swap_ot.compute_total_cost(x, y, sigma)
    swapped = sigma.copy()
    swapped[i], swapped[j] = swapped[j], swapped[i]
    return float(swap_ot.compute_total_cost(x, y, swapped) - cost_before)


def _expected_deltas(
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    pairs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    inner_product = np.asarray(
        [_inner_product_delta(x, y, sigma, int(i), int(j)) for i, j in pairs]
    )
    brute_force = np.asarray(
        [_brute_force_delta(x, y, sigma, int(i), int(j)) for i, j in pairs]
    )
    return inner_product, brute_force


class QuadraticSwapDeltaTests(unittest.TestCase):
    def test_triton_delta_block_n_uses_dtype_dimension_intervals(self) -> None:
        for dimension in (1, 2, 3, 16, 64):
            with self.subTest(dimension=dimension):
                self.assertEqual(
                    swap_ot._resolve_triton_delta_block_n(
                        dimension,
                        compute_dtype="float32",
                    ),
                    128,
                )
        for dimension in (65, 96, 128):
            with self.subTest(dimension=dimension):
                self.assertEqual(
                    swap_ot._resolve_triton_delta_block_n(
                        dimension,
                        compute_dtype="float32",
                    ),
                    32,
                )
        for dimension in (129, 192, 255, 256, 512, 2048):
            with self.subTest(dimension=dimension):
                self.assertEqual(
                    swap_ot._resolve_triton_delta_block_n(
                        dimension,
                        compute_dtype="float32",
                    ),
                    8,
                )
        for dimension in (1, 3, 16, 32):
            with self.subTest(dimension=dimension):
                self.assertEqual(
                    swap_ot._resolve_triton_delta_block_n(
                        dimension,
                        compute_dtype="float64",
                    ),
                    64,
                )
        for dimension in (33, 64, 128, 256, 512, 2048):
            with self.subTest(dimension=dimension):
                self.assertEqual(
                    swap_ot._resolve_triton_delta_block_n(
                        dimension,
                        compute_dtype="float64",
                    ),
                    8,
                )
        self.assertEqual(
            swap_ot._resolve_triton_delta_block_n(2048, override=32),
            32,
        )
        original_override = swap_ot._TRITON_DELTA_BLOCK_N_OVERRIDE
        try:
            swap_ot._TRITON_DELTA_BLOCK_N_OVERRIDE = 16
            self.assertEqual(swap_ot._resolve_triton_delta_block_n(2), 16)
            self.assertEqual(swap_ot._resolve_triton_delta_block_n(2048), 16)
        finally:
            swap_ot._TRITON_DELTA_BLOCK_N_OVERRIDE = original_override
        with self.assertRaisesRegex(ValueError, "dimension must be positive"):
            swap_ot._resolve_triton_delta_block_n(0)
        with self.assertRaisesRegex(ValueError, "override must be positive"):
            swap_ot._resolve_triton_delta_block_n(8, override=0)

    def test_numpy_scalar_delta_matches_inner_product_and_brute_force(self) -> None:
        for name, y_left, y_right, is_accepted in _PAIR_CASES:
            with self.subTest(case=name):
                x, y = _pair_case(y_left, y_right)
                sigma = np.arange(2, dtype=np.int64)

                inner_product = _inner_product_delta(x, y, sigma, 0, 1)
                brute_force = _brute_force_delta(x, y, sigma, 0, 1)
                actual = swap_ot.pair_swap_delta(x, y, sigma, 0, 1)

                self.assertAlmostEqual(
                    inner_product,
                    brute_force,
                    delta=1e-14,
                )
                self.assertAlmostEqual(actual, brute_force, delta=1e-14)
                self.assertEqual(actual < 0.0, is_accepted)
                if name == "exact_zero":
                    self.assertEqual(inner_product, 0.0)
                    self.assertEqual(brute_force, 0.0)
                    self.assertEqual(actual, 0.0)

    def test_numpy_vector_delta_acceptance_and_disjoint_update(self) -> None:
        x, y, pairs, expected_accepted = _batched_case()
        sigma = np.arange(x.shape[0], dtype=np.int64)
        inner_product, brute_force = _expected_deltas(x, y, sigma, pairs)

        np.testing.assert_allclose(inner_product, brute_force, rtol=0.0, atol=1e-14)
        actual = swap_ot.pair_swap_deltas(x, y, sigma, pairs)
        np.testing.assert_allclose(actual, brute_force, rtol=0.0, atol=1e-14)
        np.testing.assert_array_equal(actual < 0.0, expected_accepted)
        self.assertEqual(actual[2], 0.0)

        expected_sigma = sigma.copy()
        for (left, right), accepted in zip(pairs, expected_accepted):
            if accepted:
                expected_sigma[left], expected_sigma[right] = (
                    expected_sigma[right],
                    expected_sigma[left],
                )

        accepted_count, negative_count = swap_ot.apply_disjoint_pair_swaps_vectorized(
            x,
            y,
            sigma,
            pairs,
        )
        self.assertEqual(accepted_count, int(np.count_nonzero(expected_accepted)))
        self.assertEqual(negative_count, accepted_count)
        np.testing.assert_array_equal(sigma, expected_sigma)

    def test_triton_no_pack_acceptance_sum_and_permutation(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is not available")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        if swap_ot._triton is None:
            self.skipTest("Triton is not available")

        x, y, pairs, expected_accepted = _batched_case()
        sigma = np.arange(x.shape[0], dtype=np.int64)
        inner_product, brute_force = _expected_deltas(x, y, sigma, pairs)
        np.testing.assert_allclose(inner_product, brute_force, rtol=0.0, atol=1e-14)

        device = torch.device("cuda")
        x_t = torch.as_tensor(x, dtype=torch.float64, device=device)
        y_t = torch.as_tensor(y, dtype=torch.float64, device=device)
        sigma_t = torch.as_tensor(sigma, dtype=torch.long, device=device)
        x_order_t = torch.arange(x.shape[0], dtype=torch.long, device=device)
        state = swap_ot._make_triton_r3_no_pack_state(
            torch,
            n=x.shape[0],
            device=device,
        )

        selected_by_pos = np.zeros(x.shape[0], dtype=np.int8)
        # Unselected lanes deliberately contain invalid partner indices.  The
        # exact delta path must not dereference their target or feature rows.
        candidate_j_by_pos = np.full(
            x.shape[0],
            x.shape[0] + 123,
            dtype=np.int64,
        )
        for left, right in pairs:
            selected_by_pos[left] = 1
            candidate_j_by_pos[left] = right
        state.selector.selected_by_pos.copy_(
            torch.as_tensor(selected_by_pos, dtype=torch.int8, device=device)
        )
        state.selector.candidate_j_by_pos.copy_(
            torch.as_tensor(candidate_j_by_pos, dtype=torch.long, device=device)
        )

        swap_ot._triton_r3_delta_accept_swap_no_pack(
            torch,
            x=x_t,
            y=y_t,
            sigma=sigma_t,
            x_order=x_order_t,
            state=state,
        )
        torch.cuda.synchronize(device)

        expected_mask = np.zeros(x.shape[0], dtype=bool)
        expected_mask[pairs[:, 0]] = expected_accepted
        actual_mask = (
            state.accepted_by_pos.detach().cpu().numpy().astype(bool, copy=False)
        )
        np.testing.assert_array_equal(actual_mask, expected_mask)
        self.assertEqual(int(state.selected_count.item()), pairs.shape[0])
        self.assertEqual(
            int(state.accepted_count.item()),
            int(np.count_nonzero(expected_accepted)),
        )
        self.assertAlmostEqual(
            float(state.accepted_delta_sum.item()),
            float(brute_force[expected_accepted].sum()),
            delta=1e-12,
        )

        expected_sigma = sigma.copy()
        for (left, right), accepted in zip(pairs, expected_accepted):
            if accepted:
                expected_sigma[left], expected_sigma[right] = (
                    expected_sigma[right],
                    expected_sigma[left],
                )
        np.testing.assert_array_equal(sigma_t.detach().cpu().numpy(), expected_sigma)


if __name__ == "__main__":
    unittest.main()
