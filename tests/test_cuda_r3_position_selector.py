from __future__ import annotations

import unittest

import numpy as np

from swapot import _core as swap_ot

try:
    import torch
except ImportError:  # pragma: no cover - depends on the optional CUDA extra.
    torch = None


_CUDA_TRITON_AVAILABLE = (
    torch is not None
    and torch.cuda.is_available()
    and swap_ot._triton is not None
)


def _source_indexed_reference(
    x_order: np.ndarray,
    y_order: np.ndarray,
    sigma: np.ndarray,
) -> dict[str, object]:
    """Independent source-indexed formulation of the three R3 rounds."""
    n = int(sigma.shape[0])
    positions = np.arange(n, dtype=np.int64)
    inv_sigma = np.empty(n, dtype=np.int64)
    inv_sigma[sigma] = positions
    candidate_j_by_pos = inv_sigma[y_order]
    disagreement = y_order != sigma[x_order]
    active = disagreement & (candidate_j_by_pos != x_order)

    used = np.zeros(n, dtype=bool)
    cumulative = np.zeros(n, dtype=bool)
    round_masks: list[np.ndarray] = []
    for _round_id in range(3):
        remaining = active & ~used[x_order] & ~used[candidate_j_by_pos]
        best_pos = np.full(n, n + 1, dtype=np.int64)
        remaining_positions = positions[remaining]
        np.minimum.at(
            best_pos,
            x_order[remaining],
            remaining_positions,
        )
        np.minimum.at(
            best_pos,
            candidate_j_by_pos[remaining],
            remaining_positions,
        )
        selected = (
            remaining
            & (best_pos[x_order] == positions)
            & (best_pos[candidate_j_by_pos] == positions)
        )
        round_masks.append(selected)
        cumulative |= selected
        used[x_order[selected]] = True
        used[candidate_j_by_pos[selected]] = True

    owner_rank_by_target = np.empty(n, dtype=np.int64)
    owner_rank_by_target[sigma[x_order]] = positions
    partner_rank_by_pos = owner_rank_by_target[y_order]
    incoming_pos_by_rank = np.empty(n, dtype=np.int64)
    incoming_pos_by_rank[partner_rank_by_pos] = positions
    used_by_rank = np.zeros(n, dtype=bool)
    used_by_rank[cumulative] = True
    used_by_rank[partner_rank_by_pos[cumulative]] = True
    round_pairs = [
        np.column_stack(
            (
                x_order[round_mask],
                candidate_j_by_pos[round_mask],
            )
        )
        for round_mask in round_masks
    ]
    return {
        "candidate_j_by_pos": candidate_j_by_pos,
        "partner_rank_by_pos": partner_rank_by_pos,
        "incoming_pos_by_rank": incoming_pos_by_rank,
        "disagreement_count": int(np.count_nonzero(disagreement)),
        "round_masks": round_masks,
        "round_pairs": round_pairs,
        "selected_by_pos": cumulative,
        "used_by_rank": used_by_rank,
    }


def _selector_cases() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    identity7 = np.arange(7, dtype=np.int64)
    cases = [
        (
            "all_fixed_points",
            identity7,
            identity7,
            identity7,
        ),
        (
            "reverse_two_cycles_with_fixed_point",
            identity7,
            np.array([1, 0, 3, 2, 4, 6, 5], dtype=np.int64),
            identity7,
        ),
        (
            "six_cycle_uses_all_three_rounds",
            np.arange(6, dtype=np.int64),
            np.array([1, 3, 0, 4, 5, 2], dtype=np.int64),
            np.arange(6, dtype=np.int64),
        ),
    ]

    rng = np.random.default_rng(20260820)
    n = 259
    cases.append(
        (
            "randomized_block_tail",
            rng.permutation(n).astype(np.int64, copy=False),
            rng.permutation(n).astype(np.int64, copy=False),
            rng.permutation(n).astype(np.int64, copy=False),
        )
    )
    return cases


@unittest.skipUnless(
    _CUDA_TRITON_AVAILABLE,
    "CUDA and Triton are required",
)
class CudaR3PositionSelectorTests(unittest.TestCase):
    def _run_rounds(
        self,
        *,
        x_order: np.ndarray,
        y_order: np.ndarray,
        sigma: np.ndarray,
    ) -> tuple[object, list[np.ndarray]]:
        assert torch is not None
        assert swap_ot._triton is not None
        device = torch.device("cuda")
        n = int(sigma.shape[0])
        block_size = swap_ot.DEFAULT_TRITON_R3_BLOCK_SIZE
        grid = (swap_ot._triton.cdiv(n, block_size),)
        x_order_t = torch.as_tensor(x_order, dtype=torch.long, device=device)
        y_order_t = torch.as_tensor(y_order, dtype=torch.long, device=device)
        sigma_t = torch.as_tensor(sigma, dtype=torch.long, device=device)
        state = swap_ot._make_triton_r3_selector_state(
            torch,
            n=n,
            device=device,
        )

        swap_ot._triton_r3_build_owner_rank_reset_kernel[grid](
            sigma_t,
            x_order_t,
            state.owner_rank_by_target,
            state.used_by_rank,
            state.selected_by_pos,
            state.disagreement_count,
            N=n,
            BLOCK_SIZE=block_size,
        )
        swap_ot._triton_r3_prepare_position_graph_kernel[grid](
            y_order_t,
            sigma_t,
            x_order_t,
            state.owner_rank_by_target,
            state.eligible_by_pos,
            state.candidate_j_by_pos,
            state.partner_rank_by_pos,
            state.incoming_pos_by_rank,
            state.disagreement_count,
            N=n,
            BLOCK_SIZE=block_size,
        )

        previous = np.zeros(n, dtype=bool)
        round_masks: list[np.ndarray] = []
        for round_index in range(3):
            if round_index:
                swap_ot._triton_r3_position_eligibility_kernel[grid](
                    state.partner_rank_by_pos,
                    state.used_by_rank,
                    state.eligible_by_pos,
                    N=n,
                    BLOCK_SIZE=block_size,
                )
            swap_ot._triton_r3_position_select_update_kernel[grid](
                state.eligible_by_pos,
                state.partner_rank_by_pos,
                state.incoming_pos_by_rank,
                state.used_by_rank,
                state.selected_by_pos,
                N=n,
                BLOCK_SIZE=block_size,
            )
            cumulative = (
                state.selected_by_pos.detach().cpu().numpy().astype(bool, copy=False)
            )
            round_masks.append(cumulative & ~previous)
            previous = cumulative.copy()

        return state, round_masks

    def test_position_selector_matches_reference_masks_and_pairs_each_round(
        self,
    ) -> None:
        assert torch is not None
        device = torch.device("cuda")
        for name, x_order, y_order, sigma in _selector_cases():
            with self.subTest(case=name):
                expected = _source_indexed_reference(x_order, y_order, sigma)
                state, actual_round_masks = self._run_rounds(
                    x_order=x_order,
                    y_order=y_order,
                    sigma=sigma,
                )

                expected_round_masks = expected["round_masks"]
                for round_index, (actual_mask, expected_mask) in enumerate(
                    zip(actual_round_masks, expected_round_masks),
                    start=1,
                ):
                    np.testing.assert_array_equal(
                        actual_mask,
                        expected_mask,
                        err_msg=f"{name}: round {round_index} mask",
                    )
                    actual_pairs = np.column_stack(
                        (
                            x_order[actual_mask],
                            state.candidate_j_by_pos.detach()
                            .cpu()
                            .numpy()[actual_mask],
                        )
                    )
                    np.testing.assert_array_equal(
                        actual_pairs,
                        expected["round_pairs"][round_index - 1],
                        err_msg=f"{name}: round {round_index} pairs",
                    )

                np.testing.assert_array_equal(
                    state.candidate_j_by_pos.detach().cpu().numpy(),
                    expected["candidate_j_by_pos"],
                )
                np.testing.assert_array_equal(
                    state.partner_rank_by_pos.detach().cpu().numpy(),
                    expected["partner_rank_by_pos"],
                )
                np.testing.assert_array_equal(
                    state.incoming_pos_by_rank.detach().cpu().numpy(),
                    expected["incoming_pos_by_rank"],
                )
                np.testing.assert_array_equal(
                    state.used_by_rank.detach().cpu().numpy().astype(bool),
                    expected["used_by_rank"],
                )
                self.assertEqual(
                    int(state.disagreement_count.item()),
                    expected["disagreement_count"],
                )
                self.assertEqual(state.partner_rank_by_pos.dtype, torch.int32)
                self.assertEqual(state.incoming_pos_by_rank.dtype, torch.int32)

                # Exercise the production orchestration separately from the
                # round snapshots above and freeze its cumulative mask.
                x_order_t = torch.as_tensor(
                    x_order,
                    dtype=torch.long,
                    device=device,
                )
                y_order_t = torch.as_tensor(
                    y_order,
                    dtype=torch.long,
                    device=device,
                )
                sigma_t = torch.as_tensor(
                    sigma,
                    dtype=torch.long,
                    device=device,
                )
                swap_ot._triton_r3_selected_mask(
                    torch,
                    y_order=y_order_t,
                    x_order=x_order_t,
                    sigma=sigma_t,
                    state=state,
                )
                np.testing.assert_array_equal(
                    state.selected_by_pos.detach().cpu().numpy().astype(bool),
                    expected["selected_by_pos"],
                )

        all_three = _source_indexed_reference(
            np.arange(6, dtype=np.int64),
            np.array([1, 3, 0, 4, 5, 2], dtype=np.int64),
            np.arange(6, dtype=np.int64),
        )
        self.assertEqual(
            [np.flatnonzero(mask).tolist() for mask in all_three["round_masks"]],
            [[0], [3], [5]],
        )


if __name__ == "__main__":
    unittest.main()
