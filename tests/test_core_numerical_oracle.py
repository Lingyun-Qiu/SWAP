from __future__ import annotations

import hashlib
import unittest
from unittest import mock

import numpy as np

from swapot import _core as swap_ot


try:
    import torch
except ImportError:  # pragma: no cover - optional production dependency
    torch = None


def _digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode())
        digest.update(b"|")
        digest.update(contiguous.dtype.str.encode())
        digest.update(b"|")
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _integer_clouds(
    n: int,
    dimension: int,
    data_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(data_seed)
    x = rng.integers(-1000, 1001, size=(n, dimension)).astype(np.float64)
    y = rng.integers(-1000, 1001, size=(n, dimension)).astype(np.float64)
    return x, y


_GOLDEN_CASES = (
    {
        "name": "odd_2d_random_seed_201",
        "n": 21,
        "dimension": 2,
        "data_seed": 1006,
        "seed": 201,
        "init_policy": "random",
        "input_hash": (
            "4cad0a69805d5ea2ff8e210eb481d9964ab8b1271e14e1943c1a474dc3a3a0b9"
        ),
        "direction_hash": (
            "f81c6b973623b2668557a8572b5e3a236d5294288827a3003973fc2e5ca1a035"
        ),
        "initial_hash": (
            "a972de25cd18906eabbb7156df85d9b116d3d77c1f5570d74b8b85ccf8c1d0f5"
        ),
        "final_hash": (
            "2b228454131287fd06f515ba42ac0764a9b5878fadbbb9630ec9d8550350f1e8"
        ),
        "history": [
            27453447.0,
            4324367.0,
            4094641.0,
            4049833.0,
        ],
        "swaps": [30, 4, 1],
        "selected": [151, 148, 146],
        "accepted_delta_sum": [-23129080.0, -229726.0, -44808.0],
        "selected_total": 445,
        "accepted_total": 35,
        "recomputed_cost": 4049833.0,
    },
    {
        "name": "even_3d_sliced_seed_200",
        "n": 22,
        "dimension": 3,
        "data_seed": 1000,
        "seed": 200,
        "init_policy": "sliced_1d",
        "input_hash": (
            "af7b4ac5a3444cad087c58a789edc1fe374d1239519a65c60f104b653f132f71"
        ),
        "direction_hash": (
            "68fba04ef204ee1d109d7d6dc8e11948bf34c67f1b2864dde76529e80063dfc5"
        ),
        "initial_hash": (
            "0456271ed26a72d166134c9b8fedd8e5c9ade30af8849a2ebe21c378110ec20c"
        ),
        "final_hash": (
            "f51fd7f10791e580629d5326c5aefb865a2445089525b9f516078f8f3efe50ce"
        ),
        "history": [
            36125101.0,
            12868083.0,
            11712429.0,
            11135265.0,
        ],
        "swaps": [19, 3, 2],
        "selected": [172, 165, 166],
        "accepted_delta_sum": [-23257018.0, -1155654.0, -577164.0],
        "selected_total": 503,
        "accepted_total": 24,
        "recomputed_cost": 11135265.0,
    },
)


class CanonicalFloat64OracleTests(unittest.TestCase):
    """Frozen float64 trajectories for small integer point clouds."""

    def _run_case(
        self,
        case: dict[str, object],
    ) -> tuple[swap_ot.SwapOTResult, str]:
        x, y = _integer_clouds(
            int(case["n"]),
            int(case["dimension"]),
            int(case["data_seed"]),
        )
        self.assertEqual(_digest(x, y), case["input_hash"])

        init_rng = np.random.default_rng(int(case["seed"]))
        initial_sigma = swap_ot.build_initial_permutation(
            x,
            y,
            init_rng,
            init_policy=str(case["init_policy"]),
        )
        self.assertEqual(
            _digest(initial_sigma.astype("<i8")),
            case["initial_hash"],
        )

        sampled_directions: list[np.ndarray] = []
        original_sampler = swap_ot._sample_projection_direction_batch

        def capture_directions(
            dimension: int,
            batch_size: int,
            rng: np.random.Generator,
        ) -> np.ndarray:
            directions = original_sampler(dimension, batch_size, rng)
            sampled_directions.append(directions.copy())
            return directions

        with mock.patch.object(
            swap_ot,
            "_sample_projection_direction_batch",
            side_effect=capture_directions,
        ):
            result = swap_ot.stochastic_ot_swap(
                x,
                y,
                max_iterations=3,
                directions_per_iteration=20,
                init_policy=str(case["init_policy"]),
                random_state=int(case["seed"]),
                stopping_rule="fixed",
                backend="numpy",
            )

        self.assertEqual(len(sampled_directions), 3)
        for direction_batch in sampled_directions:
            self.assertEqual(
                direction_batch.shape,
                (20, int(case["dimension"])),
            )
        directions = np.vstack(sampled_directions)
        self.assertEqual(directions.shape, (60, int(case["dimension"])))
        return result, _digest(directions)

    def test_fixed_budget_golden_trajectories_repeat_exactly(self) -> None:
        for case in _GOLDEN_CASES:
            with self.subTest(case=case["name"]):
                first, first_direction_hash = self._run_case(case)
                second, second_direction_hash = self._run_case(case)

                self.assertEqual(first_direction_hash, case["direction_hash"])
                self.assertEqual(second_direction_hash, first_direction_hash)
                self.assertTrue(np.array_equal(first.sigma, second.sigma))
                self.assertEqual(first.iteration_history, second.iteration_history)

                self.assertEqual(
                    _digest(first.sigma.astype("<i8")),
                    case["final_hash"],
                )
                self.assertEqual(first.iteration_history, case["history"])
                self.assertEqual(first.history, case["history"])
                self.assertEqual(first.swaps_per_iteration, case["swaps"])
                self.assertEqual(
                    first.proposal_pair_count_per_iteration,
                    case["selected"],
                )
                self.assertEqual(
                    first.accepted_delta_sum_per_iteration,
                    case["accepted_delta_sum"],
                )
                self.assertEqual(first.selected_pairs_total, case["selected_total"])
                self.assertEqual(first.accepted_swaps_total, case["accepted_total"])
                self.assertEqual(first.direction_steps_completed, 60)
                self.assertEqual(first.iterations_completed, 3)
                self.assertEqual(first.stopping_reason, "max_iterations")
                self.assertTrue(
                    np.all(np.diff(np.asarray(first.iteration_history)) <= 0.0)
                )

                x, y = _integer_clouds(
                    int(case["n"]),
                    int(case["dimension"]),
                    int(case["data_seed"]),
                )
                recomputed = swap_ot.compute_total_cost(x, y, first.sigma)
                self.assertEqual(recomputed, case["recomputed_cost"])
                self.assertEqual(first.final_cost, recomputed)
                self.assertIsNone(first.recomputed_final_cost)
                self.assertEqual(first.accumulated_cost_error, 0.0)
                self.assertEqual(
                    sorted(first.sigma.tolist()),
                    list(range(int(case["n"]))),
                )

    def test_target_cost_stops_at_a_complete_iteration(self) -> None:
        x, y = _integer_clouds(21, 2, 1006)
        result = swap_ot.stochastic_ot_swap(
            x,
            y,
            max_iterations=5,
            directions_per_iteration=20,
            init_policy="random",
            random_state=201,
            stopping_rule="fixed",
            target_cost=5_000_000.0,
            backend="numpy",
        )

        self.assertEqual(result.stopping_reason, "target_cost")
        self.assertEqual(result.iterations_completed, 1)
        self.assertEqual(result.direction_steps_completed, 20)
        self.assertEqual(result.swaps_per_iteration, [30])
        self.assertEqual(result.proposal_pair_count_per_iteration, [151])
        self.assertEqual(result.iteration_history, [27453447.0, 4324367.0])

    def test_zero_swap_stops_at_a_complete_iteration(self) -> None:
        values, _ = _integer_clouds(21, 2, 1006)
        result = swap_ot.stochastic_ot_swap(
            values,
            values,
            max_iterations=5,
            directions_per_iteration=20,
            init_policy="sliced_1d",
            random_state=201,
            stopping_rule="legacy_zero_swap",
            patience=1,
            min_epochs=0,
            backend="numpy",
        )

        self.assertEqual(result.stopping_reason, "legacy_zero_swap_patience")
        self.assertEqual(result.iterations_completed, 1)
        self.assertEqual(result.direction_steps_completed, 20)
        self.assertEqual(result.iteration_direction_counts, [20])
        self.assertEqual(result.swaps_per_iteration, [0])
        self.assertEqual(result.proposal_pair_count_per_iteration, [0])
        self.assertEqual(result.selected_pairs_total, 0)
        self.assertEqual(result.accepted_swaps_total, 0)
        self.assertEqual(result.final_cost, 0.0)


@unittest.skipUnless(
    torch is not None and torch.cuda.is_available() and swap_ot._triton is not None,
    "CUDA and Triton are required",
)
class CudaCanonicalFloat64OracleTests(unittest.TestCase):
    def test_cuda_matches_the_frozen_canonical_endpoints(self) -> None:
        for case in _GOLDEN_CASES:
            with self.subTest(case=case["name"]):
                x, y = _integer_clouds(
                    int(case["n"]),
                    int(case["dimension"]),
                    int(case["data_seed"]),
                )
                result = swap_ot.stochastic_ot_swap(
                    x,
                    y,
                    max_iterations=3,
                    directions_per_iteration=20,
                    init_policy=str(case["init_policy"]),
                    random_state=int(case["seed"]),
                    stopping_rule="fixed",
                    backend="cuda",
                    device="cuda",
                )

                self.assertEqual(
                    _digest(result.sigma.astype("<i8")),
                    case["final_hash"],
                )
                self.assertEqual(result.swaps_per_iteration, case["swaps"])
                self.assertEqual(
                    result.proposal_pair_count_per_iteration,
                    case["selected"],
                )
                self.assertEqual(result.selected_pairs_total, case["selected_total"])
                self.assertEqual(result.accepted_swaps_total, case["accepted_total"])
                np.testing.assert_allclose(
                    result.accepted_delta_sum_per_iteration,
                    case["accepted_delta_sum"],
                    rtol=0.0,
                    atol=1.0e-9,
                )
                np.testing.assert_allclose(
                    result.iteration_history,
                    case["history"],
                    rtol=0.0,
                    atol=1.0e-9,
                )
                self.assertEqual(result.direction_steps_completed, 60)
                self.assertEqual(result.iteration_direction_counts, [20, 20, 20])
                self.assertEqual(result.iterations_completed, 3)
                self.assertEqual(result.scalar_sync_phases, 1)
                self.assertEqual(result.bookkeeping_d2h_transfers, 2)
                self.assertEqual(result.stopping_reason, "max_iterations")
                recomputed = swap_ot.compute_total_cost(x, y, result.sigma)
                self.assertEqual(recomputed, case["recomputed_cost"])
                self.assertAlmostEqual(
                    result.final_cost,
                    recomputed,
                    delta=1.0e-9,
                )


if __name__ == "__main__":
    unittest.main()
