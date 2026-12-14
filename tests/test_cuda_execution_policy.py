from __future__ import annotations

from contextlib import contextmanager
import inspect
import unittest
from unittest import mock

import numpy as np

from swapot import _core as swap_ot

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency.
    torch = None


_RTX_5090 = swap_ot._CudaHardwareInfo(
    name="NVIDIA GeForce RTX 5090",
    total_memory_bytes=33_635_434_496,
    multiprocessor_count=170,
    compute_capability=(12, 0),
)


def _policy(**overrides: object) -> swap_ot._CudaExecutionPolicy:
    arguments: dict[str, object] = {
        "n": 65_536,
        "d": 64,
        "compute_dtype": "float32",
        "hardware": _RTX_5090,
        "directions_per_iteration": 20,
        "max_iterations": 50,
        "stopping_granularity": "iteration",
        "stopping_rule": "fixed",
        "target_cost": None,
        "verbose": False,
    }
    arguments.update(overrides)
    return swap_ot._resolve_cuda_execution_policy(**arguments)


@contextmanager
def _cuda_policy_overrides(
    *,
    projection_batch: int | None,
    selector_block: int | None,
    delta_block: int | None,
    statistics_flush: int | None,
    graph_enabled: bool | None = None,
):
    names_and_values = {
        "_CUDA_PROJECTION_BATCH_SIZE_OVERRIDE": projection_batch,
        "_TRITON_R3_BLOCK_SIZE_OVERRIDE": selector_block,
        "_TRITON_DELTA_BLOCK_N_OVERRIDE": delta_block,
        "_CUDA_STATISTICS_FLUSH_ITERATIONS_OVERRIDE": statistics_flush,
        "_CUDA_GRAPH_ENABLED_OVERRIDE": graph_enabled,
    }
    original = {name: getattr(swap_ot, name) for name in names_and_values}
    try:
        for name, value in names_and_values.items():
            setattr(swap_ot, name, value)
        yield
    finally:
        for name, value in original.items():
            setattr(swap_ot, name, value)


class CudaExecutionPolicyTests(unittest.TestCase):
    def test_public_api_does_not_expose_execution_policy_knobs(self) -> None:
        parameters = inspect.signature(swap_ot.stochastic_ot_swap).parameters
        for name in (
            "projection_batch_size",
            "selector_block_size",
            "delta_block_n",
            "statistics_flush_iterations",
            "cuda_graph",
        ):
            self.assertNotIn(name, parameters)

    def test_projection_batch_tracks_sort_work_without_changing_width(self) -> None:
        expected = {
            4_096: (160, True),
            16_384: (160, True),
            32_768: (160, True),
            65_536: (80, True),
            131_072: (40, False),
            262_144: (20, False),
            1_048_576: (20, False),
            4_194_304: (20, False),
        }
        for n, (projection_batch, graph_enabled) in expected.items():
            with self.subTest(n=n):
                plan = _policy(n=n)
                self.assertEqual(plan.n_d, projection_batch)
                self.assertEqual(plan.g_graph, 20)
                self.assertEqual(plan.graph_enabled, graph_enabled)

    def test_projection_batch_is_not_overfit_to_dimension(self) -> None:
        self.assertEqual(_policy(n=65_536, d=512).n_d, 80)
        self.assertEqual(_policy(n=65_536, d=2048).n_d, 80)

    def test_controlled_modes_checkpoint_without_lookahead(self) -> None:
        target = _policy(target_cost=1.0)
        stationarity = _policy(stopping_rule="stationarity")
        verbose = _policy(verbose=True)
        direction = _policy(stopping_granularity="direction")
        for plan in (target, stationarity, verbose):
            self.assertEqual(plan.control_mode, "iteration_controlled")
            self.assertEqual(plan.n_d, 20)
            self.assertEqual(plan.q_flush, 1)
            self.assertEqual(plan.g_graph, 20)
            self.assertFalse(plan.graph_enabled)
        self.assertEqual(direction.control_mode, "direction_controlled")
        self.assertEqual(direction.n_d, 20)
        self.assertEqual(direction.q_flush, 1)
        self.assertEqual(direction.g_graph, 1)
        self.assertFalse(direction.graph_enabled)

    def test_graph_default_is_bounded_by_amortization_and_device_work(
        self,
    ) -> None:
        self.assertFalse(_policy(max_iterations=9).graph_enabled)
        self.assertTrue(_policy(max_iterations=10).graph_enabled)
        self.assertTrue(_policy(n=4_096, d=2_048).graph_enabled)
        self.assertTrue(_policy(n=16_384, d=512).graph_enabled)
        self.assertFalse(_policy(n=16_384, d=2_048).graph_enabled)
        self.assertFalse(_policy(n=32_768, d=512).graph_enabled)
        self.assertFalse(_policy(n=65_536, d=512).graph_enabled)

    def test_private_graph_override_does_not_change_other_policy_fields(
        self,
    ) -> None:
        enabled = _policy()
        with mock.patch.object(swap_ot, "_CUDA_GRAPH_ENABLED_OVERRIDE", False):
            disabled = _policy()
        self.assertTrue(enabled.graph_enabled)
        self.assertFalse(disabled.graph_enabled)
        self.assertEqual(
            (enabled.n_d, enabled.b_selector, enabled.b_delta, enabled.q_flush),
            (
                disabled.n_d,
                disabled.b_selector,
                disabled.b_delta,
                disabled.q_flush,
            ),
        )

    def test_fixed_budget_flush_is_bounded_by_run_and_buffer(self) -> None:
        self.assertEqual(_policy(max_iterations=50).q_flush, 50)
        self.assertEqual(_policy(max_iterations=5000).q_flush, 1024)
        self.assertEqual(
            _policy(
                max_iterations=5000,
                statistics_flush_iterations_override=7,
            ).q_flush,
            7,
        )
        with self.assertRaisesRegex(ValueError, "requires.*one iteration"):
            _policy(
                stopping_rule="stationarity",
                statistics_flush_iterations_override=2,
            )

    def test_selector_and_dtype_specific_delta_rules(self) -> None:
        self.assertEqual(_policy().b_selector, 256)
        self.assertEqual(_policy(d=3, compute_dtype="float32").b_delta, 128)
        self.assertEqual(_policy(d=64, compute_dtype="float32").b_delta, 128)
        self.assertEqual(_policy(d=65, compute_dtype="float32").b_delta, 32)
        self.assertEqual(_policy(d=128, compute_dtype="float32").b_delta, 32)
        self.assertEqual(_policy(d=129, compute_dtype="float32").b_delta, 8)
        self.assertEqual(_policy(d=3, compute_dtype="float64").b_delta, 64)
        self.assertEqual(_policy(d=32, compute_dtype="float64").b_delta, 64)
        self.assertEqual(_policy(d=33, compute_dtype="float64").b_delta, 8)

    def test_private_overrides_are_resolved_in_one_place(self) -> None:
        plan = _policy(
            projection_batch_size_override=7,
            selector_block_size_override=128,
            delta_block_n_override=16,
            statistics_flush_iterations_override=3,
        )
        self.assertEqual(
            (plan.n_d, plan.b_selector, plan.b_delta, plan.q_flush),
            (7, 128, 16, 3),
        )


@unittest.skipUnless(
    torch is not None and torch.cuda.is_available() and swap_ot._triton is not None,
    "CUDA and Triton are required",
)
class CudaExecutionPolicyIntegrationTests(unittest.TestCase):
    @staticmethod
    def _clouds(n: int = 257, d: int = 16) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(908)
        x = rng.normal(size=(n, d)).astype(np.float32)
        y = (rng.normal(size=(n, d)) + 0.1).astype(np.float32)
        return x, y

    def _run_fixed(
        self,
        *,
        flush: int | None,
        projection: int | None,
        graph_enabled: bool | None = None,
    ):
        x, y = self._clouds()
        with _cuda_policy_overrides(
            projection_batch=projection,
            selector_block=256,
            delta_block=64,
            statistics_flush=flush,
            graph_enabled=graph_enabled,
        ):
            result = swap_ot.stochastic_ot_swap(
                x,
                y,
                max_iterations=3,
                directions_per_iteration=20,
                init_policy="random",
                random_state=200,
                stopping_rule="fixed",
                backend="cuda",
                device="cuda",
                compute_dtype="float32",
            )
        return x, y, result

    def test_buffering_preserves_assignments_counts_and_costs(self) -> None:
        x, y, checkpointed = self._run_fixed(
            flush=1,
            projection=20,
            graph_enabled=False,
        )
        _x, _y, buffered = self._run_fixed(
            flush=3,
            projection=20,
            graph_enabled=False,
        )
        np.testing.assert_array_equal(checkpointed.sigma, buffered.sigma)
        self.assertEqual(
            checkpointed.proposal_pair_count_per_iteration,
            buffered.proposal_pair_count_per_iteration,
        )
        self.assertEqual(
            checkpointed.swaps_per_iteration,
            buffered.swaps_per_iteration,
        )
        # The unchanged CUDA kernel atomically sums float32 block deltas.
        # Block arrival order may change rounding, even with identical swaps.
        # Assignments and integer counts above must still match exactly.
        reduction_rtol = 4 * np.finfo(np.float32).eps
        np.testing.assert_allclose(
            checkpointed.iteration_history,
            buffered.iteration_history,
            rtol=reduction_rtol,
            atol=0.0,
        )
        np.testing.assert_allclose(
            checkpointed.accepted_delta_sum_per_iteration,
            buffered.accepted_delta_sum_per_iteration,
            rtol=reduction_rtol,
            atol=0.0,
        )
        self.assertEqual(checkpointed.scalar_sync_phases, 3)
        self.assertEqual(buffered.scalar_sync_phases, 1)
        self.assertEqual(buffered.bookkeeping_d2h_transfers, 2)
        np.testing.assert_array_equal(np.sort(buffered.sigma), np.arange(len(x)))
        external_cost = swap_ot.compute_total_cost(x, y, buffered.sigma)
        self.assertTrue(np.isfinite(external_cost))

    def test_graph_replay_matches_the_eager_iteration_path(self) -> None:
        x, y, eager = self._run_fixed(
            flush=3,
            projection=20,
            graph_enabled=False,
        )
        _x, _y, captured = self._run_fixed(
            flush=3,
            projection=20,
            graph_enabled=True,
        )

        np.testing.assert_array_equal(captured.sigma, eager.sigma)
        self.assertEqual(
            captured.proposal_pair_count_per_iteration,
            eager.proposal_pair_count_per_iteration,
        )
        self.assertEqual(captured.swaps_per_iteration, eager.swaps_per_iteration)
        np.testing.assert_allclose(
            captured.accepted_delta_sum_per_iteration,
            eager.accepted_delta_sum_per_iteration,
            rtol=1.0e-5,
            atol=1.0e-4,
        )
        np.testing.assert_allclose(
            captured.iteration_history,
            eager.iteration_history,
            rtol=1.0e-5,
            atol=1.0e-4,
        )
        self.assertEqual(captured.scalar_sync_phases, eager.scalar_sync_phases)
        self.assertEqual(captured.bookkeeping_d2h_transfers, 2)
        np.testing.assert_array_equal(np.sort(captured.sigma), np.arange(len(x)))
        self.assertEqual(
            swap_ot.compute_total_cost(x, y, captured.sigma),
            swap_ot.compute_total_cost(x, y, eager.sigma),
        )

    def test_automatic_policy_retains_public_iteration_fields(self) -> None:
        x, y = self._clouds(n=4096, d=3)
        with _cuda_policy_overrides(
            projection_batch=None,
            selector_block=None,
            delta_block=None,
            statistics_flush=None,
            graph_enabled=None,
        ):
            first = swap_ot.stochastic_ot_swap(
                x,
                y,
                max_iterations=3,
                directions_per_iteration=20,
                init_policy="random",
                random_state=200,
                stopping_rule="fixed",
                backend="cuda",
                device="cuda",
                compute_dtype="float32",
            )
            second = swap_ot.stochastic_ot_swap(
                x,
                y,
                max_iterations=3,
                directions_per_iteration=20,
                init_policy="random",
                random_state=200,
                stopping_rule="fixed",
                backend="cuda",
                device="cuda",
                compute_dtype="float32",
            )
        np.testing.assert_array_equal(first.sigma, second.sigma)
        self.assertEqual(
            first.proposal_pair_count_per_iteration,
            second.proposal_pair_count_per_iteration,
        )
        self.assertEqual(first.swaps_per_iteration, second.swaps_per_iteration)
        self.assertEqual(first.direction_batch_size, 20)
        self.assertEqual(first.directions_per_iteration, 20)
        self.assertEqual(first.iteration_direction_counts, [20, 20, 20])
        self.assertEqual(first.iterations_started, 3)
        self.assertEqual(first.iterations_completed, 3)
        self.assertEqual(first.scalar_sync_phases, 1)
        self.assertEqual(first.bookkeeping_d2h_transfers, 2)
        np.testing.assert_array_equal(np.sort(first.sigma), np.arange(len(x)))

    def test_controlled_stopping_keeps_iteration_checkpoints(self) -> None:
        x, y = self._clouds()
        common = dict(
            max_iterations=3,
            directions_per_iteration=20,
            init_policy="random",
            random_state=200,
            backend="cuda",
            device="cuda",
            compute_dtype="float32",
        )
        controls = (
            {"stopping_rule": "fixed", "target_cost": 1.0e30},
            {
                "stopping_rule": "stationarity",
                "stationarity_threshold": 2.0,
                "stationarity_warmup_epoch": 1,
                "stationarity_ema_decay": 0.0,
                "stationarity_patience": 1,
            },
        )
        for control in controls:
            with self.subTest(control=control):
                results = []
                for graph_enabled in (False, True):
                    with _cuda_policy_overrides(
                        projection_batch=None,
                        selector_block=None,
                        delta_block=None,
                        statistics_flush=None,
                        graph_enabled=graph_enabled,
                    ):
                        results.append(
                            swap_ot.stochastic_ot_swap(
                                x,
                                y,
                                **control,
                                **common,
                            )
                        )
                eager, captured = results
                for result in results:
                    self.assertEqual(result.iterations_completed, 1)
                    self.assertEqual(result.direction_steps_completed, 20)
                    self.assertEqual(result.scalar_sync_phases, 1)
                    self.assertEqual(result.bookkeeping_d2h_transfers, 2)
                    np.testing.assert_array_equal(
                        np.sort(result.sigma),
                        np.arange(len(x)),
                    )
                np.testing.assert_array_equal(captured.sigma, eager.sigma)
                self.assertEqual(
                    captured.proposal_pair_count_per_iteration,
                    eager.proposal_pair_count_per_iteration,
                )
                self.assertEqual(
                    captured.swaps_per_iteration,
                    eager.swaps_per_iteration,
                )
                self.assertEqual(captured.stopping_reason, eager.stopping_reason)
                np.testing.assert_allclose(
                    captured.iteration_history,
                    eager.iteration_history,
                    rtol=1.0e-5,
                    atol=1.0e-4,
                )


if __name__ == "__main__":
    unittest.main()
