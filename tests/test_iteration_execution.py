from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from swapot import _stopping as stopping_rules
from swapot import _core as swap_ot
from swapot._stopping import StoppingState, build_stopping_rule


try:
    import torch
except ImportError:  # pragma: no cover - optional production dependency
    torch = None


def _clouds(n: int = 48) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(200)
    x = rng.normal(size=(n, 3))
    y = rng.normal(size=(n, 3)) + np.array([0.2, -0.1, 0.3])
    return x, y


def _plan(**overrides: object) -> swap_ot._ExecutionPlan:
    arguments: dict[str, object] = {
        "num_epochs": None,
        "max_epochs": None,
        "max_iterations": None,
        "directions_per_iteration": None,
        "direction_batch_size": None,
        "sliced_fresh_direction_batch_size": None,
        "stopping_granularity": None,
    }
    arguments.update(overrides)
    return swap_ot._resolve_execution_plan(**arguments)  # type: ignore[arg-type]


class CanonicalIterationExecutionTests(unittest.TestCase):
    def test_default_iteration_width_is_20_and_budget_is_complete(self) -> None:
        plan = _plan(max_iterations=2)
        self.assertEqual(plan.max_iterations, 2)
        self.assertEqual(plan.directions_per_iteration, 20)
        self.assertEqual(plan.direction_steps, 40)
        self.assertEqual(plan.stopping_granularity, "iteration")

        x, y = _clouds(24)
        result = swap_ot.stochastic_ot_swap(
            x,
            y,
            max_iterations=2,
            init_policy="random",
            random_state=200,
            stopping_rule="fixed",
            backend="numpy",
        )
        self.assertEqual(result.max_iterations, 2)
        self.assertEqual(result.directions_per_iteration, 20)
        self.assertEqual(result.direction_steps_requested, 40)
        self.assertEqual(result.direction_steps_completed, 40)
        self.assertEqual(result.iteration_direction_counts, [20, 20])
        self.assertEqual(result.iterations_completed, 2)
        self.assertEqual(result.full_iterations_completed, 2)
        self.assertFalse(result.final_iteration_partial)
        self.assertEqual(result.stopping_reason, "max_iterations")
        self.assertEqual(result.accepted_swaps_total, sum(result.swaps_per_iteration))
        self.assertEqual(
            result.selected_pairs_total,
            sum(result.proposal_pair_count_per_iteration),
        )

    def test_invalid_canonical_integer_values_are_rejected(self) -> None:
        for field in ("max_iterations", "directions_per_iteration"):
            for value in (0, -1, True, 1.5):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, "positive integer"):
                        _plan(**{field: value})

    def test_each_direction_updates_before_the_next_selection(self) -> None:
        x = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 3.0, 0.0],
            ]
        )
        y = x[[1, 0, 3, 2]].copy()
        observed_sigma: list[np.ndarray] = []
        proposed_pairs = (
            np.array([[0, 1]], dtype=int),
            np.array([[2, 3]], dtype=int),
        )
        empty_pairs = np.empty((0, 2), dtype=int)

        def select_pairs(
            _entry: object,
            sigma: np.ndarray,
            **_kwargs: object,
        ) -> tuple[np.ndarray, float]:
            observed_sigma.append(sigma.copy())
            index = len(observed_sigma) - 1
            return (
                proposed_pairs[index] if index < len(proposed_pairs) else empty_pairs,
                0.0,
            )

        with mock.patch.object(
            swap_ot,
            "sliced_1d_precomputed_mutual_best_order_r3_pairs",
            side_effect=select_pairs,
        ):
            result = swap_ot.stochastic_ot_swap(
                x,
                y,
                max_iterations=1,
                directions_per_iteration=20,
                init="identity",
                random_state=200,
                stopping_rule="fixed",
                backend="numpy",
            )

        self.assertEqual(len(observed_sigma), 20)
        np.testing.assert_array_equal(observed_sigma[0], np.arange(4))
        np.testing.assert_array_equal(observed_sigma[1], np.array([1, 0, 2, 3]))
        np.testing.assert_array_equal(result.sigma, np.array([1, 0, 3, 2]))
        self.assertEqual(result.swaps_per_iteration, [2])
        self.assertLess(result.accepted_delta_sum_per_iteration[0], 0.0)

    def test_generic_stationarity_stops_at_a_complete_iteration(self) -> None:
        x, y = _clouds(24)
        result = swap_ot.stochastic_ot_swap(
            x,
            y,
            max_iterations=3,
            directions_per_iteration=20,
            init_policy="random",
            random_state=200,
            stopping_rule="stationarity",
            stationarity_threshold=2.0,
            stationarity_warmup_epoch=1,
            stationarity_ema_decay=0.0,
            stationarity_patience=1,
            backend="numpy",
        )

        self.assertEqual(result.stopping_reason, "stationarity")
        self.assertEqual(result.stopping_iteration, 1)
        self.assertEqual(result.direction_steps_completed, 20)
        self.assertEqual(result.iteration_direction_counts, [20])
        self.assertEqual(result.stationarity_threshold, 2.0)

    def test_final_cost_audit_is_explicit_and_does_not_change_trajectory(
        self,
    ) -> None:
        x, y = _clouds(32)
        original_compute = swap_ot._compute_total_cost
        with mock.patch.object(
            swap_ot,
            "_compute_total_cost",
            wraps=original_compute,
        ) as default_compute:
            default = swap_ot.stochastic_ot_swap(
                x,
                y,
                max_iterations=2,
                directions_per_iteration=20,
                init_policy="random",
                random_state=200,
                stopping_rule="fixed",
                backend="numpy",
            )
        self.assertEqual(default_compute.call_count, 1)
        self.assertIsNone(default.recomputed_final_cost)
        self.assertEqual(default.accumulated_cost_error, 0.0)

        with mock.patch.object(
            swap_ot,
            "_compute_total_cost",
            wraps=original_compute,
        ) as audited_compute:
            audited = swap_ot.stochastic_ot_swap(
                x,
                y,
                max_iterations=2,
                directions_per_iteration=20,
                init_policy="random",
                random_state=200,
                stopping_rule="fixed",
                backend="numpy",
                recompute_final_cost=True,
            )
        self.assertEqual(audited_compute.call_count, 2)
        np.testing.assert_array_equal(default.sigma, audited.sigma)
        self.assertEqual(default.swaps_per_iteration, audited.swaps_per_iteration)
        self.assertEqual(
            default.proposal_pair_count_per_iteration,
            audited.proposal_pair_count_per_iteration,
        )
        self.assertEqual(default.history, audited.history)
        expected = swap_ot.compute_total_cost(x, y, audited.sigma)
        self.assertEqual(audited.recomputed_final_cost, expected)
        self.assertEqual(
            audited.accumulated_cost_error,
            abs(expected - audited.final_cost),
        )


class IterationAggregateStoppingRuleTests(unittest.TestCase):
    @staticmethod
    def _state(
        *,
        iteration: int,
        costs: list[float],
        zero_streak: int,
        swaps: int,
        delta: float,
        max_iterations: int = 8,
    ) -> StoppingState:
        return StoppingState(
            epoch=iteration,
            max_epochs=max_iterations,
            num_points=100,
            current_cost=costs[-1],
            zero_swap_streak=zero_streak,
            swaps_this_epoch=swaps,
            accepted_delta_sum=delta,
        )

    def test_fixed_and_target_boundaries(self) -> None:
        fixed = build_stopping_rule(
            stopping_rule="fixed",
            target_cost=None,
            legacy_patience=20,
            legacy_min_epochs=10,
        )
        decision = fixed.update(
            self._state(
                iteration=1,
                costs=[100.0, 90.0],
                zero_streak=0,
                swaps=10,
                delta=-10.0,
            )
        )
        self.assertFalse(decision.stop)
        self.assertEqual(fixed.final_reason(3, 3), "max_epochs")

        target = build_stopping_rule(
            stopping_rule="fixed",
            target_cost=90.0,
            legacy_patience=20,
            legacy_min_epochs=10,
        )
        decision = target.update(
            self._state(
                iteration=1,
                costs=[100.0, 90.0],
                zero_streak=0,
                swaps=10,
                delta=-10.0,
            )
        )
        self.assertTrue(decision.stop)
        self.assertEqual(decision.reason, "target_cost")

    def test_zero_swap_uses_the_whole_iteration_aggregate(self) -> None:
        stopper = build_stopping_rule(
            stopping_rule="legacy_zero_swap",
            target_cost=None,
            legacy_patience=2,
            legacy_min_epochs=1,
        )
        first = stopper.update(
            self._state(
                iteration=1,
                costs=[100.0, 100.0],
                zero_streak=1,
                swaps=0,
                delta=0.0,
            )
        )
        self.assertFalse(first.stop)
        mixed = stopper.update(
            self._state(
                iteration=2,
                costs=[100.0, 100.0, 99.0],
                zero_streak=0,
                swaps=1,
                delta=-1.0,
            )
        )
        self.assertFalse(mixed.stop)
        final = stopper.update(
            self._state(
                iteration=4,
                costs=[100.0, 99.0, 99.0, 99.0],
                zero_streak=2,
                swaps=0,
                delta=0.0,
            )
        )
        self.assertTrue(final.stop)
        self.assertEqual(final.reason, "legacy_zero_swap_patience")

    def test_stationarity_uses_iteration_totals_once_per_checkpoint(self) -> None:
        stopper = build_stopping_rule(
            stopping_rule="stationarity",
            target_cost=None,
            stationarity_threshold=0.5,
            stationarity_warmup_epoch=1,
            stationarity_ema_decay=0.0,
            stationarity_patience=1,
            legacy_patience=20,
            legacy_min_epochs=10,
        )
        warmup = stopper.update(
            self._state(
                iteration=1,
                costs=[100.0, 90.0],
                zero_streak=0,
                swaps=10,
                delta=-10.0,
            )
        )
        self.assertFalse(warmup.stop)
        self.assertAlmostEqual(float(warmup.diagnostics["rho_t"]), 0.1)
        self.assertNotIn("stationarity_mode", warmup.diagnostics)
        quiet = stopper.update(
            self._state(
                iteration=2,
                costs=[100.0, 90.0, 90.0],
                zero_streak=1,
                swaps=0,
                delta=0.0,
            )
        )
        self.assertTrue(quiet.stop)
        self.assertEqual(quiet.reason, "stationarity")

    def test_stationarity_updates_diagnostics_before_target_return(self) -> None:
        stopper = build_stopping_rule(
            stopping_rule="stationarity",
            target_cost=90.0,
            stationarity_threshold=0.5,
            stationarity_warmup_epoch=1,
            stationarity_ema_decay=0.0,
            stationarity_patience=1,
            legacy_patience=20,
            legacy_min_epochs=10,
        )
        decision = stopper.update(
            self._state(
                iteration=1,
                costs=[100.0, 90.0],
                zero_streak=0,
                swaps=10,
                delta=-10.0,
            )
        )
        self.assertTrue(decision.stop)
        self.assertEqual(decision.reason, "target_cost")
        self.assertAlmostEqual(float(decision.diagnostics["rho_t"]), 0.1)
        self.assertEqual(decision.diagnostics["stopping_reason"], "target_cost")

    def test_generic_stationarity_defaults_remain_numerically_frozen(self) -> None:
        stopper = build_stopping_rule(
            stopping_rule="stationarity",
            target_cost=None,
            legacy_patience=20,
            legacy_min_epochs=10,
        )
        self.assertEqual(float(stopper.threshold), 0.02)
        self.assertEqual(int(stopper.warmup_epoch), 50)
        self.assertEqual(float(stopper.ema_decay), 0.9)
        self.assertEqual(int(stopper.patience), 1)
        self.assertFalse(hasattr(stopper, "mode"))

    def test_only_supported_rule_names_remain_without_presets(self) -> None:
        self.assertEqual(
            stopping_rules.STOPPING_RULES,
            ("legacy_zero_swap", "fixed", "stationarity"),
        )
        self.assertFalse(
            hasattr(stopping_rules, "STATIONARITY_MODE_PRESETS")
        )


@unittest.skipUnless(
    torch is not None and torch.cuda.is_available() and swap_ot._triton is not None,
    "CUDA and Triton are required",
)
class CudaCanonicalIterationTests(unittest.TestCase):
    def test_fixed_budget_buffers_iteration_checkpoints(self) -> None:
        x, y = _clouds(64)
        result = swap_ot.stochastic_ot_swap(
            x,
            y,
            max_iterations=2,
            directions_per_iteration=20,
            init_policy="random",
            random_state=200,
            stopping_rule="fixed",
            backend="cuda",
            device="cuda",
        )

        self.assertEqual(result.direction_steps_completed, 40)
        self.assertEqual(result.iteration_direction_counts, [20, 20])
        self.assertEqual(result.scalar_sync_phases, 1)
        self.assertEqual(result.bookkeeping_d2h_transfers, 2)
        self.assertEqual(result.accepted_swaps_total, sum(result.swaps_per_iteration))
        self.assertEqual(
            result.selected_pairs_total,
            sum(result.proposal_pair_count_per_iteration),
        )
        np.testing.assert_array_equal(np.sort(result.sigma), np.arange(len(x)))
        recomputed = swap_ot.compute_total_cost(x, y, result.sigma)
        self.assertAlmostEqual(result.final_cost, recomputed, delta=1.0e-9)

    def test_cuda_final_cost_audit_is_explicit(self) -> None:
        x, y = _clouds(64)
        original_compute = swap_ot._torch_compute_total_cost
        kwargs = {
            "max_iterations": 1,
            "directions_per_iteration": 20,
            "init_policy": "random",
            "random_state": 200,
            "stopping_rule": "fixed",
            "backend": "cuda",
            "device": "cuda",
            "compute_dtype": "float32",
        }
        with mock.patch.object(
            swap_ot,
            "_torch_compute_total_cost",
            wraps=original_compute,
        ) as default_compute:
            default = swap_ot.stochastic_ot_swap(x, y, **kwargs)
        self.assertEqual(default_compute.call_count, 1)
        self.assertIsNone(default.recomputed_final_cost)
        self.assertEqual(default.accumulated_cost_error, 0.0)

        with mock.patch.object(
            swap_ot,
            "_torch_compute_total_cost",
            wraps=original_compute,
        ) as audited_compute:
            audited = swap_ot.stochastic_ot_swap(
                x,
                y,
                recompute_final_cost=True,
                **kwargs,
            )
        self.assertEqual(audited_compute.call_count, 2)
        np.testing.assert_array_equal(default.sigma, audited.sigma)
        self.assertEqual(default.swaps_per_iteration, audited.swaps_per_iteration)
        self.assertEqual(
            default.proposal_pair_count_per_iteration,
            audited.proposal_pair_count_per_iteration,
        )
        self.assertIsInstance(audited.recomputed_final_cost, float)

    def test_supported_rules_stop_only_after_a_complete_iteration(self) -> None:
        ordinary_x, ordinary_y = _clouds(64)
        zero_x = np.arange(64 * 3, dtype=np.float64).reshape(64, 3) / 100.0
        cases = (
            (
                "target",
                ordinary_x,
                ordinary_y,
                {"stopping_rule": "fixed", "target_cost": 1.0e300},
                "target_cost",
            ),
            (
                "zero_swap",
                zero_x,
                zero_x.copy(),
                {
                    "init_policy": "sliced_1d",
                    "stopping_rule": "legacy_zero_swap",
                    "patience": 1,
                    "min_epochs": 1,
                },
                "legacy_zero_swap_patience",
            ),
            (
                "stationarity",
                ordinary_x,
                ordinary_y,
                {
                    "stopping_rule": "stationarity",
                    "stationarity_threshold": 2.0,
                    "stationarity_warmup_epoch": 1,
                    "stationarity_ema_decay": 0.0,
                    "stationarity_patience": 1,
                },
                "stationarity",
            ),
        )
        for name, x, y, overrides, expected_reason in cases:
            with self.subTest(case=name):
                kwargs: dict[str, object] = {
                    "max_iterations": 3,
                    "directions_per_iteration": 20,
                    "init_policy": "random",
                    "random_state": 200,
                    "backend": "cuda",
                    "device": "cuda",
                }
                kwargs.update(overrides)
                result = swap_ot.stochastic_ot_swap(x, y, **kwargs)
                self.assertEqual(result.stopping_reason, expected_reason)
                self.assertEqual(result.stopping_iteration, 1)
                self.assertEqual(result.direction_steps_completed, 20)
                self.assertEqual(result.iteration_direction_counts, [20])
                self.assertEqual(result.scalar_sync_phases, 1)
                self.assertEqual(result.bookkeeping_d2h_transfers, 2)


if __name__ == "__main__":
    unittest.main()
