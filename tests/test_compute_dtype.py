from __future__ import annotations

from contextlib import ExitStack
from dataclasses import fields
import inspect
import unittest
from unittest import mock

import numpy as np

from swapot import _core as swap_ot
from swapot import _stopping as stopping_rules


try:
    import torch
except ImportError:  # pragma: no cover - optional production dependency
    torch = None


_CUDA_TRITON_AVAILABLE = bool(
    torch is not None
    and torch.cuda.is_available()
    and swap_ot._triton is not None
)


def _tie_free_clouds(
    n: int = 48,
    d: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(9182)
    row = np.arange(n, dtype=np.float64)[:, None]
    perturbation = np.arange(1, d + 1, dtype=np.float64)[None, :] * 1.0e-7
    x = rng.normal(size=(n, d)) + row * perturbation
    y = rng.normal(size=(n, d)) + 0.2 + row * (perturbation + 3.0e-7)
    return x, y


def _exact_clouds(n: int = 24) -> tuple[np.ndarray, np.ndarray]:
    index = np.arange(n, dtype=np.int64)
    x = np.column_stack((index, (7 * index) % n, (11 * index) % n)).astype(
        np.float64
    )
    y = x[np.roll(np.arange(n), 5)] + np.array([2.0, -3.0, 5.0])
    return x, y


_PREPARED_DIRECTIONS = np.vstack((np.eye(3), np.eye(3)))


class _PreparedDirectionSampler:
    def __init__(self, directions: np.ndarray = _PREPARED_DIRECTIONS) -> None:
        self.directions = np.asarray(directions, dtype=np.float64)
        self.position = 0
        self.observed_dtypes: list[str] = []

    def __call__(
        self,
        d: int,
        batch_size: int,
        _rng: np.random.Generator,
        *,
        compute_dtype: swap_ot.ComputeDType = swap_ot.DEFAULT_COMPUTE_DTYPE,
    ) -> np.ndarray:
        if d != self.directions.shape[1]:
            raise AssertionError(f"unexpected direction dimension {d}")
        end = self.position + batch_size
        if end > len(self.directions):
            raise AssertionError("prepared direction bank was exhausted")
        rows = self.directions[self.position : end].astype(
            compute_dtype,
            copy=True,
        )
        self.position = end
        self.observed_dtypes.append(str(rows.dtype))
        return rows


def _solver_kwargs(backend: str) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "max_iterations": 2,
        "directions_per_iteration": 3,
        "init": "random",
        "random_state": 200,
        "stopping_rule": "fixed",
        "backend": backend,
    }
    if backend == "cuda":
        kwargs["device"] = "cuda"
    return kwargs


class ComputeDTypeApiTests(unittest.TestCase):
    @unittest.skipUnless(torch is not None, "PyTorch is required")
    def test_large_torch_cost_helper_streams_tail_in_selected_dtype(self) -> None:
        assert torch is not None
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                x = torch.arange(21, dtype=dtype).reshape(7, 3)
                y = torch.flip(x, dims=(0,)).contiguous()
                sigma = torch.tensor([2, 0, 6, 5, 1, 4, 3], dtype=torch.long)
                reference = torch.sum((x - y[sigma]) ** 2)
                with (
                    mock.patch.object(
                        swap_ot,
                        "_CUDA_STREAMING_COST_THRESHOLD_ELEMENTS",
                        0,
                    ),
                    mock.patch.object(
                        swap_ot,
                        "_CUDA_STREAMING_COST_TARGET_BYTES",
                        24,
                    ),
                ):
                    streamed = swap_ot._torch_compute_total_cost(
                        torch,
                        x,
                        y,
                        sigma,
                    )
                self.assertEqual(streamed.dtype, dtype)
                self.assertEqual(float(streamed), float(reference))

    def test_existing_public_result_and_stopping_contracts_are_unchanged(
        self,
    ) -> None:
        self.assertEqual(len(fields(swap_ot.SwapOTResult)), 65)
        self.assertNotIn(
            "compute_dtype",
            {item.name for item in fields(swap_ot.SwapOTResult)},
        )
        self.assertEqual(
            tuple(inspect.signature(stopping_rules.build_stopping_rule).parameters),
            (
                "stopping_rule",
                "target_cost",
                "legacy_patience",
                "legacy_min_epochs",
                "stationarity_threshold",
                "stationarity_warmup_epoch",
                "stationarity_ema_decay",
                "stationarity_patience",
            ),
        )
        self.assertEqual(
            tuple(item.name for item in fields(stopping_rules.FixedEpochStoppingRule)),
            ("target_cost", "name"),
        )
        stopper = stopping_rules.build_stopping_rule(
            stopping_rule="fixed",
            target_cost=None,
            legacy_patience=1,
            legacy_min_epochs=0,
        )
        self.assertNotIn("_compute_dtype", vars(stopper))

    def test_default_matches_explicit_float64_exactly(self) -> None:
        x64, y64 = _tie_free_clouds()
        x = x64.astype(np.float32)
        y = y64.astype(np.float32)
        x_before = x.copy()
        y_before = y.copy()

        implicit = swap_ot.stochastic_ot_swap(
            x,
            y,
            **_solver_kwargs("numpy"),
        )
        explicit = swap_ot.stochastic_ot_swap(
            x,
            y,
            compute_dtype="float64",
            **_solver_kwargs("numpy"),
        )

        np.testing.assert_array_equal(implicit.sigma, explicit.sigma)
        np.testing.assert_array_equal(implicit.history, explicit.history)
        self.assertEqual(
            implicit.proposal_pair_count_per_iteration,
            explicit.proposal_pair_count_per_iteration,
        )
        self.assertEqual(
            implicit.swaps_per_iteration,
            explicit.swaps_per_iteration,
        )
        self.assertEqual(implicit.final_cost, explicit.final_cost)
        self.assertIsInstance(implicit.final_cost, float)
        self.assertTrue(
            all(isinstance(value, float) for value in implicit.history)
        )
        np.testing.assert_array_equal(x, x_before)
        np.testing.assert_array_equal(y, y_before)

    def test_invalid_dtype_and_post_conversion_nonfinite_values_are_rejected(
        self,
    ) -> None:
        x, y = _exact_clouds()
        with self.assertRaisesRegex(ValueError, "compute_dtype"):
            swap_ot.stochastic_ot_swap(
                x,
                y,
                compute_dtype="float16",  # type: ignore[arg-type]
                **_solver_kwargs("numpy"),
            )

        bad_x = x.copy()
        bad_x[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            swap_ot.stochastic_ot_swap(
                bad_x,
                y,
                compute_dtype="float32",
                **_solver_kwargs("numpy"),
            )

        overflowing = x.copy()
        overflowing[0, 0] = np.finfo(np.float64).max
        with self.assertRaisesRegex(ValueError, "finite"):
            swap_ot.stochastic_ot_swap(
                overflowing,
                y,
                compute_dtype="float32",
                **_solver_kwargs("numpy"),
            )

        with self.assertRaisesRegex(ValueError, "remain finite"):
            swap_ot._build_stopping_rule(
                stopping_rule="fixed",
                target_cost=np.finfo(np.float64).max,
                legacy_patience=1,
                legacy_min_epochs=0,
                compute_dtype="float32",
            )
        with self.assertRaisesRegex(ValueError, "valid ranges"):
            swap_ot._build_stopping_rule(
                stopping_rule="stationarity",
                target_cost=None,
                legacy_patience=1,
                legacy_min_epochs=0,
                stationarity_ema_decay=0.99999999,
                compute_dtype="float32",
            )
        with self.assertRaisesRegex(ValueError, "recompute_final_cost"):
            swap_ot.stochastic_ot_swap(
                x,
                y,
                recompute_final_cost="yes",  # type: ignore[arg-type]
                **_solver_kwargs("numpy"),
            )

    def test_explicit_float32_does_not_mutate_inputs(self) -> None:
        x64, y64 = _tie_free_clouds()
        for input_dtype in (np.float32, np.float64):
            with self.subTest(input_dtype=np.dtype(input_dtype).name):
                x = x64.astype(input_dtype)
                y = y64.astype(input_dtype)
                x_before = x.copy()
                y_before = y.copy()
                result = swap_ot.stochastic_ot_swap(
                    x,
                    y,
                    compute_dtype="float32",
                    **_solver_kwargs("numpy"),
                )

                self.assertIsInstance(result.initial_cost, float)
                self.assertIsInstance(result.final_cost, float)
                self.assertIsNone(result.recomputed_final_cost)
                self.assertEqual(result.accumulated_cost_error, 0.0)
                np.testing.assert_array_equal(x, x_before)
                np.testing.assert_array_equal(y, y_before)

    @unittest.skipIf(torch is None, "PyTorch is not installed")
    def test_cuda_float32_wrapper_restores_matmul_precision(self) -> None:
        assert torch is not None
        matmul_backend = torch.backends.cuda.matmul
        sentinel = object()

        if hasattr(matmul_backend, "fp32_precision"):
            attribute = "fp32_precision"
            guarded_value: object = "ieee"
        else:
            attribute = "allow_tf32"
            guarded_value = False
        original_value = getattr(matmul_backend, attribute)

        try:
            def successful_impl(
                *_args: object,
                **_kwargs: object,
            ) -> object:
                self.assertEqual(
                    getattr(matmul_backend, attribute),
                    guarded_value,
                )
                return sentinel

            with mock.patch.object(
                swap_ot,
                "_stochastic_ot_swap_sliced_owner_r3_cuda_impl",
                side_effect=successful_impl,
            ):
                output = swap_ot._stochastic_ot_swap_sliced_owner_r3_cuda(
                    np.empty((0, 0)),
                    np.empty((0, 0)),
                    compute_dtype="float32",
                )
            self.assertIs(output, sentinel)
            self.assertEqual(getattr(matmul_backend, attribute), original_value)

            with mock.patch.object(
                swap_ot,
                "_stochastic_ot_swap_sliced_owner_r3_cuda_impl",
                side_effect=RuntimeError("expected failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "expected failure"):
                    swap_ot._stochastic_ot_swap_sliced_owner_r3_cuda(
                        np.empty((0, 0)),
                        np.empty((0, 0)),
                        compute_dtype="float32",
                    )
            self.assertEqual(getattr(matmul_backend, attribute), original_value)
        finally:
            setattr(matmul_backend, attribute, original_value)


class ComputeDTypeKernelTests(unittest.TestCase):
    def test_float32_directions_are_drawn_directly_in_float32(self) -> None:
        class RecordingGenerator:
            def __init__(self) -> None:
                self.requested_dtypes: list[object] = []

            def standard_normal(
                self,
                size: object,
                dtype: object = np.float64,
            ) -> np.ndarray:
                self.requested_dtypes.append(dtype)
                return np.ones(size, dtype=dtype)

            def normal(self, size: object) -> np.ndarray:
                raise AssertionError("float32 path must not draw float64 normals")

        rng = RecordingGenerator()
        directions = swap_ot._sample_projection_direction_batch(
            3,
            2,
            rng,  # type: ignore[arg-type]
            compute_dtype="float32",
        )
        self.assertEqual(rng.requested_dtypes, [np.float32])
        self.assertEqual(directions.dtype, np.float32)

    def test_direction_sampling_is_reproducible_within_each_dtype(self) -> None:
        for compute_dtype, expected_dtype in (
            ("float64", np.float64),
            ("float32", np.float32),
        ):
            with self.subTest(compute_dtype=compute_dtype):
                first_rng = np.random.default_rng(200)
                second_rng = np.random.default_rng(200)
                first = swap_ot._sample_projection_direction_batch(
                    3,
                    11,
                    first_rng,
                    compute_dtype=compute_dtype,  # type: ignore[arg-type]
                )
                second = swap_ot._sample_projection_direction_batch(
                    3,
                    11,
                    second_rng,
                    compute_dtype=compute_dtype,  # type: ignore[arg-type]
                )
                self.assertEqual(first.dtype, expected_dtype)
                np.testing.assert_array_equal(first, second)
                np.testing.assert_array_equal(
                    first_rng.normal(size=17),
                    second_rng.normal(size=17),
                )

        grouped = [
            swap_ot._sample_projection_directions_for_budget(
                3,
                11,
                batch_size,
                np.random.default_rng(200),
                compute_dtype="float32",
            )
            for batch_size in (2, 5, 11)
        ]
        for directions in grouped:
            self.assertEqual(directions.dtype, np.float32)
            np.testing.assert_array_equal(directions, grouped[0])

    def test_projection_delta_cost_and_reductions_keep_float32(self) -> None:
        x64, y64 = _exact_clouds()
        x, y = swap_ot._validate_point_clouds(
            x64,
            y64,
            compute_dtype="float32",
        )
        sampler = _PreparedDirectionSampler(_PREPARED_DIRECTIONS[:3])
        projection = _PREPARED_DIRECTIONS[:3].astype(np.float32) @ x.T
        self.assertEqual(projection.dtype, np.float32)
        projection_dtypes: list[np.dtype] = []
        original_argsort = np.argsort

        def observing_argsort(
            values: np.ndarray,
            *args: object,
            **kwargs: object,
        ) -> np.ndarray:
            projection_dtypes.append(values.dtype)
            return original_argsort(values, *args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(
                    swap_ot,
                    "_sample_projection_direction_batch",
                    side_effect=sampler,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    swap_ot.np,
                    "argsort",
                    side_effect=observing_argsort,
                )
            )
            entries = swap_ot._make_sliced_fresh_direction_batch_entries(
                x,
                y,
                batch_size=3,
                rng=np.random.default_rng(200),
                compute_dtype="float32",
            )
        self.assertEqual(projection_dtypes, [np.dtype("float32")] * 2)
        _, disagreement = (
            swap_ot.sliced_1d_precomputed_mutual_best_order_r3_pairs(
                entries[0],
                np.arange(len(x), dtype=np.int64),
            )
        )
        self.assertIsInstance(disagreement, float)

        sigma = np.roll(np.arange(len(x), dtype=np.int64), 1)
        pairs = np.arange(6, dtype=np.int64).reshape(-1, 2)
        scalar_delta = swap_ot.pair_swap_delta(x, y, sigma, 0, 1)
        typed_scalar_delta = swap_ot._pair_swap_delta(x, y, sigma, 0, 1)
        deltas = swap_ot.pair_swap_deltas(x, y, sigma, pairs)
        cost = swap_ot.compute_total_cost(x, y, sigma)
        typed_cost = swap_ot._compute_total_cost(x, y, sigma)
        self.assertIsInstance(scalar_delta, float)
        self.assertIsInstance(typed_scalar_delta, np.float32)
        self.assertEqual(deltas.dtype, np.float32)
        self.assertIsInstance(cost, float)
        self.assertIsInstance(typed_cost, np.float32)
        self.assertEqual(x.nbytes * 2, x64.nbytes)
        self.assertEqual(y.nbytes * 2, y64.nbytes)

        controlled = np.array([-1.0e8, -1.0, -1.0], dtype=np.float32)
        with mock.patch.object(
            swap_ot,
            "pair_swap_deltas",
            return_value=controlled,
        ):
            accepted, negative, accepted_sum = (
                swap_ot._apply_disjoint_pair_swaps_vectorized_with_delta(
                    np.zeros((6, 3), dtype=np.float32),
                    np.zeros((6, 3), dtype=np.float32),
                    np.arange(6, dtype=np.int64),
                    pairs,
                )
            )
        self.assertEqual((accepted, negative), (3, 3))
        self.assertIsInstance(accepted_sum, np.float32)
        self.assertEqual(accepted_sum, np.sum(controlled, dtype=np.float32))

        empty_result = (
            swap_ot._apply_disjoint_pair_swaps_vectorized_with_delta(
                x,
                y,
                sigma.copy(),
                np.empty((0, 2), dtype=np.int64),
            )
        )
        self.assertEqual(empty_result[:2], (0, 0))
        self.assertIsInstance(empty_result[2], np.float32)


class ComputeDTypeTrajectoryTests(unittest.TestCase):
    def test_float32_stationarity_arithmetic_has_python_scalar_output(self) -> None:
        stopper = swap_ot._build_stopping_rule(
            stopping_rule="stationarity",
            target_cost=None,
            legacy_patience=1,
            legacy_min_epochs=0,
            stationarity_threshold=2.0,
            stationarity_warmup_epoch=1,
            stationarity_ema_decay=0.9,
            stationarity_patience=1,
            compute_dtype="float32",
        )
        decision = stopper.update(
            swap_ot.StoppingState(
                epoch=1,
                max_epochs=2,
                num_points=3,
                current_cost=3.0,
                zero_swap_streak=0,
                swaps_this_epoch=1,
                accepted_delta_sum=-1.0,
            )
        )
        scalar = np.float32
        rho = scalar(scalar(1) / scalar(3))
        decay = scalar(0.9)
        expected_bar = scalar(
            decay * scalar(0.0) + scalar(scalar(1.0) - decay) * rho
        )
        self.assertEqual(decision.diagnostics["rho_t"], float(rho))
        self.assertEqual(
            decision.diagnostics["rho_bar_t"],
            float(expected_bar),
        )
        self.assertIsInstance(decision.diagnostics["rho_t"], float)
        self.assertIsInstance(decision.diagnostics["rho_bar_t"], float)

    def test_float32_iteration_results_and_stationarity_are_typed(self) -> None:
        x, y = _exact_clouds()
        sampler = _PreparedDirectionSampler()
        observed_delta_dtypes: list[
            tuple[np.dtype, np.dtype, np.dtype]
        ] = []
        original_delta = swap_ot.pair_swap_deltas

        def wrapped_delta(
            x_arg: np.ndarray,
            y_arg: np.ndarray,
            sigma_arg: np.ndarray,
            pairs_arg: np.ndarray,
        ) -> np.ndarray:
            output = original_delta(x_arg, y_arg, sigma_arg, pairs_arg)
            observed_delta_dtypes.append(
                (x_arg.dtype, y_arg.dtype, output.dtype)
            )
            return output

        with ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(
                    swap_ot,
                    "_sample_projection_direction_batch",
                    side_effect=sampler,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    swap_ot,
                    "pair_swap_deltas",
                    side_effect=wrapped_delta,
                )
            )
            result = swap_ot.stochastic_ot_swap(
                x,
                y,
                compute_dtype="float32",
                **_solver_kwargs("numpy"),
            )
        repeat_sampler = _PreparedDirectionSampler()
        with mock.patch.object(
            swap_ot,
            "_sample_projection_direction_batch",
            side_effect=repeat_sampler,
        ):
            repeated = swap_ot.stochastic_ot_swap(
                x,
                y,
                compute_dtype="float32",
                **_solver_kwargs("numpy"),
            )

        np.testing.assert_array_equal(np.sort(result.sigma), np.arange(len(x)))
        self.assertEqual(result.sigma.dtype, np.int64)
        self.assertTrue(
            all(isinstance(value, int) for value in result.swaps_per_iteration)
        )
        self.assertTrue(
            all(
                isinstance(value, int)
                for value in result.proposal_pair_count_per_iteration
            )
        )
        np.testing.assert_array_equal(result.sigma, repeated.sigma)
        self.assertEqual(result.history, repeated.history)
        self.assertEqual(sampler.observed_dtypes, ["float32", "float32"])
        self.assertTrue(observed_delta_dtypes)
        self.assertTrue(
            all(
                values == (np.dtype("float32"),) * 3
                for values in observed_delta_dtypes
            )
        )
        self.assertFalse(hasattr(result, "compute_dtype"))
        self.assertEqual(result.iteration_direction_counts, [3, 3])
        self.assertEqual(result.direction_steps_completed, 6)
        self.assertLessEqual(
            float(np.max(np.diff(np.asarray(result.history)))),
            0.0,
        )
        for field in (
            "history",
            "iteration_history",
            "accepted_delta_sum_per_iteration",
            "cost_improvement_per_iteration",
            "relative_cost_improvement_per_iteration",
        ):
            self.assertTrue(
                all(
                    isinstance(value, float)
                    for value in getattr(result, field)
                ),
                msg=field,
            )
        for field in (
            "initial_cost",
            "final_cost",
            "accumulated_cost_error",
        ):
            self.assertIsInstance(getattr(result, field), float, msg=field)
        self.assertIsNone(result.recomputed_final_cost)
        self.assertEqual(result.accumulated_cost_error, 0.0)

        recomputed32 = swap_ot.compute_total_cost(
            x.astype(np.float32),
            y.astype(np.float32),
            result.sigma,
        )
        self.assertTrue(
            np.isclose(
                result.final_cost,
                recomputed32,
                rtol=2.0e-5,
                atol=1.0e-4,
            )
        )

        stationarity_sampler = _PreparedDirectionSampler(
            _PREPARED_DIRECTIONS[:3]
        )
        with mock.patch.object(
            swap_ot,
            "_sample_projection_direction_batch",
            side_effect=stationarity_sampler,
        ):
            stationarity = swap_ot.stochastic_ot_swap(
                x,
                y,
                max_iterations=2,
                directions_per_iteration=3,
                init="random",
                random_state=200,
                stopping_rule="stationarity",
                stationarity_threshold=2.0,
                stationarity_warmup_epoch=1,
                stationarity_ema_decay=0.0,
                stationarity_patience=1,
                compute_dtype="float32",
                backend="numpy",
            )
        self.assertEqual(stationarity.stopping_reason, "stationarity")
        diagnostics = stationarity.stopping_diagnostics_per_iteration[-1]
        for field in (
            "rho_t",
            "d_t",
            "rho_bar_t",
            "d_bar_t",
            "rho_bar_warmup",
            "d_bar_warmup",
            "stationarity_score",
            "stationarity_threshold",
            "stationarity_ema_decay",
            "accepted_delta_sum",
            "accepted_delta_sum_this_iteration",
        ):
            self.assertIsInstance(diagnostics[field], float, msg=field)
        self.assertEqual(
            diagnostics["stationarity_ema_decay"],
            float(np.float32(0.0)),
        )

    def test_float32_and_float64_endpoint_quality_is_close(self) -> None:
        x, y = _tie_free_clouds(79)
        direction_rng = np.random.default_rng(777)
        directions = direction_rng.normal(size=(60, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        independent_costs: dict[str, float] = {}
        for compute_dtype in ("float64", "float32"):
            sampler = _PreparedDirectionSampler(directions)
            with mock.patch.object(
                swap_ot,
                "_sample_projection_direction_batch",
                side_effect=sampler,
            ):
                result = swap_ot.stochastic_ot_swap(
                    x,
                    y,
                    max_iterations=3,
                    directions_per_iteration=20,
                    init="random",
                    random_state=200,
                    stopping_rule="fixed",
                    compute_dtype=compute_dtype,  # type: ignore[arg-type]
                    backend="numpy",
                )
            np.testing.assert_array_equal(np.sort(result.sigma), np.arange(len(x)))
            self.assertLessEqual(
                float(np.max(np.diff(np.asarray(result.history)))),
                0.0,
            )
            independent_costs[compute_dtype] = float(
                np.sum(
                    (x - y[result.sigma]) ** 2,
                    dtype=np.float64,
                )
            )
            self.assertTrue(
                np.isclose(
                    result.final_cost,
                    independent_costs[compute_dtype],
                    rtol=(2.0e-5 if compute_dtype == "float32" else 1.0e-12),
                    atol=(1.0e-4 if compute_dtype == "float32" else 1.0e-10),
                )
            )

        relative_difference = (
            independent_costs["float32"] - independent_costs["float64"]
        ) / independent_costs["float64"]
        self.assertLess(abs(relative_difference), 5.0e-4)



@unittest.skipUnless(
    _CUDA_TRITON_AVAILABLE,
    "CUDA and Triton are required",
)
class CudaComputeDTypeTests(unittest.TestCase):
    def test_triton_integer_and_floating_statistics_keep_separate_dtypes(
        self,
    ) -> None:
        assert torch is not None
        device = torch.device("cuda")
        for compute_dtype, torch_dtype in (
            ("float32", torch.float32),
            ("float64", torch.float64),
        ):
            with self.subTest(compute_dtype=compute_dtype):
                state = swap_ot._make_triton_r3_no_pack_state(
                    torch,
                    n=16,
                    device=device,
                    statistics_capacity=3,
                    floating_dtype=torch_dtype,
                )
                self.assertEqual(state.accepted_delta_sum.dtype, torch_dtype)
                self.assertEqual(state.selected_count.dtype, torch.int64)
                self.assertEqual(state.accepted_count.dtype, torch.int64)
                self.assertEqual(
                    state.selector.disagreement_count.dtype,
                    torch.int64,
                )

    def test_canonical_cuda_float32_uses_float32_through_triton(self) -> None:
        assert torch is not None
        x, y = _exact_clouds()
        numpy_sampler = _PreparedDirectionSampler()
        with mock.patch.object(
            swap_ot,
            "_sample_projection_direction_batch",
            side_effect=numpy_sampler,
        ):
            numpy_result = swap_ot.stochastic_ot_swap(
                x,
                y,
                compute_dtype="float32",
                **_solver_kwargs("numpy"),
            )

        sampler = _PreparedDirectionSampler()
        observed_dtypes: list[
            tuple[object, object, object, object, object]
        ] = []
        original_kernel = swap_ot._triton_r3_delta_accept_swap_no_pack

        def wrapped_kernel(torch_module: object, **kwargs: object) -> None:
            state = kwargs["state"]
            observed_dtypes.append(
                (
                    kwargs["x"].dtype,  # type: ignore[attr-defined]
                    kwargs["y"].dtype,  # type: ignore[attr-defined]
                    state.accepted_delta_sum.dtype,  # type: ignore[attr-defined]
                    state.selected_count.dtype,  # type: ignore[attr-defined]
                    state.accepted_count.dtype,  # type: ignore[attr-defined]
                )
            )
            original_kernel(torch_module, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(
                    swap_ot,
                    "_sample_projection_direction_batch",
                    side_effect=sampler,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    swap_ot,
                    "_triton_r3_delta_accept_swap_no_pack",
                    side_effect=wrapped_kernel,
                )
            )
            result = swap_ot.stochastic_ot_swap(
                x,
                y,
                compute_dtype="float32",
                **_solver_kwargs("cuda"),
            )

        self.assertTrue(observed_dtypes)
        self.assertTrue(
            all(
                values
                == (
                    torch.float32,
                    torch.float32,
                    torch.float32,
                    torch.int64,
                    torch.int64,
                )
                for values in observed_dtypes
            )
        )
        np.testing.assert_array_equal(np.sort(result.sigma), np.arange(len(x)))
        np.testing.assert_array_equal(result.sigma, numpy_result.sigma)
        self.assertEqual(
            result.proposal_pair_count_per_iteration,
            numpy_result.proposal_pair_count_per_iteration,
        )
        self.assertEqual(
            result.swaps_per_iteration,
            numpy_result.swaps_per_iteration,
        )
        self.assertEqual(result.iteration_direction_counts, [3, 3])
        self.assertEqual(result.scalar_sync_phases, 1)
        self.assertEqual(result.bookkeeping_d2h_transfers, 2)
        self.assertIsInstance(result.final_cost, float)
        self.assertIsNone(result.recomputed_final_cost)
        self.assertEqual(result.accumulated_cost_error, 0.0)
        self.assertLessEqual(
            float(np.max(np.diff(np.asarray(result.history)))),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
