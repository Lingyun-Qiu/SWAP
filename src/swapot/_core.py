"""Core implementation behind ``swapot.solve``.

Start at ``stochastic_ot_swap`` for input validation, backend dispatch,
and the NumPy solve loop. The CUDA path uses
``_stochastic_ot_swap_sliced_owner_r3_cuda_impl``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Literal, Optional, Sequence, Tuple
import warnings

import numpy as np

from ._stopping import (
    DEFAULT_STOPPING_RULE,
    StoppingRuleName,
    StoppingState,
    _build_stopping_rule,
    build_stopping_rule,
)

try:  # Optional; required only by the production CUDA backend.
    import triton as _triton
    import triton.language as _tl
except ImportError:  # pragma: no cover - depends on optional Triton install.
    _triton = None
    _tl = None


Array = np.ndarray
PairCollection = Sequence[Tuple[int, int]] | Array
InitMode = Literal["identity", "random"]
InitPolicy = Literal["random", "sliced_1d"]
Backend = Literal["numpy", "cuda"]
BACKENDS: Tuple[str, ...] = ("numpy", "cuda")
ComputeDType = Literal["float64", "float32"]
COMPUTE_DTYPES: Tuple[ComputeDType, ...] = ("float64", "float32")
DEFAULT_COMPUTE_DTYPE: ComputeDType = "float64"
CudaControlMode = Literal[
    "fixed_budget",
    "iteration_controlled",
    "direction_controlled",
]
StoppingGranularity = Literal["direction", "iteration"]
STOPPING_GRANULARITIES: Tuple[StoppingGranularity, ...] = (
    "direction",
    "iteration",
)
DEFAULT_TRITON_R3_BLOCK_SIZE = 256
_TRITON_DELTA_FLOAT32_LOW_DIM_MAX = 64
_TRITON_DELTA_FLOAT32_LOW_DIM_BLOCK_N = 128
_TRITON_DELTA_FLOAT32_MID_DIM_MAX = 128
_TRITON_DELTA_FLOAT32_MID_DIM_BLOCK_N = 32
_TRITON_DELTA_FLOAT64_LOW_DIM_MAX = 32
_TRITON_DELTA_FLOAT64_LOW_DIM_BLOCK_N = 64
_TRITON_DELTA_HIGH_DIM_BLOCK_N = 8
_TRITON_DELTA_BLOCK_N_OVERRIDE: Optional[int] = None
_TRITON_R3_BLOCK_SIZE_OVERRIDE: Optional[int] = None
_CUDA_PROJECTION_BATCH_SIZE_OVERRIDE: Optional[int] = None
_CUDA_STATISTICS_FLUSH_ITERATIONS_OVERRIDE: Optional[int] = None
_CUDA_GRAPH_ENABLED_OVERRIDE: Optional[bool] = None
DEFAULT_DIRECTION_BATCH_SIZE = 20
DEFAULT_NUM_EPOCHS = 1000
_CUDA_STREAMING_COST_THRESHOLD_ELEMENTS = 1 << 28
_CUDA_STREAMING_COST_TARGET_BYTES = 128 << 20
_CUDA_PROJECTION_BATCH_TARGET_ELEMENTS = 40 * 131_072
_CUDA_PROJECTION_BATCH_MAX = 160
_CUDA_PROJECTION_WORKSPACE_CAP_BYTES = 3 << 30
_CUDA_PROJECTION_WORKSPACE_MEMORY_FRACTION = 0.10
_CUDA_STATISTICS_BUFFER_TARGET_BYTES = 1 << 20
_CUDA_STATISTICS_FLUSH_MAX_ITERATIONS = 1024
_CUDA_GRAPH_MIN_ITERATIONS = 10
_CUDA_GRAPH_MIN_PREPARED_ITERATIONS = 4
_CUDA_GRAPH_REDUCTION_TILE = 512
_CUDA_GRAPH_WORK_UNITS_PER_SM = 16
# Compatibility alias for callers which imported the historical constant.
DEFAULT_SLICED_FRESH_DIRECTION_BATCH_FALLBACK_SIZE = DEFAULT_DIRECTION_BATCH_SIZE
INIT_POLICY_COMPLEXITY: Dict[InitPolicy, str] = {
    "random": "O(N)",
    "sliced_1d": "O(N log N)",
}
@dataclass
class SwapOTResult:
    """Assignment and diagnostics returned by ``swapot.solve``.

    ``sigma[i]`` is the target row assigned to source row ``i``.
    ``iteration_history`` contains the initial cost and one cost per completed
    iteration. Use ``iterations_completed`` and ``direction_steps_completed``
    for the counts at those two levels.

    The legacy ``epochs_run`` and ``stopping_epoch`` counters count individual
    projection directions. Per-epoch lists record diagnostics in the internal
    direction mode.

    On CUDA, ``iteration_runtime_per_iteration`` can contain times averaged
    across iterations that share a synchronization checkpoint.
    """

    sigma: Array
    cost: float
    initial_cost: float
    final_cost: float
    history: List[float]
    swaps_per_epoch: List[int]
    epochs_run: int
    initialization_runtime: float
    descent_runtime: float
    total_runtime: float
    init_policy: str
    proposal_disagreement_fraction: List[float]
    negative_delta_fraction: List[float]
    accepted_fraction: List[float]
    pairing_mode_per_epoch: List[str]
    sliced_fresh_direction_batch_size: int
    sliced_fresh_direction_batches_built: int
    proposal_pair_count_per_epoch: List[int]
    epoch_runtime_per_epoch: List[float]
    cost_improvement_per_epoch: List[float]
    relative_cost_improvement_per_epoch: List[float]
    stopping_diagnostics_per_epoch: List[Dict[str, object]]
    stopping_rule: str
    stopping_reason: str
    stopping_epoch: int
    target_cost: Optional[float]
    stationarity_threshold: Optional[float]
    stationarity_warmup_epoch: Optional[int]
    stationarity_ema_decay: Optional[float]
    stationarity_patience: Optional[int]
    backend: str = "numpy"
    device: str = "cpu"
    recomputed_final_cost: Optional[float] = None
    accumulated_cost_error: float = 0.0
    # One historical epoch is one sequential direction step.  The clearer
    # fields below make the projection/sorting batch (a "round") explicit
    # without changing the meaning of epochs_run or any per-epoch history.
    direction_steps_completed: int = 0
    direction_batch_size: int = DEFAULT_DIRECTION_BATCH_SIZE
    rounds_started: int = 0
    full_rounds_completed: int = 0
    # A synchronization phase is a host checkpoint. Integer counts and the
    # selected-dtype floating statistic use separate asynchronous D2H copies
    # followed by one synchronization.
    scalar_sync_phases: int = 0
    bookkeeping_d2h_transfers: int = 0
    epoch_runtime_granularity: str = "direction_step"
    round_runtime_per_round: List[float] = field(default_factory=list)
    # Public iteration reporting.  A direction remains the atomic update;
    # iteration histories are populated only by iteration-oriented execution.
    direction_steps_requested: int = 0
    max_iterations: int = 0
    directions_per_iteration: int = DEFAULT_DIRECTION_BATCH_SIZE
    iterations_started: int = 0
    iterations_completed: int = 0
    full_iterations_completed: int = 0
    final_iteration_partial: bool = False
    directions_in_final_iteration: int = 0
    selected_pairs_total: int = 0
    accepted_swaps_total: int = 0
    runtime_granularity: str = "direction"
    history_granularity: str = "direction"
    stopping_granularity: str = "direction"
    stopping_iteration: int = 0
    iteration_history: List[float] = field(default_factory=list)
    iteration_direction_counts: List[int] = field(default_factory=list)
    swaps_per_iteration: List[int] = field(default_factory=list)
    proposal_pair_count_per_iteration: List[int] = field(default_factory=list)
    accepted_delta_sum_per_iteration: List[float] = field(default_factory=list)
    cost_improvement_per_iteration: List[float] = field(default_factory=list)
    relative_cost_improvement_per_iteration: List[float] = field(
        default_factory=list
    )
    stopping_diagnostics_per_iteration: List[Dict[str, object]] = field(
        default_factory=list
    )
    iteration_runtime_per_iteration: List[float] = field(default_factory=list)


@dataclass(frozen=True)
class _ExecutionPlan:
    direction_steps: int
    max_iterations: int
    directions_per_iteration: int
    stopping_granularity: StoppingGranularity
    canonical_iterations: bool


@dataclass(frozen=True)
class _CudaHardwareInfo:
    name: str
    total_memory_bytes: int
    multiprocessor_count: int
    compute_capability: Tuple[int, int]


@dataclass(frozen=True)
class _CudaExecutionPolicy:
    """Private hardware execution choices; none changes SwapOT semantics.

    ``n_d`` is the projection/sort direction batch, ``b_selector`` is the R3
    launch width, ``b_delta`` is the exact-delta ``BLOCK_N``, and ``q_flush``
    is the number of semantic iterations buffered before a host checkpoint.
    ``g_graph`` is the graph replay width. Graph execution is eligible only for
    canonical iteration control and does not change any other policy field.
    """

    n_d: int
    b_selector: int
    b_delta: int
    q_flush: int
    g_graph: int
    control_mode: CudaControlMode
    graph_enabled: bool = False


def _positive_integer(name: str, value: object) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer.")
    try:
        converted = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    try:
        exact = bool(converted == value)
    except Exception:
        exact = False
    if not exact or converted <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return converted


def _resolve_execution_plan(
    *,
    num_epochs: Optional[int],
    max_epochs: Optional[int],
    max_iterations: Optional[int],
    directions_per_iteration: Optional[int],
    direction_batch_size: Optional[int],
    sliced_fresh_direction_batch_size: Optional[int],
    stopping_granularity: Optional[StoppingGranularity],
) -> _ExecutionPlan:
    canonical_budget_requested = max_iterations is not None
    if canonical_budget_requested:
        legacy_num_epochs = (
            None
            if num_epochs is None
            else _positive_integer("num_epochs", num_epochs)
        )
        legacy_max_epochs = (
            None
            if max_epochs is None
            else _positive_integer("max_epochs", max_epochs)
        )
    elif max_epochs is not None:
        # Preserve the historical override: an explicit max_epochs replaces
        # num_epochs before the legacy path validates its effective budget.
        legacy_num_epochs = None
        legacy_max_epochs = _positive_integer("max_epochs", max_epochs)
    else:
        legacy_num_epochs = (
            None
            if num_epochs is None
            else _positive_integer("num_epochs", num_epochs)
        )
        legacy_max_epochs = None
    legacy_direction_budget = (
        legacy_max_epochs
        if legacy_max_epochs is not None
        else legacy_num_epochs
    )

    canonical_directions = (
        None
        if directions_per_iteration is None
        else _positive_integer(
            "directions_per_iteration", directions_per_iteration
        )
    )
    legacy_batch = (
        None
        if direction_batch_size is None
        else _positive_integer("direction_batch_size", direction_batch_size)
    )
    historical_batch = (
        None
        if sliced_fresh_direction_batch_size is None
        else _positive_integer(
            "sliced_fresh_direction_batch_size",
            sliced_fresh_direction_batch_size,
        )
    )
    if (
        legacy_batch is not None
        and historical_batch is not None
        and legacy_batch != historical_batch
    ):
        raise ValueError(
            "direction_batch_size and its compatibility alias "
            "sliced_fresh_direction_batch_size must match when both are set."
        )
    resolved_legacy_batch = (
        legacy_batch if legacy_batch is not None else historical_batch
    )
    if (
        canonical_directions is not None
        and resolved_legacy_batch is not None
        and canonical_directions != resolved_legacy_batch
    ):
        raise ValueError(
            "directions_per_iteration and direction_batch_size must match "
            "when both are set."
        )
    resolved_directions = (
        canonical_directions
        if canonical_directions is not None
        else resolved_legacy_batch
    )
    if resolved_directions is None:
        resolved_directions = DEFAULT_DIRECTION_BATCH_SIZE

    canonical_max_iterations = (
        None
        if max_iterations is None
        else _positive_integer("max_iterations", max_iterations)
    )
    if canonical_max_iterations is not None:
        canonical_budget = canonical_max_iterations * resolved_directions
        conflicting_legacy_budgets = [
            value
            for value in (legacy_num_epochs, legacy_max_epochs)
            if value is not None and value != canonical_budget
        ]
        if conflicting_legacy_budgets:
            raise ValueError(
                "max_iterations * directions_per_iteration conflicts with "
                "the legacy direction-step budget num_epochs/max_epochs."
            )
        direction_steps = canonical_budget
    else:
        direction_steps = (
            DEFAULT_NUM_EPOCHS
            if legacy_direction_budget is None
            else legacy_direction_budget
        )
        canonical_max_iterations = int(
            math.ceil(direction_steps / resolved_directions)
        )

    if stopping_granularity is None:
        resolved_stopping_granularity: StoppingGranularity = (
            "iteration" if max_iterations is not None else "direction"
        )
    elif stopping_granularity not in STOPPING_GRANULARITIES:
        raise ValueError(
            "stopping_granularity must be 'direction' or 'iteration'."
        )
    else:
        resolved_stopping_granularity = stopping_granularity

    return _ExecutionPlan(
        direction_steps=direction_steps,
        max_iterations=canonical_max_iterations,
        directions_per_iteration=resolved_directions,
        stopping_granularity=resolved_stopping_granularity,
        canonical_iterations=max_iterations is not None,
    )


def _direction_mode_iterations_completed(
    direction_steps_completed: int,
    direction_steps_requested: int,
    directions_per_iteration: int,
) -> int:
    completed = direction_steps_completed // directions_per_iteration
    if (
        direction_steps_completed == direction_steps_requested
        and direction_steps_completed % directions_per_iteration
    ):
        completed += 1
    return completed


def _validate_compute_dtype(compute_dtype: str) -> ComputeDType:
    if compute_dtype not in COMPUTE_DTYPES:
        raise ValueError("compute_dtype must be 'float64' or 'float32'.")
    return compute_dtype  # type: ignore[return-value]


def _numpy_compute_dtype(compute_dtype: str) -> np.dtype:
    return np.dtype(_validate_compute_dtype(compute_dtype))


def _array_compute_dtype(values: Array) -> ComputeDType:
    return "float32" if np.dtype(values.dtype).name == "float32" else "float64"


def _compute_scalar(value: object, compute_dtype: str) -> np.floating:
    return _numpy_compute_dtype(compute_dtype).type(value)


def _relative_cost_improvement(
    improvement: object,
    previous_cost: object,
    compute_dtype: str,
) -> np.floating:
    scalar_type = _numpy_compute_dtype(compute_dtype).type
    improvement_value = scalar_type(improvement)
    previous_value = scalar_type(previous_cost)
    denominator = np.maximum(
        np.abs(previous_value),
        scalar_type(1.0e-15),
    )
    return scalar_type(improvement_value / denominator)


def _compute_ratio(
    numerator: object,
    denominator: object,
    compute_dtype: str,
) -> np.floating:
    scalar_type = _numpy_compute_dtype(compute_dtype).type
    return scalar_type(scalar_type(numerator) / scalar_type(denominator))


def _compute_total_cost(
    x: Array,
    y: Array,
    sigma: Array,
) -> np.floating:
    diff = x - y[sigma]
    return np.sum(diff * diff, dtype=diff.dtype)


def compute_total_cost(x: Array, y: Array, sigma: Array) -> float:
    diff = x - y[sigma]
    return float(np.sum(diff * diff))


# Input preparation and projection orders.


def _validate_initial_sigma(initial_sigma: object, n: int) -> Array:
    """Validate a caller-provided feasible assignment permutation."""
    candidate = np.asarray(initial_sigma)
    if candidate.shape != (n,):
        raise ValueError(
            f"initial_sigma must have shape {(n,)}, got {candidate.shape}."
        )
    if not np.issubdtype(candidate.dtype, np.integer):
        raise ValueError("initial_sigma must have an integer dtype.")
    if np.any(candidate < 0) or np.any(candidate >= n):
        raise ValueError("initial_sigma contains an out-of-range index.")
    if np.unique(candidate).size != n:
        raise ValueError("initial_sigma must be a one-to-one permutation.")
    return np.ascontiguousarray(candidate, dtype=np.int64)


def _validate_initial_direction(
    initial_direction: object,
    d: int,
    *,
    compute_dtype: ComputeDType = DEFAULT_COMPUTE_DTYPE,
) -> Array:
    """Validate and normalize a caller-provided sliced-1D direction."""
    candidate = np.asarray(initial_direction)
    if candidate.shape != (d,):
        raise ValueError(
            f"initial_direction must have shape {(d,)}, got {candidate.shape}."
        )

    numpy_dtype = _numpy_compute_dtype(compute_dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        direction = np.array(
            candidate,
            dtype=numpy_dtype,
            copy=True,
            order="C",
        )
    if not np.all(np.isfinite(direction)):
        raise ValueError(
            "initial_direction must remain finite after conversion to "
            "compute_dtype."
        )

    scale = np.max(np.abs(direction))
    if scale == 0.0:
        raise ValueError("initial_direction must be nonzero.")
    scaled_direction = direction / scale
    norm = np.linalg.norm(scaled_direction)
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("initial_direction must have a finite nonzero norm.")
    return np.ascontiguousarray(scaled_direction / norm, dtype=numpy_dtype)


def _validate_point_clouds(
    x: Array,
    y: Array,
    *,
    compute_dtype: ComputeDType = DEFAULT_COMPUTE_DTYPE,
) -> Tuple[Array, Array]:
    numpy_dtype = _numpy_compute_dtype(compute_dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        x = np.asarray(x, dtype=numpy_dtype)
        y = np.asarray(y, dtype=numpy_dtype)

    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must both be 2D arrays of shape (n, d).")
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape.")
    if x.shape[0] < 2:
        raise ValueError("Need at least two points to perform swaps.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError(
            "x and y must remain finite after conversion to compute_dtype."
        )

    return x, y


def validate_point_clouds(x: Array, y: Array) -> Tuple[Array, Array]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must both be 2D arrays of shape (n, d).")
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape.")
    if x.shape[0] < 2:
        raise ValueError("Need at least two points to perform swaps.")

    return x, y


def initialize_permutation(
    n: int,
    rng: np.random.Generator,
    init: InitMode = "identity",
) -> Array:
    if init == "identity":
        return np.arange(n, dtype=int)
    if init == "random":
        return rng.permutation(n)
    raise ValueError("init must be either 'identity' or 'random'.")


def _random_unit_direction(
    d: int,
    rng: np.random.Generator,
    *,
    compute_dtype: ComputeDType = DEFAULT_COMPUTE_DTYPE,
) -> Array:
    for _ in range(100):
        if compute_dtype == "float32":
            direction = rng.standard_normal(size=d, dtype=np.float32)
            norm = np.linalg.norm(direction)
        else:
            direction = rng.normal(size=d)
            norm = float(np.linalg.norm(direction))
        if norm > 0.0 and np.isfinite(norm):
            return direction / norm
    raise RuntimeError("Failed to draw a finite nonzero random direction.")


def random_unit_direction(d: int, rng: np.random.Generator) -> Array:
    return _random_unit_direction(
        d,
        rng,
        compute_dtype=DEFAULT_COMPUTE_DTYPE,
    )


def _sliced_1d_initial_permutation(
    x: Array,
    y: Array,
    rng: np.random.Generator,
    *,
    compute_dtype: ComputeDType = DEFAULT_COMPUTE_DTYPE,
    initial_direction: Optional[Array] = None,
) -> Array:
    if initial_direction is None:
        direction = _random_unit_direction(
            x.shape[1],
            rng,
            compute_dtype=compute_dtype,
        )
    else:
        direction = _validate_initial_direction(
            initial_direction,
            x.shape[1],
            compute_dtype=compute_dtype,
        )
    return _sliced_1d_permutation_from_direction(x, y, direction)


def _sliced_1d_permutation_from_direction(
    x: Array,
    y: Array,
    direction: Array,
) -> Array:
    x_order = np.argsort(x @ direction, kind="mergesort")
    y_order = np.argsort(y @ direction, kind="mergesort")

    sigma = np.empty(x.shape[0], dtype=int)
    sigma[x_order] = y_order
    return sigma


def sliced_1d_initial_permutation(
    x: Array,
    y: Array,
    rng: np.random.Generator,
    *,
    initial_direction: Optional[Array] = None,
) -> Array:
    return _sliced_1d_initial_permutation(
        x,
        y,
        rng,
        compute_dtype=DEFAULT_COMPUTE_DTYPE,
        initial_direction=initial_direction,
    )


def _build_initial_permutation(
    x: Array,
    y: Array,
    rng: np.random.Generator,
    init_policy: InitPolicy = "random",
    compute_dtype: ComputeDType = DEFAULT_COMPUTE_DTYPE,
    initial_direction: Optional[Array] = None,
    **kwargs: object,
) -> Array:
    """Build from point clouds already validated by the public solver entry."""
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise ValueError(
            f"Unsupported initialization keyword(s) for {init_policy!r}: {unknown}."
        )

    n = x.shape[0]

    if init_policy == "random":
        if initial_direction is not None:
            raise ValueError(
                "initial_direction requires init_policy='sliced_1d'."
            )
        return rng.permutation(n)
    if init_policy == "sliced_1d":
        return _sliced_1d_initial_permutation(
            x,
            y,
            rng,
            compute_dtype=compute_dtype,
            initial_direction=initial_direction,
        )
    raise ValueError("init_policy must be either 'random' or 'sliced_1d'.")


def build_initial_permutation(
    x: Array,
    y: Array,
    rng: np.random.Generator,
    init_policy: InitPolicy = "random",
    initial_direction: Optional[Array] = None,
    **kwargs: object,
) -> Array:
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise ValueError(
            f"Unsupported initialization keyword(s) for {init_policy!r}: {unknown}."
        )

    x, y = validate_point_clouds(x, y)
    n = x.shape[0]

    if init_policy == "random":
        if initial_direction is not None:
            raise ValueError(
                "initial_direction requires init_policy='sliced_1d'."
            )
        return rng.permutation(n)
    if init_policy == "sliced_1d":
        return sliced_1d_initial_permutation(
            x,
            y,
            rng,
            initial_direction=initial_direction,
        )
    raise ValueError("init_policy must be either 'random' or 'sliced_1d'.")


def _sample_projection_direction_batch(
    d: int,
    batch_size: int,
    rng: np.random.Generator,
    *,
    compute_dtype: ComputeDType = DEFAULT_COMPUTE_DTYPE,
) -> Array:
    if compute_dtype == "float32":
        directions = rng.standard_normal(
            size=(batch_size, d),
            dtype=np.float32,
        )
    else:
        directions = rng.normal(size=(batch_size, d))
    norms = np.linalg.norm(directions, axis=1)
    while np.any(norms == 0.0):
        zero_rows = norms == 0.0
        redraw_shape = (int(np.sum(zero_rows)), d)
        if compute_dtype == "float32":
            directions[zero_rows] = rng.standard_normal(
                size=redraw_shape,
                dtype=np.float32,
            )
        else:
            directions[zero_rows] = rng.normal(size=redraw_shape)
        norms = np.linalg.norm(directions, axis=1)
    return directions / norms[:, None]


def _sample_projection_directions_for_budget(
    d: int,
    num_direction_steps: int,
    batch_size: int,
    rng: np.random.Generator,
    *,
    compute_dtype: ComputeDType = DEFAULT_COMPUTE_DTYPE,
) -> Array:
    """Sample exactly the direction rows consumed by a fixed step budget."""
    return np.vstack(
        [
            _sample_projection_direction_batch(
                d,
                min(batch_size, num_direction_steps - batch_start),
                rng,
                compute_dtype=compute_dtype,
            )
            for batch_start in range(0, num_direction_steps, batch_size)
        ]
    )


@dataclass
class SlicedDirectionBankEntry:
    x_order: Array
    y_order: Array
    tau: Array


@dataclass
class SlicedFreshDirectionBatchState:
    x: Array
    y: Array
    rng: np.random.Generator
    batch_size: int
    source_indices: Optional[Array] = None
    inv_sigma_buffer: Optional[Array] = None
    used_buffer: Optional[Array] = None
    pair_buffer: Optional[Array] = None
    edge_pos_buffer: Optional[Array] = None
    best_pos_buffer: Optional[Array] = None
    remaining_buffer: Optional[Array] = None
    selected_mask_buffer: Optional[Array] = None
    selected_positions_buffer: Optional[Array] = None
    entries: List[SlicedDirectionBankEntry] = field(default_factory=list)
    position: int = 0
    batches_built: int = 0
    # Canonical iteration execution prepares only the directions that can be
    # consumed by the remaining public budget.  Legacy direction execution
    # leaves this unset and retains its historical full-batch preparation.
    directions_remaining: Optional[int] = None


def _build_sliced_direction_order_entry(
    x_order: Array,
    y_order: Array,
) -> SlicedDirectionBankEntry:
    tau = np.empty_like(y_order)
    tau[x_order] = y_order
    return SlicedDirectionBankEntry(
        x_order=x_order,
        y_order=y_order,
        tau=tau,
    )


def _make_sliced_fresh_direction_batch_entries(
    x: Array,
    y: Array,
    *,
    batch_size: int,
    rng: np.random.Generator,
    compute_dtype: ComputeDType,
) -> List[SlicedDirectionBankEntry]:
    if batch_size <= 0:
        raise ValueError("sliced_fresh_direction_batch_size must be positive.")

    if compute_dtype == DEFAULT_COMPUTE_DTYPE:
        directions = _sample_projection_direction_batch(
            x.shape[1],
            batch_size,
            rng,
        )
    else:
        directions = _sample_projection_direction_batch(
            x.shape[1],
            batch_size,
            rng,
            compute_dtype=compute_dtype,
        )

    # [B, d] @ [d, N] directly materializes the row-major [B, N] layout used
    # by both argsort(axis=1) and the sequential per-direction update loop.  It
    # is the transpose-equivalent of X @ directions.T without an [N, B] ->
    # [B, N] copy in the hot path.
    x_proj = directions @ x.T
    y_proj = directions @ y.T

    x_orders = np.argsort(x_proj, axis=1)
    y_orders = np.argsort(y_proj, axis=1)

    entries = [
        _build_sliced_direction_order_entry(
            x_orders[index],
            y_orders[index],
        )
        for index in range(batch_size)
    ]
    return entries


def make_sliced_fresh_direction_batch_entries(
    x: Array,
    y: Array,
    *,
    batch_size: int,
    rng: np.random.Generator,
) -> List[SlicedDirectionBankEntry]:
    return _make_sliced_fresh_direction_batch_entries(
        x,
        y,
        batch_size=batch_size,
        rng=rng,
        compute_dtype=DEFAULT_COMPUTE_DTYPE,
    )


def next_sliced_fresh_direction_batch_entry(
    state: SlicedFreshDirectionBatchState,
) -> SlicedDirectionBankEntry:
    if state.position >= len(state.entries):
        next_batch_size = state.batch_size
        if state.directions_remaining is not None:
            next_batch_size = min(next_batch_size, state.directions_remaining)
            if next_batch_size <= 0:
                raise RuntimeError("No projection directions remain in the budget.")
        state.entries = _make_sliced_fresh_direction_batch_entries(
            state.x,
            state.y,
            batch_size=next_batch_size,
            rng=state.rng,
            compute_dtype=getattr(
                state,
                "_compute_dtype",
                DEFAULT_COMPUTE_DTYPE,
            ),
        )
        if state.directions_remaining is not None:
            state.directions_remaining -= next_batch_size
        state.position = 0
        state.batches_built += 1
    entry = state.entries[state.position]
    state.position += 1
    return entry


# NumPy pair selection and swap updates.


def sliced_1d_precomputed_mutual_best_order_r3_pairs(
    entry: SlicedDirectionBankEntry,
    sigma: Array,
    *,
    source_indices: Optional[Array] = None,
    inv_sigma_buffer: Optional[Array] = None,
    used_buffer: Optional[Array] = None,
    pair_buffer: Optional[Array] = None,
    edge_pos_buffer: Optional[Array] = None,
    best_pos_buffer: Optional[Array] = None,
    remaining_buffer: Optional[Array] = None,
    selected_mask_buffer: Optional[Array] = None,
    selected_positions_buffer: Optional[Array] = None,
) -> Tuple[PairCollection, float]:
    n = sigma.shape[0]
    inv_sigma = (
        inv_sigma_buffer
        if inv_sigma_buffer is not None and inv_sigma_buffer.shape == (n,)
        else np.empty(n, dtype=int)
    )
    if source_indices is None or source_indices.shape != (n,):
        source_indices = np.arange(n, dtype=int)
    inv_sigma[sigma] = source_indices

    disagreement = entry.tau != sigma
    disagreement_count = int(np.count_nonzero(disagreement))
    ordered_sources = entry.x_order
    candidate_i = ordered_sources[disagreement[ordered_sources]]
    if candidate_i.size == 0:
        empty_pairs = (
            pair_buffer[:0]
            if pair_buffer is not None and pair_buffer.ndim == 2
            else np.empty((0, 2), dtype=int)
        )
        return empty_pairs, float(disagreement_count / n)

    candidate_j = inv_sigma[entry.tau[candidate_i]]
    valid_partner = candidate_j != candidate_i
    candidate_i = candidate_i[valid_partner]
    candidate_j = candidate_j[valid_partner]
    directed_candidate_count = int(candidate_i.size)
    if directed_candidate_count == 0:
        empty_pairs = (
            pair_buffer[:0]
            if pair_buffer is not None and pair_buffer.ndim == 2
            else np.empty((0, 2), dtype=int)
        )
        return empty_pairs, float(disagreement_count / n)

    used = (
        used_buffer
        if used_buffer is not None and used_buffer.shape == (n,)
        else np.empty(n, dtype=bool)
    )
    pairs = (
        pair_buffer
        if pair_buffer is not None
        and pair_buffer.ndim == 2
        and pair_buffer.shape[0] >= directed_candidate_count
        and pair_buffer.shape[1] == 2
        else np.empty((directed_candidate_count, 2), dtype=int)
    )
    edge_pos = (
        edge_pos_buffer[:directed_candidate_count]
        if edge_pos_buffer is not None
        and edge_pos_buffer.shape[0] >= directed_candidate_count
        else np.arange(directed_candidate_count, dtype=int)
    )
    best_pos = (
        best_pos_buffer
        if best_pos_buffer is not None and best_pos_buffer.shape == (n,)
        else np.empty(n, dtype=int)
    )
    remaining = (
        remaining_buffer[:directed_candidate_count]
        if remaining_buffer is not None
        and remaining_buffer.shape[0] >= directed_candidate_count
        else np.empty(directed_candidate_count, dtype=bool)
    )
    selected_mask = (
        selected_mask_buffer[:directed_candidate_count]
        if selected_mask_buffer is not None
        and selected_mask_buffer.shape[0] >= directed_candidate_count
        else np.empty(directed_candidate_count, dtype=bool)
    )
    selected_positions = (
        selected_positions_buffer[:directed_candidate_count]
        if selected_positions_buffer is not None
        and selected_positions_buffer.shape[0] >= directed_candidate_count
        else np.empty(directed_candidate_count, dtype=int)
    )

    used.fill(False)
    selected_count = 0
    sentinel = directed_candidate_count + 1

    for _ in range(3):
        remaining[:] = ~used[candidate_i]
        remaining &= ~used[candidate_j]
        if not bool(np.any(remaining)):
            break

        best_pos.fill(sentinel)
        remaining_positions = edge_pos[remaining]
        best_pos[candidate_i[remaining]] = remaining_positions
        np.minimum.at(best_pos, candidate_j[remaining], remaining_positions)

        selected_mask[:] = remaining
        selected_mask &= best_pos[candidate_i] == edge_pos
        selected_mask &= best_pos[candidate_j] == edge_pos
        if not bool(np.any(selected_mask)):
            break

        round_positions = edge_pos[selected_mask]
        round_count = int(round_positions.shape[0])
        selected_positions[
            selected_count : selected_count + round_count
        ] = round_positions
        selected_count += round_count
        used[candidate_i[round_positions]] = True
        used[candidate_j[round_positions]] = True

    selected_positions = selected_positions[:selected_count]
    selected_pairs = pairs[:selected_count]
    selected_pairs[:, 0] = candidate_i[selected_positions]
    selected_pairs[:, 1] = candidate_j[selected_positions]
    return selected_pairs, float(disagreement_count / n)


def _pair_swap_delta(
    x: Array,
    y: Array,
    sigma: Array,
    i: int,
    j: int,
) -> np.floating:
    si = sigma[i]
    sj = sigma[j]

    xi = x[i]
    xj = x[j]
    yi = y[si]
    yj = y[sj]

    scalar_type = np.dtype(x.dtype).type
    return scalar_type(
        scalar_type(2.0) * np.dot(xi - xj, yi - yj)
    )


def pair_swap_delta(
    x: Array,
    y: Array,
    sigma: Array,
    i: int,
    j: int,
) -> float:
    si = sigma[i]
    sj = sigma[j]

    xi = x[i]
    xj = x[j]
    yi = y[si]
    yj = y[sj]

    return float(2.0 * np.dot(xi - xj, yi - yj))


def pair_swap_deltas(x: Array, y: Array, sigma: Array, pairs: Array) -> Array:
    i = pairs[:, 0]
    j = pairs[:, 1]
    si = sigma[i]
    sj = sigma[j]

    xi = x[i]
    xj = x[j]
    yi = y[si]
    yj = y[sj]

    return 2.0 * np.einsum("ij,ij->i", xi - xj, yi - yj)


def apply_disjoint_pair_swaps_vectorized(
    x: Array,
    y: Array,
    sigma: Array,
    pairs: PairCollection,
) -> Tuple[int, int]:
    if len(pairs) == 0:
        return 0, 0
    pair_array = (
        pairs
        if isinstance(pairs, np.ndarray)
        else np.asarray(pairs, dtype=int)
    )
    deltas = pair_swap_deltas(x, y, sigma, pair_array)
    accepted = deltas < 0.0
    negative_deltas = int(np.count_nonzero(accepted))
    if negative_deltas == 0:
        return 0, 0

    accepted_pairs = pair_array[accepted]
    left = accepted_pairs[:, 0]
    right = accepted_pairs[:, 1]
    left_targets = sigma[left].copy()
    sigma[left] = sigma[right]
    sigma[right] = left_targets
    return negative_deltas, negative_deltas


def _apply_disjoint_pair_swaps_vectorized_with_delta(
    x: Array,
    y: Array,
    sigma: Array,
    pairs: PairCollection,
) -> Tuple[int, int, float]:
    zero = _compute_scalar(0.0, _array_compute_dtype(x))
    if len(pairs) == 0:
        return 0, 0, zero
    pair_array = (
        pairs
        if isinstance(pairs, np.ndarray)
        else np.asarray(pairs, dtype=int)
    )
    deltas = pair_swap_deltas(x, y, sigma, pair_array)
    accepted = deltas < 0.0
    negative_deltas = int(np.count_nonzero(accepted))
    if negative_deltas == 0:
        return 0, 0, zero

    accepted_delta_sum = np.sum(deltas[accepted], dtype=deltas.dtype)
    accepted_pairs = pair_array[accepted]
    left = accepted_pairs[:, 0]
    right = accepted_pairs[:, 1]
    left_targets = sigma[left].copy()
    sigma[left] = sigma[right]
    sigma[right] = left_targets
    return negative_deltas, negative_deltas, accepted_delta_sum


# CUDA kernels and execution.


@dataclass
class _TritonR3SelectorState:
    n: int
    device: object
    owner_rank_by_target: object
    used_by_rank: object
    selected_by_pos: object
    eligible_by_pos: object
    candidate_j_by_pos: object
    partner_rank_by_pos: object
    incoming_pos_by_rank: object
    disagreement_count: object


@dataclass
class _TritonR3NoPackState:
    selector: _TritonR3SelectorState
    accepted_by_pos: object
    selected_count: object
    accepted_count: object
    accepted_delta_sum: object


@dataclass
class _CudaGraphIterationExecutor:
    graph: object
    x_orders: object
    y_orders: object
    replay_index: object
    selected_count: object
    accepted_count: object
    accepted_delta_sum: object
    disagreement_count: object
    setup_runtime: float


if _triton is not None and _tl is not None:

    @_triton.jit
    def _triton_r3_build_owner_rank_reset_kernel(
        sigma,
        x_order,
        owner_rank_by_target,
        used_by_rank,
        selected_by_pos,
        disagreement_count,
        N: _tl.constexpr,
        BLOCK_SIZE: _tl.constexpr,
    ):
        offsets = _tl.program_id(0) * BLOCK_SIZE + _tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        source = _tl.load(x_order + offsets, mask=mask, other=0)
        sigma_value = _tl.load(sigma + source, mask=mask, other=0)
        _tl.store(owner_rank_by_target + sigma_value, offsets, mask=mask)
        _tl.store(used_by_rank + offsets, 0, mask=mask)
        _tl.store(selected_by_pos + offsets, 0, mask=mask)
        zero_ptrs = disagreement_count + _tl.zeros((BLOCK_SIZE,), dtype=_tl.int64)
        _tl.store(zero_ptrs, 0, mask=offsets == 0)

    @_triton.jit
    def _triton_r3_prepare_position_graph_kernel(
        y_order,
        sigma,
        x_order,
        owner_rank_by_target,
        eligible_by_pos,
        candidate_j_by_pos,
        partner_rank_by_pos,
        incoming_pos_by_rank,
        disagreement_count,
        N: _tl.constexpr,
        BLOCK_SIZE: _tl.constexpr,
    ):
        offsets = _tl.program_id(0) * BLOCK_SIZE + _tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        source = _tl.load(x_order + offsets, mask=mask, other=0)
        desired_target = _tl.load(y_order + offsets, mask=mask, other=0)
        sigma_value = _tl.load(sigma + source, mask=mask, other=0)
        partner_rank = _tl.load(
            owner_rank_by_target + desired_target,
            mask=mask,
            other=0,
        )
        partner = _tl.load(x_order + partner_rank, mask=mask, other=0)
        disagreement = (desired_target != sigma_value) & mask
        eligible = disagreement & (partner_rank != offsets)
        counter_ptrs = disagreement_count + _tl.zeros((BLOCK_SIZE,), dtype=_tl.int64)
        _tl.atomic_add(counter_ptrs, 1, sem="relaxed", mask=disagreement)
        _tl.store(candidate_j_by_pos + offsets, partner, mask=mask)
        _tl.store(eligible_by_pos + offsets, eligible.to(_tl.int8), mask=mask)
        _tl.store(partner_rank_by_pos + offsets, partner_rank, mask=mask)
        # The partner ranks form a permutation. Every rank therefore receives
        # exactly one incoming edge position and this scatter is conflict-free.
        _tl.store(incoming_pos_by_rank + partner_rank, offsets, mask=mask)

    @_triton.jit
    def _triton_r3_position_eligibility_kernel(
        partner_rank_by_pos,
        used_by_rank,
        eligible_by_pos,
        N: _tl.constexpr,
        BLOCK_SIZE: _tl.constexpr,
    ):
        offsets = _tl.program_id(0) * BLOCK_SIZE + _tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        partner_rank = _tl.load(
            partner_rank_by_pos + offsets,
            mask=mask,
            other=0,
        )
        source_unused = _tl.load(
            used_by_rank + offsets,
            mask=mask,
            other=1,
        ) == 0
        partner_unused = _tl.load(
            used_by_rank + partner_rank,
            mask=mask,
            other=1,
        ) == 0
        eligible = (
            (partner_rank != offsets)
            & source_unused
            & partner_unused
            & mask
        )
        _tl.store(eligible_by_pos + offsets, eligible.to(_tl.int8), mask=mask)

    @_triton.jit
    def _triton_r3_position_select_update_kernel(
        eligible_by_pos,
        partner_rank_by_pos,
        incoming_pos_by_rank,
        used_by_rank,
        selected_by_pos,
        N: _tl.constexpr,
        BLOCK_SIZE: _tl.constexpr,
    ):
        offsets = _tl.program_id(0) * BLOCK_SIZE + _tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        partner_rank = _tl.load(
            partner_rank_by_pos + offsets,
            mask=mask,
            other=0,
        )
        incoming_pos = _tl.load(
            incoming_pos_by_rank + offsets,
            mask=mask,
            other=0,
        )
        eligible = _tl.load(
            eligible_by_pos + offsets,
            mask=mask,
            other=0,
        ) != 0
        incoming_eligible = _tl.load(
            eligible_by_pos + incoming_pos,
            mask=mask,
            other=0,
        ) != 0
        partner_outgoing_eligible = _tl.load(
            eligible_by_pos + partner_rank,
            mask=mask,
            other=0,
        ) != 0

        # In the rank-space permutation graph, node p is incident only to its
        # outgoing edge p and incoming edge q^-1[p]. Selecting the smaller
        # eligible edge position at both endpoints exactly reproduces the
        # historical best-code tie-break without source-indexed atomics.
        source_prefers_edge = (~incoming_eligible) | (offsets < incoming_pos)
        partner_prefers_edge = (
            (~partner_outgoing_eligible) | (offsets < partner_rank)
        )
        selected = (
            eligible
            & source_prefers_edge
            & partner_prefers_edge
            & mask
        )

        _tl.store(selected_by_pos + offsets, 1, mask=selected)
        _tl.store(used_by_rank + offsets, 1, mask=selected)
        _tl.store(used_by_rank + partner_rank, 1, mask=selected)

    @_triton.jit
    def _triton_r3_zero_accept_state_kernel(
        selected_count,
        accepted_count,
        accepted_delta_sum,
        accepted_by_pos,
        N: _tl.constexpr,
        BLOCK_SIZE: _tl.constexpr,
    ):
        offsets = _tl.program_id(0) * BLOCK_SIZE + _tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        _tl.store(accepted_by_pos + offsets, 0, mask=mask)
        if _tl.program_id(0) == 0:
            _tl.store(selected_count, 0)
            _tl.store(accepted_count, 0)
            _tl.store(accepted_delta_sum, 0.0)

    @_triton.jit
    def _triton_r3_delta_accept_kernel(
        x,
        y,
        sigma,
        x_order,
        candidate_j_by_pos,
        selected_by_pos,
        accepted_by_pos,
        selected_count,
        accepted_count,
        accepted_delta_sum,
        N: _tl.constexpr,
        D: _tl.constexpr,
        BLOCK_N: _tl.constexpr,
        BLOCK_D: _tl.constexpr,
    ):
        pos = _tl.program_id(0) * BLOCK_N + _tl.arange(0, BLOCK_N)
        dim = _tl.arange(0, BLOCK_D)
        pos_mask = pos < N
        dim_mask = dim < D

        selected = (_tl.load(selected_by_pos + pos, mask=pos_mask, other=0) != 0) & pos_mask
        source = _tl.load(x_order + pos, mask=selected, other=0)
        partner = _tl.load(candidate_j_by_pos + pos, mask=selected, other=0)
        source_target = _tl.load(sigma + source, mask=selected, other=0)
        partner_target = _tl.load(sigma + partner, mask=selected, other=0)

        source_offsets = source[:, None] * D + dim[None, :]
        partner_offsets = partner[:, None] * D + dim[None, :]
        source_target_offsets = source_target[:, None] * D + dim[None, :]
        partner_target_offsets = partner_target[:, None] * D + dim[None, :]
        load_mask = selected[:, None] & dim_mask[None, :]

        x_source = _tl.load(x + source_offsets, mask=load_mask, other=0.0)
        x_partner = _tl.load(x + partner_offsets, mask=load_mask, other=0.0)
        y_source = _tl.load(y + source_target_offsets, mask=load_mask, other=0.0)
        y_partner = _tl.load(y + partner_target_offsets, mask=load_mask, other=0.0)

        source_diff = x_source - x_partner
        target_diff = y_source - y_partner
        delta = 2.0 * _tl.sum(source_diff * target_diff, axis=1)
        accepted = selected & (delta < 0.0)
        _tl.store(accepted_by_pos + pos, accepted.to(_tl.int8), mask=pos_mask)

        selected_total = _tl.sum(selected.to(_tl.int64), axis=0)
        accepted_total = _tl.sum(accepted.to(_tl.int64), axis=0)
        accepted_delta = _tl.where(accepted, delta, 0.0)
        accepted_delta_total = _tl.sum(accepted_delta, axis=0)
        _tl.atomic_add(selected_count, selected_total, sem="relaxed")
        _tl.atomic_add(accepted_count, accepted_total, sem="relaxed")
        _tl.atomic_add(accepted_delta_sum, accepted_delta_total, sem="relaxed")

    @_triton.jit
    def _triton_r3_apply_accepted_swaps_kernel(
        sigma,
        x_order,
        candidate_j_by_pos,
        accepted_by_pos,
        N: _tl.constexpr,
        BLOCK_SIZE: _tl.constexpr,
    ):
        offsets = _tl.program_id(0) * BLOCK_SIZE + _tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        accepted = (_tl.load(accepted_by_pos + offsets, mask=mask, other=0) != 0) & mask
        source = _tl.load(x_order + offsets, mask=mask, other=0)
        partner = _tl.load(candidate_j_by_pos + offsets, mask=mask, other=0)
        source_target = _tl.load(sigma + source, mask=accepted, other=0)
        partner_target = _tl.load(sigma + partner, mask=accepted, other=0)
        _tl.store(sigma + source, partner_target, mask=accepted)
        _tl.store(sigma + partner, source_target, mask=accepted)

    @_triton.jit
    def _triton_commit_graph_iteration_statistics_kernel(
        scratch_selected_count,
        scratch_accepted_count,
        scratch_accepted_delta_sum,
        scratch_disagreement_count,
        output_selected_count,
        output_accepted_count,
        output_accepted_delta_sum,
        output_disagreement_count,
        replay_index,
        DIRECTIONS_PER_ITERATION: _tl.constexpr,
        BLOCK_SIZE: _tl.constexpr,
    ):
        offsets = _tl.arange(0, BLOCK_SIZE)
        mask = offsets < DIRECTIONS_PER_ITERATION
        iteration = _tl.load(replay_index)
        destination = iteration * DIRECTIONS_PER_ITERATION + offsets
        _tl.store(
            output_selected_count + destination,
            _tl.load(scratch_selected_count + offsets, mask=mask, other=0),
            mask=mask,
        )
        _tl.store(
            output_accepted_count + destination,
            _tl.load(scratch_accepted_count + offsets, mask=mask, other=0),
            mask=mask,
        )
        _tl.store(
            output_accepted_delta_sum + destination,
            _tl.load(scratch_accepted_delta_sum + offsets, mask=mask, other=0.0),
            mask=mask,
        )
        _tl.store(
            output_disagreement_count + destination,
            _tl.load(scratch_disagreement_count + offsets, mask=mask, other=0),
            mask=mask,
        )
        if _tl.program_id(0) == 0:
            _tl.store(replay_index, iteration + 1)


def _cuda_host_layout_needs_copy(cloud: Array) -> bool:
    # Singleton axes can have negative strides even when C-contiguous.
    return not cloud.flags.c_contiguous or any(stride < 0 for stride in cloud.strides)


def _prepare_cuda_host_point_cloud(cloud: Array) -> Array:
    """Prepare validated host coordinates for row-major CUDA kernels."""
    return cloud.copy(order="C") if _cuda_host_layout_needs_copy(cloud) else cloud


def _warn_cuda_host_layout_copies(x: Array, y: Array) -> None:
    copies = [name for name, cloud in (("x", x), ("y", y)) if _cuda_host_layout_needs_copy(cloud)]
    if copies:
        warnings.warn(
            f"SWAP will copy {' and '.join(copies)} on the CPU before CUDA upload. "
            "Pass C-contiguous arrays with non-negative strides to avoid layout copies.",
            UserWarning,
            stacklevel=2,
        )


def _torch_synchronize(torch_module: object, device: object) -> None:
    if getattr(device, "type", None) == "cuda":
        torch_module.cuda.synchronize(device)


def _next_power_of_two(value: int) -> int:
    return 1 << (int(value) - 1).bit_length()


def _cuda_hardware_info(
    torch_module: object,
    device: object,
) -> _CudaHardwareInfo:
    properties = torch_module.cuda.get_device_properties(device)
    return _CudaHardwareInfo(
        name=str(properties.name),
        total_memory_bytes=int(properties.total_memory),
        multiprocessor_count=int(properties.multi_processor_count),
        compute_capability=(int(properties.major), int(properties.minor)),
    )


def _cuda_control_mode(
    *,
    stopping_granularity: StoppingGranularity,
    stopping_rule: StoppingRuleName,
    target_cost: Optional[float],
    verbose: bool,
) -> CudaControlMode:
    if stopping_granularity == "direction":
        return "direction_controlled"
    if stopping_rule == "fixed" and target_cost is None and not verbose:
        return "fixed_budget"
    return "iteration_controlled"


def _cuda_projection_batch_candidates(
    directions_per_iteration: int,
    maximum: int,
) -> Tuple[int, ...]:
    width = _positive_integer(
        "directions_per_iteration",
        directions_per_iteration,
    )
    values = {1, width}
    values.update(
        divisor
        for divisor in range(1, width + 1)
        if width % divisor == 0
    )
    multiple = width
    while multiple <= maximum:
        values.add(multiple)
        multiple *= 2
    return tuple(sorted(value for value in values if value <= maximum))


def _resolve_triton_delta_block_n(
    dimension: int,
    *,
    compute_dtype: ComputeDType = DEFAULT_COMPUTE_DTYPE,
    override: Optional[int] = None,
) -> int:
    """Resolve exact-delta launch width from dtype and reduction dimension."""
    cleaned_dimension = int(dimension)
    if cleaned_dimension <= 0:
        raise ValueError("dimension must be positive.")
    cleaned_dtype = _validate_compute_dtype(compute_dtype)
    selected_override = (
        _TRITON_DELTA_BLOCK_N_OVERRIDE if override is None else override
    )
    if selected_override is not None:
        cleaned_override = int(selected_override)
        if cleaned_override <= 0:
            raise ValueError("delta BLOCK_N override must be positive.")
        return cleaned_override
    if cleaned_dtype == "float32":
        if cleaned_dimension <= _TRITON_DELTA_FLOAT32_LOW_DIM_MAX:
            return _TRITON_DELTA_FLOAT32_LOW_DIM_BLOCK_N
        if cleaned_dimension <= _TRITON_DELTA_FLOAT32_MID_DIM_MAX:
            return _TRITON_DELTA_FLOAT32_MID_DIM_BLOCK_N
        return _TRITON_DELTA_HIGH_DIM_BLOCK_N
    if cleaned_dimension <= _TRITON_DELTA_FLOAT64_LOW_DIM_MAX:
        return _TRITON_DELTA_FLOAT64_LOW_DIM_BLOCK_N
    return _TRITON_DELTA_HIGH_DIM_BLOCK_N


def _resolve_cuda_execution_policy(
    *,
    n: int,
    d: int,
    compute_dtype: ComputeDType,
    hardware: _CudaHardwareInfo,
    directions_per_iteration: int,
    max_iterations: int,
    stopping_granularity: StoppingGranularity,
    stopping_rule: StoppingRuleName,
    target_cost: Optional[float],
    verbose: bool,
    projection_batch_size_override: Optional[int] = None,
    selector_block_size_override: Optional[int] = None,
    delta_block_n_override: Optional[int] = None,
    statistics_flush_iterations_override: Optional[int] = None,
) -> _CudaExecutionPolicy:
    """Build the private CUDA execution policy, including Graph eligibility.

    The projection policy targets a roughly fixed number of sortable elements:
    enough rows to amortize small-``N`` launches, but never more than a bounded
    fraction of device memory. The execution loop retains semantic-width GEMM
    microtiles inside this preparation batch so changing ``n_d`` does not
    change FP32 reduction details. Iteration-controlled runs never prepare
    beyond their next semantic checkpoint.
    """

    cleaned_n = _positive_integer("n", n)
    cleaned_d = _positive_integer("d", d)
    cleaned_dtype = _validate_compute_dtype(compute_dtype)
    semantic_width = _positive_integer(
        "directions_per_iteration",
        directions_per_iteration,
    )
    cleaned_max_iterations = _positive_integer(
        "max_iterations",
        max_iterations,
    )
    if hardware.total_memory_bytes <= 0:
        raise ValueError("CUDA total memory must be positive.")
    if hardware.multiprocessor_count <= 0:
        raise ValueError("CUDA multiprocessor count must be positive.")

    control_mode = _cuda_control_mode(
        stopping_granularity=stopping_granularity,
        stopping_rule=stopping_rule,
        target_cost=target_cost,
        verbose=verbose,
    )
    selected_projection_override = (
        _CUDA_PROJECTION_BATCH_SIZE_OVERRIDE
        if projection_batch_size_override is None
        else projection_batch_size_override
    )
    if selected_projection_override is not None:
        n_d = _positive_integer(
            "projection batch size override",
            selected_projection_override,
        )
    elif control_mode == "direction_controlled":
        # Retain the legacy projection arithmetic for direction-granularity
        # calls; only their scalar reporting must synchronize every direction.
        n_d = semantic_width
    else:
        dtype_bytes = np.dtype(cleaned_dtype).itemsize
        bytes_per_direction = cleaned_n * (16 + 2 * dtype_bytes)
        memory_budget = min(
            _CUDA_PROJECTION_WORKSPACE_CAP_BYTES,
            max(
                1,
                int(
                    hardware.total_memory_bytes
                    * _CUDA_PROJECTION_WORKSPACE_MEMORY_FRACTION
                ),
            ),
        )
        memory_limited_max = max(1, memory_budget // bytes_per_direction)
        hardware_max = (
            _CUDA_PROJECTION_BATCH_MAX
            if hardware.multiprocessor_count >= 80
            else (80 if hardware.multiprocessor_count >= 40 else 40)
        )
        maximum = max(1, min(hardware_max, memory_limited_max))
        candidates = _cuda_projection_batch_candidates(
            semantic_width,
            maximum,
        )
        if control_mode == "iteration_controlled":
            target = min(semantic_width, maximum)
        else:
            target = max(
                semantic_width,
                _CUDA_PROJECTION_BATCH_TARGET_ELEMENTS // cleaned_n,
            )
            target = min(target, maximum)
        n_d = max(value for value in candidates if value <= target)

    selected_selector_override = (
        _TRITON_R3_BLOCK_SIZE_OVERRIDE
        if selector_block_size_override is None
        else selector_block_size_override
    )
    b_selector = (
        DEFAULT_TRITON_R3_BLOCK_SIZE
        if selected_selector_override is None
        else _positive_integer(
            "selector block size override",
            selected_selector_override,
        )
    )
    b_delta = _resolve_triton_delta_block_n(
        cleaned_d,
        compute_dtype=cleaned_dtype,
        override=delta_block_n_override,
    )

    selected_flush_override = (
        _CUDA_STATISTICS_FLUSH_ITERATIONS_OVERRIDE
        if statistics_flush_iterations_override is None
        else statistics_flush_iterations_override
    )
    if control_mode != "fixed_budget":
        if selected_flush_override is not None and _positive_integer(
            "statistics flush iterations override",
            selected_flush_override,
        ) != 1:
            raise ValueError(
                "controlled CUDA execution requires a statistics flush "
                "interval of one iteration."
            )
        q_flush = 1
    elif selected_flush_override is not None:
        q_flush = min(
            _positive_integer(
                "statistics flush iterations override",
                selected_flush_override,
            ),
            cleaned_max_iterations,
        )
    else:
        dtype_bytes = np.dtype(cleaned_dtype).itemsize
        statistics_bytes_per_iteration = semantic_width * (3 * 8 + dtype_bytes)
        capacity_limit = max(
            1,
            _CUDA_STATISTICS_BUFFER_TARGET_BYTES
            // statistics_bytes_per_iteration,
        )
        q_flush = min(
            cleaned_max_iterations,
            _CUDA_STATISTICS_FLUSH_MAX_ITERATIONS,
            capacity_limit,
        )

    graph_structurally_eligible = (
        stopping_granularity == "iteration"
        and semantic_width == DEFAULT_DIRECTION_BATCH_SIZE
    )
    graph_work_units = math.ceil(cleaned_n / b_delta) * math.ceil(
        cleaned_d / _CUDA_GRAPH_REDUCTION_TILE
    )
    graph_default = bool(
        graph_structurally_eligible
        and control_mode == "fixed_budget"
        and cleaned_max_iterations >= _CUDA_GRAPH_MIN_ITERATIONS
        and n_d
        >= semantic_width * _CUDA_GRAPH_MIN_PREPARED_ITERATIONS
        and graph_work_units
        <= hardware.multiprocessor_count * _CUDA_GRAPH_WORK_UNITS_PER_SM
    )
    graph_override = _CUDA_GRAPH_ENABLED_OVERRIDE
    if graph_override is not None and not isinstance(
        graph_override,
        (bool, np.bool_),
    ):
        raise ValueError("CUDA Graph override must be a boolean or None.")

    return _CudaExecutionPolicy(
        n_d=int(n_d),
        b_selector=int(b_selector),
        b_delta=int(b_delta),
        q_flush=int(q_flush),
        g_graph=(1 if control_mode == "direction_controlled" else semantic_width),
        control_mode=control_mode,
        graph_enabled=bool(
            graph_default
            if graph_override is None
            else graph_structurally_eligible and bool(graph_override)
        ),
    )


def _torch_compute_total_cost(
    torch_module: object,
    x: object,
    y: object,
    sigma: object,
) -> object:
    n = int(x.shape[0])
    d = int(x.shape[1])
    if n * d <= _CUDA_STREAMING_COST_THRESHOLD_ELEMENTS:
        diff = x - y[sigma]
        return torch_module.sum(diff * diff)

    element_size = int(x.element_size())
    chunk_rows = max(
        1,
        min(
            n,
            _CUDA_STREAMING_COST_TARGET_BYTES // max(d * element_size, 1),
        ),
    )
    total = torch_module.zeros((), dtype=x.dtype, device=x.device)
    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        diff = x[start:stop] - y[sigma[start:stop]]
        total = total + torch_module.sum(diff * diff)
    return total


def _make_triton_r3_selector_state(
    torch_module: object,
    *,
    n: int,
    device: object,
    statistics_capacity: int = 1,
) -> _TritonR3SelectorState:
    if _triton is None:
        raise ImportError("backend='cuda' requires the Triton package.")
    if statistics_capacity <= 0:
        raise ValueError("statistics_capacity must be positive.")
    return _TritonR3SelectorState(
        n=int(n),
        device=device,
        owner_rank_by_target=torch_module.empty(
            n,
            dtype=torch_module.long,
            device=device,
        ),
        used_by_rank=torch_module.empty(n, dtype=torch_module.int8, device=device),
        selected_by_pos=torch_module.empty(n, dtype=torch_module.int8, device=device),
        eligible_by_pos=torch_module.empty(n, dtype=torch_module.int8, device=device),
        candidate_j_by_pos=torch_module.empty(n, dtype=torch_module.long, device=device),
        partner_rank_by_pos=torch_module.empty(
            n,
            dtype=torch_module.int32,
            device=device,
        ),
        incoming_pos_by_rank=torch_module.empty(
            n,
            dtype=torch_module.int32,
            device=device,
        ),
        disagreement_count=torch_module.empty(
            (statistics_capacity,),
            dtype=torch_module.long,
            device=device,
        ),
    )


def _make_triton_r3_no_pack_state(
    torch_module: object,
    *,
    n: int,
    device: object,
    statistics_capacity: int = 1,
    floating_dtype: Optional[object] = None,
) -> _TritonR3NoPackState:
    if _triton is None:
        raise ImportError("backend='cuda' requires the Triton package.")
    if floating_dtype is None:
        floating_dtype = torch_module.float64
    return _TritonR3NoPackState(
        selector=_make_triton_r3_selector_state(
            torch_module,
            n=n,
            device=device,
            statistics_capacity=statistics_capacity,
        ),
        accepted_by_pos=torch_module.empty(n, dtype=torch_module.int8, device=device),
        selected_count=torch_module.empty(
            (statistics_capacity,), dtype=torch_module.long, device=device
        ),
        accepted_count=torch_module.empty(
            (statistics_capacity,), dtype=torch_module.long, device=device
        ),
        accepted_delta_sum=torch_module.empty(
            (statistics_capacity,),
            dtype=floating_dtype,
            device=device,
        ),
    )


def _triton_r3_selected_mask(
    torch_module: object,
    *,
    y_order: object,
    x_order: object,
    sigma: object,
    state: _TritonR3SelectorState,
    bookkeeping_slot: int = 0,
    block_size: int = DEFAULT_TRITON_R3_BLOCK_SIZE,
) -> object:
    if _triton is None:
        raise ImportError("backend='cuda' requires the Triton package.")
    if hasattr(x_order, "is_contiguous") and not x_order.is_contiguous():
        x_order = x_order.contiguous()
    if hasattr(y_order, "is_contiguous") and not y_order.is_contiguous():
        y_order = y_order.contiguous()
    n = int(state.n)
    if bookkeeping_slot < 0 or bookkeeping_slot >= int(
        state.disagreement_count.shape[0]
    ):
        raise ValueError("bookkeeping_slot is outside the statistics buffer.")
    disagreement_count = state.disagreement_count[
        bookkeeping_slot : bookkeeping_slot + 1
    ]
    grid = (_triton.cdiv(n, int(block_size)),)

    _triton_r3_build_owner_rank_reset_kernel[grid](
        sigma,
        x_order,
        state.owner_rank_by_target,
        state.used_by_rank,
        state.selected_by_pos,
        disagreement_count,
        N=n,
        BLOCK_SIZE=int(block_size),
    )
    _triton_r3_prepare_position_graph_kernel[grid](
        y_order,
        sigma,
        x_order,
        state.owner_rank_by_target,
        state.eligible_by_pos,
        state.candidate_j_by_pos,
        state.partner_rank_by_pos,
        state.incoming_pos_by_rank,
        disagreement_count,
        N=n,
        BLOCK_SIZE=int(block_size),
    )
    _triton_r3_position_select_update_kernel[grid](
        state.eligible_by_pos,
        state.partner_rank_by_pos,
        state.incoming_pos_by_rank,
        state.used_by_rank,
        state.selected_by_pos,
        N=n,
        BLOCK_SIZE=int(block_size),
    )
    _triton_r3_position_eligibility_kernel[grid](
        state.partner_rank_by_pos,
        state.used_by_rank,
        state.eligible_by_pos,
        N=n,
        BLOCK_SIZE=int(block_size),
    )
    _triton_r3_position_select_update_kernel[grid](
        state.eligible_by_pos,
        state.partner_rank_by_pos,
        state.incoming_pos_by_rank,
        state.used_by_rank,
        state.selected_by_pos,
        N=n,
        BLOCK_SIZE=int(block_size),
    )
    _triton_r3_position_eligibility_kernel[grid](
        state.partner_rank_by_pos,
        state.used_by_rank,
        state.eligible_by_pos,
        N=n,
        BLOCK_SIZE=int(block_size),
    )
    _triton_r3_position_select_update_kernel[grid](
        state.eligible_by_pos,
        state.partner_rank_by_pos,
        state.incoming_pos_by_rank,
        state.used_by_rank,
        state.selected_by_pos,
        N=n,
        BLOCK_SIZE=int(block_size),
    )
    return x_order


def _triton_r3_delta_accept_swap_no_pack(
    torch_module: object,
    *,
    x: object,
    y: object,
    sigma: object,
    x_order: object,
    state: _TritonR3NoPackState,
    bookkeeping_slot: int = 0,
    block_size: int = DEFAULT_TRITON_R3_BLOCK_SIZE,
    delta_block_n: Optional[int] = None,
) -> None:
    if _triton is None:
        raise ImportError("backend='cuda' requires the Triton package.")
    n = int(sigma.shape[0])
    d = int(x.shape[1])
    resolved_delta_block_n = _resolve_triton_delta_block_n(
        d,
        override=delta_block_n,
    )
    if bookkeeping_slot < 0 or bookkeeping_slot >= int(state.selected_count.shape[0]):
        raise ValueError("bookkeeping_slot is outside the statistics buffer.")
    selected_count = state.selected_count[bookkeeping_slot : bookkeeping_slot + 1]
    accepted_count = state.accepted_count[bookkeeping_slot : bookkeeping_slot + 1]
    accepted_delta_sum = state.accepted_delta_sum[
        bookkeeping_slot : bookkeeping_slot + 1
    ]
    grid = (_triton.cdiv(n, int(block_size)),)
    delta_grid = (_triton.cdiv(n, resolved_delta_block_n),)
    _triton_r3_zero_accept_state_kernel[grid](
        selected_count,
        accepted_count,
        accepted_delta_sum,
        state.accepted_by_pos,
        N=n,
        BLOCK_SIZE=int(block_size),
    )
    _triton_r3_delta_accept_kernel[delta_grid](
        x,
        y,
        sigma,
        x_order,
        state.selector.candidate_j_by_pos,
        state.selector.selected_by_pos,
        state.accepted_by_pos,
        selected_count,
        accepted_count,
        accepted_delta_sum,
        N=n,
        D=d,
        BLOCK_N=resolved_delta_block_n,
        BLOCK_D=_next_power_of_two(d),
    )
    _triton_r3_apply_accepted_swaps_kernel[grid](
        sigma,
        x_order,
        state.selector.candidate_j_by_pos,
        state.accepted_by_pos,
        N=n,
        BLOCK_SIZE=int(block_size),
    )


def _launch_triton_r3_direction(
    torch_module: object,
    *,
    x: object,
    y: object,
    sigma: object,
    x_order: object,
    y_order: object,
    state: _TritonR3NoPackState,
    bookkeeping_slot: int,
    block_size: int,
    delta_block_n: int,
) -> None:
    x_order_contiguous = _triton_r3_selected_mask(
        torch_module,
        y_order=y_order,
        x_order=x_order,
        sigma=sigma,
        state=state.selector,
        bookkeeping_slot=bookkeeping_slot,
        block_size=block_size,
    )
    _triton_r3_delta_accept_swap_no_pack(
        torch_module,
        x=x,
        y=y,
        sigma=sigma,
        x_order=x_order_contiguous,
        state=state,
        bookkeeping_slot=bookkeeping_slot,
        block_size=block_size,
        delta_block_n=delta_block_n,
    )


def _commit_cuda_graph_iteration_statistics(
    *,
    scratch_state: _TritonR3NoPackState,
    executor: _CudaGraphIterationExecutor,
    directions_per_iteration: int,
) -> None:
    block_size = _next_power_of_two(directions_per_iteration)
    _triton_commit_graph_iteration_statistics_kernel[(1,)](
        scratch_state.selected_count,
        scratch_state.accepted_count,
        scratch_state.accepted_delta_sum,
        scratch_state.selector.disagreement_count,
        executor.selected_count,
        executor.accepted_count,
        executor.accepted_delta_sum,
        executor.disagreement_count,
        executor.replay_index,
        DIRECTIONS_PER_ITERATION=directions_per_iteration,
        BLOCK_SIZE=block_size,
    )


def _make_cuda_graph_iteration_executor(
    torch_module: object,
    *,
    x: object,
    y: object,
    sigma: object,
    source_indices: object,
    scratch_state: _TritonR3NoPackState,
    statistics_capacity: int,
    directions_per_iteration: int,
    block_size: int,
    delta_block_n: int,
) -> _CudaGraphIterationExecutor:
    """Capture one exact sequential Swap OT iteration over stable orders."""
    if _triton is None:
        raise ImportError("backend='cuda' requires the Triton package.")
    if not hasattr(torch_module.cuda, "CUDAGraph"):
        raise RuntimeError("This PyTorch CUDA build does not support CUDA Graph.")

    setup_start = time.perf_counter()
    n = int(sigma.shape[0])
    device = sigma.device
    floating_dtype = x.dtype
    x_orders = torch_module.empty(
        (directions_per_iteration, n),
        dtype=torch_module.long,
        device=device,
    )
    y_orders = torch_module.empty_like(x_orders)
    repeated_identity = source_indices.unsqueeze(0).expand(
        directions_per_iteration,
        n,
    )
    x_orders.copy_(repeated_identity)
    y_orders.copy_(repeated_identity)
    executor = _CudaGraphIterationExecutor(
        graph=torch_module.cuda.CUDAGraph(),
        x_orders=x_orders,
        y_orders=y_orders,
        replay_index=torch_module.zeros((), dtype=torch_module.long, device=device),
        selected_count=torch_module.empty(
            (statistics_capacity,), dtype=torch_module.long, device=device
        ),
        accepted_count=torch_module.empty(
            (statistics_capacity,), dtype=torch_module.long, device=device
        ),
        accepted_delta_sum=torch_module.empty(
            (statistics_capacity,), dtype=floating_dtype, device=device
        ),
        disagreement_count=torch_module.empty(
            (statistics_capacity,), dtype=torch_module.long, device=device
        ),
        setup_runtime=0.0,
    )
    saved_sigma = sigma.clone()

    def launch_iteration() -> None:
        for direction_index in range(directions_per_iteration):
            _launch_triton_r3_direction(
                torch_module,
                x=x,
                y=y,
                sigma=sigma,
                x_order=executor.x_orders[direction_index],
                y_order=executor.y_orders[direction_index],
                state=scratch_state,
                bookkeeping_slot=direction_index,
                block_size=block_size,
                delta_block_n=delta_block_n,
            )
        _commit_cuda_graph_iteration_statistics(
            scratch_state=scratch_state,
            executor=executor,
            directions_per_iteration=directions_per_iteration,
        )

    # Compile the statistics commit kernel before capture. The production R3
    # and delta kernels have already been compiled by the ordinary warmup.
    _commit_cuda_graph_iteration_statistics(
        scratch_state=scratch_state,
        executor=executor,
        directions_per_iteration=directions_per_iteration,
    )
    _torch_synchronize(torch_module, device)
    executor.replay_index.zero_()

    with torch_module.cuda.graph(executor.graph):
        launch_iteration()
    _torch_synchronize(torch_module, device)
    sigma.copy_(saved_sigma)
    executor.replay_index.zero_()
    _torch_synchronize(torch_module, device)
    executor.setup_runtime = time.perf_counter() - setup_start
    return executor


def _warm_up_triton_r3_no_pack(
    torch_module: object,
    *,
    state: _TritonR3NoPackState,
    x: object,
    y: object,
    sigma: object,
    source_indices: object,
    block_size: int = DEFAULT_TRITON_R3_BLOCK_SIZE,
    delta_block_n: Optional[int] = None,
) -> float:
    start = time.perf_counter()
    dummy_x_order_storage = torch_module.stack((source_indices, source_indices), dim=1)
    dummy_x_order = dummy_x_order_storage[:, 0]
    _triton_r3_selected_mask(
        torch_module,
        y_order=source_indices,
        x_order=dummy_x_order,
        sigma=sigma,
        state=state.selector,
        block_size=block_size,
    )
    # The selector warmup intentionally exercises a strided x_order row and can
    # leave selected positions set. Zero them before compiling the no-pack
    # delta/update kernels so warmup never changes the current permutation.
    state.selector.selected_by_pos.zero_()
    _triton_r3_delta_accept_swap_no_pack(
        torch_module,
        x=x,
        y=y,
        sigma=sigma,
        x_order=source_indices,
        state=state,
        block_size=block_size,
        delta_block_n=delta_block_n,
    )
    _torch_synchronize(torch_module, state.selector.device)
    return time.perf_counter() - start


def _flush_triton_r3_statistics(
    torch_module: object,
    *,
    state: _TritonR3NoPackState,
    host_integer_statistics: object,
    host_floating_statistics: object,
    length: int,
    compute_dtype: ComputeDType,
    device: object,
) -> List[Tuple[int, int, np.floating, int]]:
    """Copy buffered integer/float statistics with one host synchronization."""

    return _flush_cuda_statistics(
        torch_module,
        selected_count=state.selected_count,
        accepted_count=state.accepted_count,
        accepted_delta_sum=state.accepted_delta_sum,
        disagreement_count=state.selector.disagreement_count,
        host_integer_statistics=host_integer_statistics,
        host_floating_statistics=host_floating_statistics,
        length=length,
        compute_dtype=compute_dtype,
        device=device,
    )


def _flush_cuda_statistics(
    torch_module: object,
    *,
    selected_count: object,
    accepted_count: object,
    accepted_delta_sum: object,
    disagreement_count: object,
    host_integer_statistics: object,
    host_floating_statistics: object,
    length: int,
    compute_dtype: ComputeDType,
    device: object,
) -> List[Tuple[int, int, np.floating, int]]:
    """Copy raw integer/float statistics with one host synchronization."""

    if length <= 0:
        return []
    integer_statistics = torch_module.stack(
        (
            selected_count[:length],
            accepted_count[:length],
            disagreement_count[:length],
        ),
        dim=1,
    )
    host_integer_statistics[:length].copy_(
        integer_statistics,
        non_blocking=True,
    )
    host_floating_statistics[:length].copy_(
        accepted_delta_sum[:length],
        non_blocking=True,
    )
    _torch_synchronize(torch_module, device)
    integer_statistics_np = host_integer_statistics[:length].numpy()
    floating_statistics_np = host_floating_statistics[:length].numpy()
    return [
        (
            int(integer_statistics_np[index, 0]),
            int(integer_statistics_np[index, 1]),
            _compute_scalar(floating_statistics_np[index], compute_dtype),
            int(integer_statistics_np[index, 2]),
        )
        for index in range(length)
    ]


def _stochastic_ot_swap_sliced_owner_r3_cuda(
    x: Array,
    y: Array,
    **kwargs: object,
) -> SwapOTResult:
    compute_dtype = _validate_compute_dtype(
        str(kwargs.get("compute_dtype", DEFAULT_COMPUTE_DTYPE))
    )
    if compute_dtype != "float32":
        return _stochastic_ot_swap_sliced_owner_r3_cuda_impl(x, y, **kwargs)

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency.
        raise ImportError("backend='cuda' requires PyTorch.") from exc

    matmul_backend = torch.backends.cuda.matmul
    if hasattr(matmul_backend, "fp32_precision"):
        previous_fp32_precision = matmul_backend.fp32_precision
        matmul_backend.fp32_precision = "ieee"
        try:
            return _stochastic_ot_swap_sliced_owner_r3_cuda_impl(
                x,
                y,
                **kwargs,
            )
        finally:
            matmul_backend.fp32_precision = previous_fp32_precision

    previous_allow_tf32 = bool(matmul_backend.allow_tf32)
    matmul_backend.allow_tf32 = False
    try:
        return _stochastic_ot_swap_sliced_owner_r3_cuda_impl(x, y, **kwargs)
    finally:
        matmul_backend.allow_tf32 = previous_allow_tf32


def _stochastic_ot_swap_sliced_owner_r3_cuda_impl(
    x: Array,
    y: Array,
    *,
    num_epochs: int,
    init: InitMode,
    init_policy: Optional[InitPolicy],
    random_state: Optional[int],
    initial_sigma: Optional[Array],
    initial_direction: Optional[Array],
    patience: int,
    min_epochs: int,
    stopping_rule: StoppingRuleName,
    target_cost: Optional[float],
    stationarity_threshold: Optional[float],
    stationarity_warmup_epoch: Optional[int],
    stationarity_ema_decay: Optional[float],
    stationarity_patience: Optional[int],
    batch_size: int,
    max_iterations: int,
    stopping_granularity: StoppingGranularity,
    compute_dtype: ComputeDType,
    recompute_final_cost: bool,
    verbose: bool,
) -> SwapOTResult:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on optional torch install.
        raise ImportError("backend='cuda' requires PyTorch.") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("backend='cuda' requires torch.cuda.is_available().")
    if _triton is None:
        raise ImportError("backend='cuda' requires the Triton package.")

    # The public solver entry has already converted and validated both clouds.
    torch_device = torch.device("cuda")
    n, d = x.shape
    torch_dtype = (
        torch.float32 if compute_dtype == "float32" else torch.float64
    )
    rng = np.random.default_rng(random_state)
    iteration_mode = stopping_granularity == "iteration"
    cuda_policy = _resolve_cuda_execution_policy(
        n=n,
        d=d,
        compute_dtype=compute_dtype,
        hardware=_cuda_hardware_info(torch, torch_device),
        directions_per_iteration=batch_size,
        max_iterations=max_iterations,
        stopping_granularity=stopping_granularity,
        stopping_rule=stopping_rule,
        target_cost=target_cost,
        verbose=verbose,
    )
    use_cuda_graph = bool(
        cuda_policy.graph_enabled
        and iteration_mode
        and num_epochs % batch_size == 0
        and hasattr(torch.cuda, "CUDAGraph")
    )

    initialization_start = time.perf_counter()
    if initial_sigma is not None:
        sigma_np = initial_sigma.copy()
        effective_init_policy = "provided"
    elif init_policy is None:
        sigma_np = initialize_permutation(n, rng, init=init)
        effective_init_policy = str(init)
    else:
        sigma_np = _build_initial_permutation(
            x,
            y,
            rng,
            init_policy=init_policy,
            compute_dtype=compute_dtype,
            initial_direction=initial_direction,
        )
        effective_init_policy = str(init_policy)

    directions_np = _sample_projection_directions_for_budget(
        d,
        num_epochs,
        batch_size,
        rng,
        compute_dtype=compute_dtype,
    )

    _warn_cuda_host_layout_copies(x, y)
    # Triton coordinate loads require row-major storage. Prepare and upload
    # each cloud separately so temporary host copies are not held together.
    x_t = torch.as_tensor(
        _prepare_cuda_host_point_cloud(x), dtype=torch_dtype, device=torch_device
    )
    y_t = torch.as_tensor(
        _prepare_cuda_host_point_cloud(y), dtype=torch_dtype, device=torch_device
    )
    sigma_t = torch.as_tensor(sigma_np, dtype=torch.long, device=torch_device)
    directions_t = torch.as_tensor(
        directions_np,
        dtype=torch_dtype,
        device=torch_device,
    )
    source_indices = torch.arange(n, dtype=torch.long, device=torch_device)
    statistics_capacity = (
        min(num_epochs, batch_size * cuda_policy.q_flush)
        if iteration_mode
        else 1
    )
    no_pack_state = _make_triton_r3_no_pack_state(
        torch,
        n=n,
        device=torch_device,
        statistics_capacity=(batch_size if use_cuda_graph else statistics_capacity),
        floating_dtype=torch_dtype,
    )
    host_integer_statistics = torch.empty(
        (statistics_capacity, 3),
        dtype=torch.long,
        device="cpu",
        pin_memory=True,
    )
    host_floating_statistics = torch.empty(
        (statistics_capacity,),
        dtype=torch_dtype,
        device="cpu",
        pin_memory=True,
    )
    scalar_sync_phases = 0
    round_runtime_per_round: List[float] = []

    compile_warmup_sec = _warm_up_triton_r3_no_pack(
        torch,
        state=no_pack_state,
        x=x_t,
        y=y_t,
        sigma=sigma_t,
        source_indices=source_indices,
        block_size=cuda_policy.b_selector,
        delta_block_n=cuda_policy.b_delta,
    )

    current_cost_t = _torch_compute_total_cost(torch, x_t, y_t, sigma_t)
    current_cost = _compute_scalar(current_cost_t.item(), compute_dtype)
    initial_cost = _compute_scalar(current_cost, compute_dtype)
    graph_executor = (
        _make_cuda_graph_iteration_executor(
            torch,
            x=x_t,
            y=y_t,
            sigma=sigma_t,
            source_indices=source_indices,
            scratch_state=no_pack_state,
            statistics_capacity=statistics_capacity,
            directions_per_iteration=batch_size,
            block_size=cuda_policy.b_selector,
            delta_block_n=cuda_policy.b_delta,
        )
        if use_cuda_graph
        else None
    )
    initialization_runtime = (
        time.perf_counter()
        - initialization_start
        - compile_warmup_sec
    )

    history: List[float] = [current_cost]
    swaps_per_epoch: List[int] = []
    proposal_disagreement_fraction: List[float] = []
    negative_delta_fraction: List[float] = []
    accepted_fraction: List[float] = []
    pairing_mode_per_epoch: List[str] = []
    proposal_pair_count_per_epoch: List[int] = []
    epoch_runtime_per_epoch: List[float] = []
    cost_improvement_per_epoch: List[float] = []
    relative_cost_improvement_per_epoch: List[float] = []
    stopping_diagnostics_per_epoch: List[Dict[str, object]] = []
    iteration_direction_counts: List[int] = []
    swaps_per_iteration: List[int] = []
    proposal_pair_count_per_iteration: List[int] = []
    accepted_delta_sum_per_iteration: List[float] = []
    cost_improvement_per_iteration: List[float] = []
    relative_cost_improvement_per_iteration: List[float] = []
    stopping_diagnostics_per_iteration: List[Dict[str, object]] = []
    iteration_runtime_per_iteration: List[float] = []
    stopper = _build_stopping_rule(
        stopping_rule=stopping_rule,
        target_cost=target_cost,
        legacy_patience=patience,
        legacy_min_epochs=min_epochs,
        stationarity_threshold=stationarity_threshold,
        stationarity_warmup_epoch=stationarity_warmup_epoch,
        stationarity_ema_decay=stationarity_ema_decay,
        stationarity_patience=stationarity_patience,
        compute_dtype=compute_dtype,
    )
    stopping_reason = ""
    stopping_epoch = 0
    stopping_iteration = 0

    zero_swap_streak = 0
    direction_steps_completed = 0
    projection_directions_started = 0
    projection_batch_position = cuda_policy.n_d
    current_projection_batch_size = 0
    statistics_buffer_position = 0
    directions_in_current_iteration = 0
    pending_iteration_direction_counts: List[int] = []
    checkpoint_start_time = 0.0
    x_orders = None
    y_orders = None
    graph_skip_epochs = 0
    descent_start = time.perf_counter()

    if verbose:
        print(f"Initial cost: {current_cost:.6f}")

    for epoch in range(1, num_epochs + 1):
        if graph_skip_epochs:
            graph_skip_epochs -= 1
            continue
        epoch_start = time.perf_counter()
        if statistics_buffer_position == 0:
            checkpoint_start_time = epoch_start
        if projection_batch_position >= current_projection_batch_size:
            batch_start = projection_directions_started
            batch_end = min(
                batch_start + cuda_policy.n_d,
                num_epochs,
            )
            directions_batch = directions_t[batch_start:batch_end]
            current_projection_batch_size = batch_end - batch_start

            # ``n_d`` batches order preparation independently of the semantic
            # iteration width. Keep each projection GEMM at that historical
            # width, writing into the larger order batch, so FP32 reduction
            # details and frozen direction trajectories remain bitwise stable.
            x_proj = torch.empty(
                (current_projection_batch_size, n),
                dtype=torch_dtype,
                device=torch_device,
            )
            y_proj = torch.empty_like(x_proj)
            x_transpose = x_t.transpose(0, 1)
            y_transpose = y_t.transpose(0, 1)
            for projection_start in range(
                0,
                current_projection_batch_size,
                batch_size,
            ):
                projection_end = min(
                    projection_start + batch_size,
                    current_projection_batch_size,
                )
                direction_slab = directions_batch[
                    projection_start:projection_end
                ]
                torch.mm(
                    direction_slab,
                    x_transpose,
                    out=x_proj[projection_start:projection_end],
                )
                torch.mm(
                    direction_slab,
                    y_transpose,
                    out=y_proj[projection_start:projection_end],
                )
            x_orders, y_orders = (
                torch.argsort(x_proj, dim=1),
                torch.argsort(y_proj, dim=1),
            )
            del x_proj, y_proj
            projection_batch_position = 0
            projection_directions_started = batch_end

        effective_epoch = epoch
        if graph_executor is not None:
            graph_end = projection_batch_position + batch_size
            if graph_end > current_projection_batch_size:
                raise RuntimeError(
                    "CUDA Graph iteration crosses a prepared-order batch."
                )
            graph_executor.x_orders.copy_(
                x_orders[projection_batch_position:graph_end]
            )
            graph_executor.y_orders.copy_(
                y_orders[projection_batch_position:graph_end]
            )
            projection_batch_position = graph_end
            graph_executor.graph.replay()
            statistics_buffer_position += batch_size
            directions_in_current_iteration = batch_size
            graph_skip_epochs = batch_size - 1
            effective_epoch = epoch + batch_size - 1
        else:
            bookkeeping_slot = (
                statistics_buffer_position if iteration_mode else 0
            )
            _launch_triton_r3_direction(
                torch,
                x=x_t,
                y=y_t,
                sigma=sigma_t,
                x_order=x_orders[projection_batch_position],
                y_order=y_orders[projection_batch_position],
                state=no_pack_state,
                bookkeeping_slot=bookkeeping_slot,
                block_size=cuda_policy.b_selector,
                delta_block_n=cuda_policy.b_delta,
            )
            projection_batch_position += 1

        if iteration_mode:
            if graph_executor is None:
                statistics_buffer_position += 1
                directions_in_current_iteration += 1
            iteration_finished = (
                directions_in_current_iteration >= batch_size
                or effective_epoch == num_epochs
            )
            if not iteration_finished:
                continue
            pending_iteration_direction_counts.append(
                directions_in_current_iteration
            )
            directions_in_current_iteration = 0
            if (
                len(pending_iteration_direction_counts) < cuda_policy.q_flush
                and effective_epoch < num_epochs
            ):
                continue

            if graph_executor is None:
                statistics_records = _flush_triton_r3_statistics(
                    torch,
                    state=no_pack_state,
                    host_integer_statistics=host_integer_statistics,
                    host_floating_statistics=host_floating_statistics,
                    length=statistics_buffer_position,
                    compute_dtype=compute_dtype,
                    device=torch_device,
                )
            else:
                statistics_records = _flush_cuda_statistics(
                    torch,
                    selected_count=graph_executor.selected_count,
                    accepted_count=graph_executor.accepted_count,
                    accepted_delta_sum=graph_executor.accepted_delta_sum,
                    disagreement_count=graph_executor.disagreement_count,
                    host_integer_statistics=host_integer_statistics,
                    host_floating_statistics=host_floating_statistics,
                    length=statistics_buffer_position,
                    compute_dtype=compute_dtype,
                    device=torch_device,
                )
                graph_executor.replay_index.zero_()
            scalar_sync_phases += 1
            checkpoint_runtime = float(
                time.perf_counter() - checkpoint_start_time
            )
            amortized_iteration_runtime = (
                checkpoint_runtime / len(pending_iteration_direction_counts)
            )
            statistics_offset = 0
            stop_requested = False
            for round_length in pending_iteration_direction_counts:
                iteration_statistics = statistics_records[
                    statistics_offset : statistics_offset + round_length
                ]
                statistics_offset += round_length
                iteration_number = len(iteration_direction_counts) + 1
                previous_cost = _compute_scalar(history[-1], compute_dtype)
                iteration_pairs = 0
                iteration_swaps = 0
                iteration_delta_sum = _compute_scalar(0.0, compute_dtype)
                for statistics in iteration_statistics:
                    (
                        num_pairs,
                        swaps_this_direction,
                        accepted_delta_sum,
                        _disagreement_count,
                    ) = statistics
                    iteration_pairs += num_pairs
                    iteration_swaps += swaps_this_direction
                    iteration_delta_sum = _compute_scalar(
                        iteration_delta_sum + accepted_delta_sum,
                        compute_dtype,
                    )
                    # Keep the historical per-direction host accumulation order.
                    current_cost = _compute_scalar(
                        current_cost + accepted_delta_sum,
                        compute_dtype,
                    )

                direction_steps_completed += round_length
                history.append(_compute_scalar(current_cost, compute_dtype))
                iteration_direction_counts.append(round_length)
                swaps_per_iteration.append(iteration_swaps)
                proposal_pair_count_per_iteration.append(iteration_pairs)
                accepted_delta_sum_per_iteration.append(iteration_delta_sum)
                cost_improvement = _compute_scalar(
                    previous_cost - current_cost,
                    compute_dtype,
                )
                cost_improvement_per_iteration.append(cost_improvement)
                relative_cost_improvement_per_iteration.append(
                    _relative_cost_improvement(
                        cost_improvement,
                        previous_cost,
                        compute_dtype,
                    )
                )
                iteration_runtime_per_iteration.append(
                    amortized_iteration_runtime
                )
                round_runtime_per_round.append(amortized_iteration_runtime)

                if iteration_swaps == 0:
                    zero_swap_streak += 1
                else:
                    zero_swap_streak = 0

                decision = stopper.update(
                    StoppingState(
                        epoch=iteration_number,
                        max_epochs=max_iterations,
                        num_points=n,
                        current_cost=float(current_cost),
                        zero_swap_streak=zero_swap_streak,
                        swaps_this_epoch=iteration_swaps,
                        accepted_delta_sum=float(iteration_delta_sum),
                    )
                )
                iteration_diagnostics = dict(decision.diagnostics)
                iteration_diagnostics.update(
                    {
                        "stopping_granularity": "iteration",
                        "stopping_parameter_unit": "iteration",
                        "iteration": int(iteration_number),
                        "max_iterations": int(max_iterations),
                        "direction_steps_completed": int(
                            direction_steps_completed
                        ),
                        "directions_this_iteration": int(round_length),
                        "accepted_swaps_this_iteration": int(iteration_swaps),
                        "selected_pairs_this_iteration": int(iteration_pairs),
                        "accepted_delta_sum_this_iteration": float(
                            iteration_delta_sum
                        ),
                    }
                )
                stopping_diagnostics_per_iteration.append(
                    iteration_diagnostics
                )
                if verbose:
                    print(
                        f"Iteration {iteration_number:4d}: "
                        f"directions = {round_length:3d}, "
                        f"cost = {current_cost:.6f}, "
                        f"swaps = {iteration_swaps:3d}"
                    )
                if decision.stop:
                    stopping_reason = decision.reason
                    stopping_epoch = direction_steps_completed
                    stopping_iteration = iteration_number
                    if verbose:
                        print(
                            f"Stopping at iteration {iteration_number} "
                            f"(direction step {direction_steps_completed}): "
                            f"{decision.reason}."
                        )
                    stop_requested = True
                    break
            statistics_buffer_position = 0
            pending_iteration_direction_counts.clear()
            if stop_requested:
                break
            continue

        statistics = _flush_triton_r3_statistics(
            torch,
            state=no_pack_state,
            host_integer_statistics=host_integer_statistics,
            host_floating_statistics=host_floating_statistics,
            length=1,
            compute_dtype=compute_dtype,
            device=torch_device,
        )[0]
        scalar_sync_phases += 1
        direction_steps_completed = epoch
        num_pairs, swaps_this_epoch, accepted_delta_sum, disagreement_count = (
            statistics
        )
        previous_cost = _compute_scalar(history[-1], compute_dtype)
        current_cost = _compute_scalar(
            current_cost + accepted_delta_sum,
            compute_dtype,
        )
        history.append(_compute_scalar(current_cost, compute_dtype))
        swaps_per_epoch.append(swaps_this_epoch)
        proposal_pair_count_per_epoch.append(num_pairs)
        proposal_disagreement_fraction.append(
            _compute_ratio(disagreement_count, n, compute_dtype)
        )
        if num_pairs > 0:
            negative_delta_fraction.append(
                _compute_ratio(swaps_this_epoch, num_pairs, compute_dtype)
            )
            accepted_fraction.append(
                _compute_ratio(swaps_this_epoch, num_pairs, compute_dtype)
            )
        else:
            negative_delta_fraction.append(
                _compute_scalar(0.0, compute_dtype)
            )
            accepted_fraction.append(
                _compute_scalar(0.0, compute_dtype)
            )
        pairing_mode_per_epoch.append("sliced_1d:owner:cuda_no_pack_r3")

        if verbose:
            print(
                f"Epoch {epoch:4d}: cost = {current_cost:.6f}, "
                f"swaps = {swaps_this_epoch:3d}, "
                "pairing = cuda_sliced_1d:r3:no_pack"
            )

        if swaps_this_epoch == 0:
            zero_swap_streak += 1
        else:
            zero_swap_streak = 0

        cost_improvement = _compute_scalar(
            previous_cost - current_cost,
            compute_dtype,
        )
        cost_improvement_per_epoch.append(cost_improvement)
        relative_cost_improvement_per_epoch.append(
            _relative_cost_improvement(
                cost_improvement,
                previous_cost,
                compute_dtype,
            )
        )
        epoch_runtime_per_epoch.append(
            float(time.perf_counter() - epoch_start)
        )
        decision = stopper.update(
            StoppingState(
                epoch=epoch,
                max_epochs=num_epochs,
                num_points=n,
                current_cost=float(current_cost),
                zero_swap_streak=zero_swap_streak,
                swaps_this_epoch=swaps_this_epoch,
                accepted_delta_sum=float(-cost_improvement),
            )
        )
        stopping_diagnostics_per_epoch.append(decision.diagnostics)
        if decision.stop:
            stopping_reason = decision.reason
            stopping_epoch = epoch
            stopping_iteration = int(math.ceil(epoch / batch_size))
            if verbose:
                print(
                    f"Stopping at epoch {epoch}: {decision.reason}."
                )
            break

    recomputed_final_cost: Optional[np.floating] = None
    accumulated_cost_error = _compute_scalar(0.0, compute_dtype)
    if recompute_final_cost:
        recomputed_cost_t = _torch_compute_total_cost(torch, x_t, y_t, sigma_t)
        recomputed_final_cost = _compute_scalar(
            recomputed_cost_t.item(),
            compute_dtype,
        )
        accumulated_cost_error = _compute_scalar(
            np.abs(recomputed_final_cost - current_cost),
            compute_dtype,
        )

    sigma_final = sigma_t.detach().cpu().numpy()
    epochs_run = direction_steps_completed
    batches_built = int(math.ceil(epochs_run / batch_size)) if epochs_run else 0
    if not stopping_reason:
        stopping_reason = stopper.final_reason(
            len(swaps_per_iteration) if iteration_mode else epochs_run,
            max_iterations if iteration_mode else num_epochs,
        )
        if iteration_mode and stopping_reason == "max_epochs":
            stopping_reason = "max_iterations"
        stopping_epoch = epochs_run
        stopping_iteration = (
            len(swaps_per_iteration)
            if iteration_mode
            else int(math.ceil(epochs_run / batch_size))
        )
    descent_runtime = time.perf_counter() - descent_start
    total_runtime = initialization_runtime + descent_runtime
    final_cost = float(current_cost)
    return SwapOTResult(
        sigma=sigma_final,
        cost=final_cost,
        initial_cost=float(initial_cost),
        final_cost=final_cost,
        history=[float(value) for value in history],
        swaps_per_epoch=swaps_per_epoch,
        epochs_run=epochs_run,
        initialization_runtime=initialization_runtime,
        descent_runtime=descent_runtime,
        total_runtime=total_runtime,
        init_policy=effective_init_policy,
        proposal_disagreement_fraction=[
            float(value) for value in proposal_disagreement_fraction
        ],
        negative_delta_fraction=[
            float(value) for value in negative_delta_fraction
        ],
        accepted_fraction=[float(value) for value in accepted_fraction],
        pairing_mode_per_epoch=pairing_mode_per_epoch,
        sliced_fresh_direction_batch_size=batch_size,
        sliced_fresh_direction_batches_built=batches_built,
        proposal_pair_count_per_epoch=proposal_pair_count_per_epoch,
        epoch_runtime_per_epoch=epoch_runtime_per_epoch,
        cost_improvement_per_epoch=[
            float(value) for value in cost_improvement_per_epoch
        ],
        relative_cost_improvement_per_epoch=[
            float(value) for value in relative_cost_improvement_per_epoch
        ],
        stopping_diagnostics_per_epoch=stopping_diagnostics_per_epoch,
        stopping_rule=stopper.name,
        stopping_reason=stopping_reason,
        stopping_epoch=stopping_epoch,
        target_cost=target_cost,
        stationarity_threshold=(
            float(stopper.threshold) if hasattr(stopper, "threshold") else None
        ),
        stationarity_warmup_epoch=(
            int(stopper.warmup_epoch) if hasattr(stopper, "warmup_epoch") else None
        ),
        stationarity_ema_decay=(
            float(stopper.ema_decay) if hasattr(stopper, "ema_decay") else None
        ),
        stationarity_patience=(
            int(stopper.patience) if hasattr(stopper, "threshold") else None
        ),
        backend="cuda",
        device=str(torch_device),
        recomputed_final_cost=(
            None
            if recomputed_final_cost is None
            else float(recomputed_final_cost)
        ),
        accumulated_cost_error=float(accumulated_cost_error),
        direction_steps_completed=epochs_run,
        direction_batch_size=batch_size,
        rounds_started=batches_built,
        full_rounds_completed=epochs_run // batch_size,
        scalar_sync_phases=scalar_sync_phases,
        bookkeeping_d2h_transfers=2 * scalar_sync_phases,
        epoch_runtime_granularity=("iteration" if iteration_mode else "direction_step"),
        round_runtime_per_round=round_runtime_per_round,
        direction_steps_requested=num_epochs,
        max_iterations=max_iterations,
        directions_per_iteration=batch_size,
        iterations_started=batches_built,
        iterations_completed=(
            len(iteration_direction_counts)
            if iteration_mode
            else _direction_mode_iterations_completed(
                epochs_run,
                num_epochs,
                batch_size,
            )
        ),
        full_iterations_completed=epochs_run // batch_size,
        final_iteration_partial=bool(
            epochs_run and epochs_run % batch_size != 0
        ),
        directions_in_final_iteration=(
            epochs_run % batch_size
            if epochs_run % batch_size
            else (batch_size if epochs_run else 0)
        ),
        selected_pairs_total=int(
            sum(proposal_pair_count_per_iteration)
            if iteration_mode
            else sum(proposal_pair_count_per_epoch)
        ),
        accepted_swaps_total=int(
            sum(swaps_per_iteration)
            if iteration_mode
            else sum(swaps_per_epoch)
        ),
        runtime_granularity=("iteration" if iteration_mode else "direction"),
        history_granularity=("iteration" if iteration_mode else "direction"),
        stopping_granularity=stopping_granularity,
        stopping_iteration=stopping_iteration,
        iteration_history=(
            [float(value) for value in history] if iteration_mode else []
        ),
        iteration_direction_counts=iteration_direction_counts,
        swaps_per_iteration=swaps_per_iteration,
        proposal_pair_count_per_iteration=proposal_pair_count_per_iteration,
        accepted_delta_sum_per_iteration=[
            float(value) for value in accepted_delta_sum_per_iteration
        ],
        cost_improvement_per_iteration=[
            float(value) for value in cost_improvement_per_iteration
        ],
        relative_cost_improvement_per_iteration=(
            [
                float(value)
                for value in relative_cost_improvement_per_iteration
            ]
        ),
        stopping_diagnostics_per_iteration=stopping_diagnostics_per_iteration,
        iteration_runtime_per_iteration=iteration_runtime_per_iteration,
    )


def _torch_build_tau(
    torch_module: object,
    n: int,
    x_order: object,
    y_order: object,
    device: object,
) -> object:
    tau = torch_module.empty(n, dtype=torch_module.long, device=device)
    tau[x_order] = y_order
    return tau


# Backend dispatch and the NumPy solve loop.


def stochastic_ot_swap(
    x: Array,
    y: Array,
    *,
    num_epochs: Optional[int] = None,
    max_epochs: Optional[int] = None,
    max_iterations: Optional[int] = None,
    init: InitMode = "identity",
    init_policy: Optional[InitPolicy] = None,
    random_state: Optional[int] = None,
    initial_sigma: Optional[Array] = None,
    initial_direction: Optional[Array] = None,
    patience: int = 20,
    min_epochs: int = 10,
    stopping_rule: StoppingRuleName = DEFAULT_STOPPING_RULE,
    target_cost: Optional[float] = None,
    stationarity_threshold: Optional[float] = None,
    stationarity_warmup_epoch: Optional[int] = None,
    stationarity_ema_decay: Optional[float] = None,
    stationarity_patience: Optional[int] = None,
    directions_per_iteration: Optional[int] = None,
    direction_batch_size: Optional[int] = None,
    sliced_fresh_direction_batch_size: Optional[int] = None,
    stopping_granularity: Optional[StoppingGranularity] = None,
    backend: Backend = "numpy",
    device: str = "cpu",
    verbose: bool = False,
    compute_dtype: ComputeDType = DEFAULT_COMPUTE_DTYPE,
    recompute_final_cost: bool = False,
) -> SwapOTResult:
    compute_dtype = _validate_compute_dtype(compute_dtype)
    execution_plan = _resolve_execution_plan(
        num_epochs=num_epochs,
        max_epochs=max_epochs,
        max_iterations=max_iterations,
        directions_per_iteration=directions_per_iteration,
        direction_batch_size=direction_batch_size,
        sliced_fresh_direction_batch_size=sliced_fresh_direction_batch_size,
        stopping_granularity=stopping_granularity,
    )
    num_epochs = execution_plan.direction_steps
    effective_direction_batch_size = execution_plan.directions_per_iteration
    effective_stopping_granularity = execution_plan.stopping_granularity

    if patience <= 0:
        raise ValueError("patience must be positive.")
    if min_epochs < 0:
        raise ValueError("min_epochs must be nonnegative.")
    if backend not in BACKENDS:
        raise ValueError("backend must be 'numpy' or 'cuda'.")
    if backend == "numpy" and device != "cpu":
        raise ValueError("backend='numpy' supports only device='cpu'.")
    if init_policy is not None and init_policy not in ("random", "sliced_1d"):
        raise ValueError("init_policy must be None, 'random', or 'sliced_1d'.")
    if initial_sigma is not None and (
        init_policy is not None
        or init != "identity"
        or initial_direction is not None
    ):
        raise ValueError(
            "initial_sigma cannot be combined with init_policy, "
            "initial_direction, or a non-default init value."
        )
    if initial_direction is not None and (
        init_policy != "sliced_1d" or init != "identity"
    ):
        raise ValueError(
            "initial_direction requires init_policy='sliced_1d' and cannot be "
            "combined with a non-default init value."
        )
    if not isinstance(recompute_final_cost, (bool, np.bool_)):
        raise ValueError("recompute_final_cost must be a boolean.")

    x, y = _validate_point_clouds(x, y, compute_dtype=compute_dtype)
    n = x.shape[0]
    validated_initial_sigma = (
        None
        if initial_sigma is None
        else _validate_initial_sigma(initial_sigma, n)
    )
    if backend == "cuda":
        return _stochastic_ot_swap_sliced_owner_r3_cuda(
            x,
            y,
            num_epochs=num_epochs,
            init=init,
            init_policy=init_policy,
            random_state=random_state,
            initial_sigma=validated_initial_sigma,
            initial_direction=initial_direction,
            patience=patience,
            min_epochs=min_epochs,
            stopping_rule=stopping_rule,
            target_cost=target_cost,
            stationarity_threshold=stationarity_threshold,
            stationarity_warmup_epoch=stationarity_warmup_epoch,
            stationarity_ema_decay=stationarity_ema_decay,
            stationarity_patience=stationarity_patience,
            batch_size=effective_direction_batch_size,
            max_iterations=execution_plan.max_iterations,
            stopping_granularity=effective_stopping_granularity,
            compute_dtype=compute_dtype,
            recompute_final_cost=bool(recompute_final_cost),
            verbose=verbose,
        )

    rng = np.random.default_rng(random_state)
    iteration_mode = effective_stopping_granularity == "iteration"

    initialization_start = time.perf_counter()
    if validated_initial_sigma is not None:
        sigma = validated_initial_sigma.copy()
        effective_init_policy = "provided"
    elif init_policy is None:
        sigma = initialize_permutation(n, rng, init=init)
        effective_init_policy = str(init)
    else:
        sigma = _build_initial_permutation(
            x,
            y,
            rng,
            init_policy=init_policy,
            compute_dtype=compute_dtype,
            initial_direction=initial_direction,
        )
        effective_init_policy = str(init_policy)
    current_cost = _compute_total_cost(x, y, sigma)
    initial_cost = _compute_scalar(current_cost, compute_dtype)
    initialization_runtime = time.perf_counter() - initialization_start

    descent_start = time.perf_counter()
    sliced_fresh_direction_batch_state = SlicedFreshDirectionBatchState(
        x=x,
        y=y,
        rng=rng,
        batch_size=effective_direction_batch_size,
        source_indices=np.arange(n, dtype=int),
        inv_sigma_buffer=np.empty(n, dtype=int),
        used_buffer=np.empty(n, dtype=bool),
        pair_buffer=np.empty((n, 2), dtype=int),
        edge_pos_buffer=np.arange(n, dtype=int),
        best_pos_buffer=np.empty(n, dtype=int),
        remaining_buffer=np.empty(n, dtype=bool),
        selected_mask_buffer=np.empty(n, dtype=bool),
        selected_positions_buffer=np.empty(n, dtype=int),
        directions_remaining=(num_epochs if iteration_mode else None),
    )
    if compute_dtype != DEFAULT_COMPUTE_DTYPE:
        setattr(
            sliced_fresh_direction_batch_state,
            "_compute_dtype",
            compute_dtype,
        )

    history: List[float] = [current_cost]
    swaps_per_epoch: List[int] = []
    proposal_disagreement_fraction: List[float] = []
    negative_delta_fraction: List[float] = []
    accepted_fraction: List[float] = []
    pairing_mode_per_epoch: List[str] = []
    proposal_pair_count_per_epoch: List[int] = []
    epoch_runtime_per_epoch: List[float] = []
    cost_improvement_per_epoch: List[float] = []
    relative_cost_improvement_per_epoch: List[float] = []
    stopping_diagnostics_per_epoch: List[Dict[str, object]] = []
    iteration_direction_counts: List[int] = []
    swaps_per_iteration: List[int] = []
    proposal_pair_count_per_iteration: List[int] = []
    accepted_delta_sum_per_iteration: List[float] = []
    cost_improvement_per_iteration: List[float] = []
    relative_cost_improvement_per_iteration: List[float] = []
    stopping_diagnostics_per_iteration: List[Dict[str, object]] = []
    iteration_runtime_per_iteration: List[float] = []
    stopper = _build_stopping_rule(
        stopping_rule=stopping_rule,
        target_cost=target_cost,
        legacy_patience=patience,
        legacy_min_epochs=min_epochs,
        stationarity_threshold=stationarity_threshold,
        stationarity_warmup_epoch=stationarity_warmup_epoch,
        stationarity_ema_decay=stationarity_ema_decay,
        stationarity_patience=stationarity_patience,
        compute_dtype=compute_dtype,
    )
    stopping_reason = ""
    stopping_epoch = 0
    stopping_iteration = 0
    zero_swap_streak = 0
    direction_steps_completed = 0
    iteration_start_time = 0.0
    iteration_previous_cost = current_cost
    iteration_pairs = 0
    iteration_swaps = 0
    iteration_delta_sum = _compute_scalar(0.0, compute_dtype)
    iteration_directions = 0

    if verbose:
        print(f"Initial cost: {current_cost:.6f}")

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.perf_counter()
        if iteration_mode and (epoch - 1) % effective_direction_batch_size == 0:
            iteration_start_time = epoch_start
            iteration_previous_cost = _compute_scalar(
                history[-1],
                compute_dtype,
            )
            iteration_pairs = 0
            iteration_swaps = 0
            iteration_delta_sum = _compute_scalar(0.0, compute_dtype)
            iteration_directions = 0
        previous_cost = _compute_scalar(history[-1], compute_dtype)
        epoch_disagreement_fraction = _compute_scalar(0.0, compute_dtype)

        epoch_pairing_mode = "sliced_1d:owner"
        fresh_entry = next_sliced_fresh_direction_batch_entry(
            sliced_fresh_direction_batch_state
        )
        pairs, epoch_disagreement_fraction = (
            sliced_1d_precomputed_mutual_best_order_r3_pairs(
                fresh_entry,
                sigma,
                source_indices=sliced_fresh_direction_batch_state.source_indices,
                inv_sigma_buffer=sliced_fresh_direction_batch_state.inv_sigma_buffer,
                used_buffer=sliced_fresh_direction_batch_state.used_buffer,
                pair_buffer=sliced_fresh_direction_batch_state.pair_buffer,
                edge_pos_buffer=sliced_fresh_direction_batch_state.edge_pos_buffer,
                best_pos_buffer=sliced_fresh_direction_batch_state.best_pos_buffer,
                remaining_buffer=sliced_fresh_direction_batch_state.remaining_buffer,
                selected_mask_buffer=(
                    sliced_fresh_direction_batch_state.selected_mask_buffer
                ),
                selected_positions_buffer=(
                    sliced_fresh_direction_batch_state.selected_positions_buffer
                ),
            )
        )

        if not iteration_mode:
            proposal_pair_count_per_epoch.append(int(len(pairs)))

        swaps_this_epoch = 0
        negative_deltas = 0
        accepted_delta_sum_this_direction = _compute_scalar(
            0.0,
            compute_dtype,
        )

        if effective_direction_batch_size > 1 or iteration_mode:
            if iteration_mode:
                (
                    swaps_this_epoch,
                    negative_deltas,
                    accepted_delta_sum_this_direction,
                ) = _apply_disjoint_pair_swaps_vectorized_with_delta(
                    x, y, sigma, pairs
                )
            else:
                swaps_this_epoch, negative_deltas = (
                    apply_disjoint_pair_swaps_vectorized(
                        x, y, sigma, pairs
                    )
                )
        else:
            for i, j in pairs:
                delta = _pair_swap_delta(x, y, sigma, i, j)
                if delta < 0.0:
                    negative_deltas += 1
                    accepted_delta_sum_this_direction = _compute_scalar(
                        accepted_delta_sum_this_direction + delta,
                        compute_dtype,
                    )
                    sigma[i], sigma[j] = sigma[j], sigma[i]
                    swaps_this_epoch += 1

        if iteration_mode:
            current_cost = _compute_scalar(
                current_cost + accepted_delta_sum_this_direction,
                compute_dtype,
            )
            direction_steps_completed = epoch
            iteration_pairs += len(pairs)
            iteration_swaps += swaps_this_epoch
            iteration_delta_sum = _compute_scalar(
                iteration_delta_sum + accepted_delta_sum_this_direction,
                compute_dtype,
            )
            iteration_directions += 1
            iteration_finished = (
                iteration_directions == effective_direction_batch_size
                or epoch == num_epochs
            )
            if not iteration_finished:
                continue

            iteration_number = len(iteration_direction_counts) + 1
            history.append(_compute_scalar(current_cost, compute_dtype))
            iteration_direction_counts.append(iteration_directions)
            swaps_per_iteration.append(iteration_swaps)
            proposal_pair_count_per_iteration.append(iteration_pairs)
            accepted_delta_sum_per_iteration.append(iteration_delta_sum)
            cost_improvement = _compute_scalar(
                iteration_previous_cost - current_cost,
                compute_dtype,
            )
            cost_improvement_per_iteration.append(cost_improvement)
            relative_cost_improvement_per_iteration.append(
                _relative_cost_improvement(
                    cost_improvement,
                    iteration_previous_cost,
                    compute_dtype,
                )
            )
            iteration_runtime_per_iteration.append(
                float(time.perf_counter() - iteration_start_time)
            )

            if iteration_swaps == 0:
                zero_swap_streak += 1
            else:
                zero_swap_streak = 0

            decision = stopper.update(
                StoppingState(
                    epoch=iteration_number,
                    max_epochs=execution_plan.max_iterations,
                    num_points=n,
                    current_cost=float(current_cost),
                    zero_swap_streak=zero_swap_streak,
                    swaps_this_epoch=iteration_swaps,
                    accepted_delta_sum=float(iteration_delta_sum),
                )
            )
            iteration_diagnostics = dict(decision.diagnostics)
            iteration_diagnostics.update(
                {
                    "stopping_granularity": "iteration",
                    "stopping_parameter_unit": "iteration",
                    "iteration": int(iteration_number),
                    "max_iterations": int(execution_plan.max_iterations),
                    "direction_steps_completed": int(direction_steps_completed),
                    "directions_this_iteration": int(iteration_directions),
                    "accepted_swaps_this_iteration": int(iteration_swaps),
                    "selected_pairs_this_iteration": int(iteration_pairs),
                    "accepted_delta_sum_this_iteration": float(
                        iteration_delta_sum
                    ),
                }
            )
            stopping_diagnostics_per_iteration.append(iteration_diagnostics)
            if verbose:
                print(
                    f"Iteration {iteration_number:4d}: "
                    f"directions = {iteration_directions:3d}, "
                    f"cost = {current_cost:.6f}, "
                    f"swaps = {iteration_swaps:3d}"
                )
            if decision.stop:
                stopping_reason = decision.reason
                stopping_epoch = direction_steps_completed
                stopping_iteration = iteration_number
                if verbose:
                    print(
                        f"Stopping at iteration {iteration_number} "
                        f"(direction step {direction_steps_completed}): "
                        f"{decision.reason}."
                    )
                break
            continue

        current_cost = _compute_total_cost(x, y, sigma)
        history.append(current_cost)
        swaps_per_epoch.append(swaps_this_epoch)
        proposal_disagreement_fraction.append(epoch_disagreement_fraction)
        num_pairs = len(pairs)
        if num_pairs > 0:
            negative_delta_fraction.append(
                _compute_ratio(negative_deltas, num_pairs, compute_dtype)
            )
            accepted_fraction.append(
                _compute_ratio(swaps_this_epoch, num_pairs, compute_dtype)
            )
        else:
            negative_delta_fraction.append(
                _compute_scalar(0.0, compute_dtype)
            )
            accepted_fraction.append(
                _compute_scalar(0.0, compute_dtype)
            )
        pairing_mode_per_epoch.append(epoch_pairing_mode)

        if verbose:
            print(
                f"Epoch {epoch:4d}: cost = {current_cost:.6f}, "
                f"swaps = {swaps_this_epoch:3d}, pairing = sliced_1d"
            )

        if swaps_this_epoch == 0:
            zero_swap_streak += 1
        else:
            zero_swap_streak = 0

        cost_improvement = _compute_scalar(
            previous_cost - current_cost,
            compute_dtype,
        )
        cost_improvement_per_epoch.append(cost_improvement)
        relative_cost_improvement_per_epoch.append(
            _relative_cost_improvement(
                cost_improvement,
                previous_cost,
                compute_dtype,
            )
        )
        epoch_runtime_per_epoch.append(float(time.perf_counter() - epoch_start))
        decision = stopper.update(
            StoppingState(
                epoch=epoch,
                max_epochs=num_epochs,
                num_points=n,
                current_cost=float(current_cost),
                zero_swap_streak=zero_swap_streak,
                swaps_this_epoch=swaps_this_epoch,
                accepted_delta_sum=float(-cost_improvement),
            )
        )
        stopping_diagnostics_per_epoch.append(decision.diagnostics)
        if decision.stop:
            stopping_reason = decision.reason
            stopping_epoch = epoch
            if verbose:
                print(f"Stopping at epoch {epoch}: {decision.reason}.")
            break

    recomputed_final_cost: Optional[float] = None
    accumulated_cost_error = _compute_scalar(0.0, compute_dtype)
    if recompute_final_cost:
        recomputed_final_cost = _compute_total_cost(x, y, sigma)
        accumulated_cost_error = _compute_scalar(
            np.abs(recomputed_final_cost - current_cost),
            compute_dtype,
        )

    epochs_run = (
        direction_steps_completed if iteration_mode else len(swaps_per_epoch)
    )
    if not stopping_reason:
        stopping_reason = stopper.final_reason(
            len(swaps_per_iteration) if iteration_mode else epochs_run,
            execution_plan.max_iterations if iteration_mode else num_epochs,
        )
        if iteration_mode and stopping_reason == "max_epochs":
            stopping_reason = "max_iterations"
        stopping_epoch = epochs_run
        stopping_iteration = (
            len(swaps_per_iteration)
            if iteration_mode
            else int(math.ceil(epochs_run / effective_direction_batch_size))
        )
    descent_runtime = time.perf_counter() - descent_start
    total_runtime = initialization_runtime + descent_runtime
    final_cost = float(current_cost)
    return SwapOTResult(
        sigma=sigma,
        cost=final_cost,
        initial_cost=float(initial_cost),
        final_cost=final_cost,
        history=[float(value) for value in history],
        swaps_per_epoch=swaps_per_epoch,
        epochs_run=epochs_run,
        initialization_runtime=initialization_runtime,
        descent_runtime=descent_runtime,
        total_runtime=total_runtime,
        init_policy=effective_init_policy,
        proposal_disagreement_fraction=[
            float(value) for value in proposal_disagreement_fraction
        ],
        negative_delta_fraction=[
            float(value) for value in negative_delta_fraction
        ],
        accepted_fraction=[float(value) for value in accepted_fraction],
        pairing_mode_per_epoch=pairing_mode_per_epoch,
        sliced_fresh_direction_batch_size=effective_direction_batch_size,
        sliced_fresh_direction_batches_built=(
            sliced_fresh_direction_batch_state.batches_built
        ),
        proposal_pair_count_per_epoch=proposal_pair_count_per_epoch,
        epoch_runtime_per_epoch=epoch_runtime_per_epoch,
        cost_improvement_per_epoch=[
            float(value) for value in cost_improvement_per_epoch
        ],
        relative_cost_improvement_per_epoch=[
            float(value) for value in relative_cost_improvement_per_epoch
        ],
        stopping_diagnostics_per_epoch=stopping_diagnostics_per_epoch,
        stopping_rule=stopper.name,
        stopping_reason=stopping_reason,
        stopping_epoch=stopping_epoch,
        target_cost=target_cost,
        stationarity_threshold=(
            float(stopper.threshold) if hasattr(stopper, "threshold") else None
        ),
        stationarity_warmup_epoch=(
            int(stopper.warmup_epoch) if hasattr(stopper, "warmup_epoch") else None
        ),
        stationarity_ema_decay=(
            float(stopper.ema_decay) if hasattr(stopper, "ema_decay") else None
        ),
        stationarity_patience=(
            int(stopper.patience) if hasattr(stopper, "threshold") else None
        ),
        backend="numpy",
        device="cpu",
        recomputed_final_cost=(
            None
            if recomputed_final_cost is None
            else float(recomputed_final_cost)
        ),
        accumulated_cost_error=float(accumulated_cost_error),
        direction_steps_completed=epochs_run,
        direction_batch_size=effective_direction_batch_size,
        rounds_started=(
            sliced_fresh_direction_batch_state.batches_built
            if sliced_fresh_direction_batch_state is not None
            else 0
        ),
        full_rounds_completed=(
            epochs_run // effective_direction_batch_size
            if sliced_fresh_direction_batch_state is not None
            else 0
        ),
        epoch_runtime_granularity=(
            "iteration" if iteration_mode else "direction_step"
        ),
        round_runtime_per_round=(
            list(iteration_runtime_per_iteration) if iteration_mode else []
        ),
        direction_steps_requested=num_epochs,
        max_iterations=execution_plan.max_iterations,
        directions_per_iteration=effective_direction_batch_size,
        iterations_started=(
            len(iteration_direction_counts)
            if iteration_mode
            else (
                int(math.ceil(epochs_run / effective_direction_batch_size))
                if epochs_run
                else 0
            )
        ),
        iterations_completed=(
            len(iteration_direction_counts)
            if iteration_mode
            else _direction_mode_iterations_completed(
                epochs_run,
                num_epochs,
                effective_direction_batch_size,
            )
        ),
        full_iterations_completed=(
            epochs_run // effective_direction_batch_size
        ),
        final_iteration_partial=bool(
            epochs_run and epochs_run % effective_direction_batch_size != 0
        ),
        directions_in_final_iteration=(
            epochs_run % effective_direction_batch_size
            if epochs_run % effective_direction_batch_size
            else (effective_direction_batch_size if epochs_run else 0)
        ),
        selected_pairs_total=int(
            sum(proposal_pair_count_per_iteration)
            if iteration_mode
            else sum(proposal_pair_count_per_epoch)
        ),
        accepted_swaps_total=int(
            sum(swaps_per_iteration)
            if iteration_mode
            else sum(swaps_per_epoch)
        ),
        runtime_granularity=("iteration" if iteration_mode else "direction"),
        history_granularity=("iteration" if iteration_mode else "direction"),
        stopping_granularity=effective_stopping_granularity,
        stopping_iteration=(
            stopping_iteration
            if iteration_mode
            else (
                int(math.ceil(stopping_epoch / effective_direction_batch_size))
                if stopping_epoch
                else 0
            )
        ),
        iteration_history=(
            [float(value) for value in history] if iteration_mode else []
        ),
        iteration_direction_counts=iteration_direction_counts,
        swaps_per_iteration=swaps_per_iteration,
        proposal_pair_count_per_iteration=proposal_pair_count_per_iteration,
        accepted_delta_sum_per_iteration=[
            float(value) for value in accepted_delta_sum_per_iteration
        ],
        cost_improvement_per_iteration=[
            float(value) for value in cost_improvement_per_iteration
        ],
        relative_cost_improvement_per_iteration=(
            [
                float(value)
                for value in relative_cost_improvement_per_iteration
            ]
        ),
        stopping_diagnostics_per_iteration=stopping_diagnostics_per_iteration,
        iteration_runtime_per_iteration=iteration_runtime_per_iteration,
    )
