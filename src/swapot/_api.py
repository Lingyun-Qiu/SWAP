"""Public interface for equal-weight point-cloud matching."""

from typing import Literal

import numpy as np

from ._core import SwapOTResult, stochastic_ot_swap as _stochastic_ot_swap


def solve(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_iterations: int = 50,
    random_state: int | None = None,
    device: Literal["cpu", "cuda"] = "cpu",
    compute_dtype: Literal["float64", "float32"] = "float64",
    init_policy: Literal["random", "sliced_1d"] | None = None,
    initial_sigma: np.ndarray | None = None,
    initial_direction: np.ndarray | None = None,
    target_cost: float | None = None,
    recompute_final_cost: bool = False,
    verbose: bool = False,
) -> SwapOTResult:
    """Find a permutation matching equal-weight points under squared L2 cost.

    ``x`` and ``y`` are finite real NumPy arrays with the same shape ``(n, d)``,
    with n >= 2 and d >= 1. Inputs are not modified or normalized. CUDA accepts
    the same host arrays and returns a NumPy permutation.

    Each iteration applies exactly 20 sequential random projection directions.
    The budget is fixed unless ``target_cost`` is reached at a complete
    iteration boundary. Costs are sums, not means. This local descent does not
    certify a globally optimal assignment.

    With no initialization arguments, use a single sorted random projection.
    Set ``init_policy='random'`` for a random permutation, or provide an
    explicit ``initial_direction`` for projection initialization. Alternatively,
    provide a feasible ``initial_sigma`` and omit ``init_policy`` and
    ``initial_direction``. A warm start begins a fresh random stream; it is not
    an exact run resume.

    ``result.sigma[i]`` is the target row assigned to source row i.
    ``result.iteration_history`` contains the initial cost followed by each
    completed iteration's running cost. ``recompute_final_cost=True`` adds an
    independent final pass in the chosen compute dtype.

    A fixed seed controls initialization and projection directions. CUDA
    floating-point reductions may vary slightly between runs. Different
    dtypes, backends, or numerical environments can give different trajectories.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'.")
    # Reject unsupported data without changing valid core input arithmetic.
    for cloud in (x, y):
        values = np.asarray(cloud)
        if np.iscomplexobj(values):
            raise ValueError("Point clouds must be real-valued.")
        if values.ndim == 2 and values.shape[1] == 0:
            raise ValueError("Point clouds must have at least one coordinate.")
    if initial_direction is not None and np.iscomplexobj(initial_direction):
        raise ValueError("initial_direction must be real-valued.")
    effective_init = init_policy
    if initial_sigma is None and effective_init is None:
        effective_init = "sliced_1d"
    return _stochastic_ot_swap(
        x,
        y,
        max_iterations=max_iterations,
        directions_per_iteration=20,
        init_policy=effective_init,
        initial_sigma=initial_sigma,
        initial_direction=initial_direction,
        random_state=random_state,
        stopping_rule="fixed",
        target_cost=target_cost,
        backend="numpy" if device == "cpu" else "cuda",
        device=device,
        compute_dtype=compute_dtype,
        recompute_final_cost=recompute_final_cost,
        verbose=verbose,
    )
