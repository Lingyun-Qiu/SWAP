"""Fail-fast CUDA smoke test for both numerical dtypes."""

import numpy as np

from swapot import solve


def main() -> None:
    try:
        import torch
        import triton
    except ImportError as exc:
        raise SystemExit('Install CUDA-enabled PyTorch and pip install -e ".[cuda]"') from exc
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; this smoke test requires an NVIDIA GPU.")
    print(f"GPU: {torch.cuda.get_device_name()}; PyTorch: {torch.__version__}; Triton: {triton.__version__}")
    rng = np.random.default_rng(200)
    x = rng.normal(size=(257, 8))
    y = rng.normal(size=(257, 8)) + 0.2
    for dtype in ("float64", "float32"):
        result = solve(x, y, device="cuda", compute_dtype=dtype, max_iterations=12,
                       random_state=200, recompute_final_cost=True)
        np.testing.assert_array_equal(np.sort(result.sigma), np.arange(len(x)))
        if result.backend != "cuda" or result.direction_steps_completed != 240:
            raise AssertionError("Expected 12 complete CUDA iterations (240 directions).")
        if not np.all(np.isfinite(result.iteration_history)) or np.any(np.diff(result.iteration_history) > 0):
            raise AssertionError("Expected finite, non-increasing iteration costs.")
        cost64 = float(np.sum((x - y[result.sigma]) ** 2))
        np.testing.assert_allclose(result.final_cost, cost64, rtol=3e-5 if dtype == "float32" else 1e-10)
        np.testing.assert_allclose(result.recomputed_final_cost, cost64, rtol=3e-5 if dtype == "float32" else 1e-10)
        print(f"{dtype}: PASS; cost {result.initial_cost:.6f} -> {result.final_cost:.6f}; "
              f"{result.iterations_completed} iterations, {result.accepted_swaps_total} accepted swaps")


if __name__ == "__main__":
    main()
