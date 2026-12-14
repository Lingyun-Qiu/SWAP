"""Cosine matching by explicit row normalization and the existing squared-L2 solver.

For unit vectors, squared Euclidean cost is twice cosine cost (1 - similarity).
"""

import argparse

import numpy as np

from swapot import solve


def normalize_rows(values: np.ndarray) -> np.ndarray:
    """Return unit-length rows; reject complex, nonfinite, or zero-norm data."""
    if np.iscomplexobj(values):
        raise ValueError("Cosine matching requires real-valued vectors.")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("Expected a finite two-dimensional array.")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.all(np.isfinite(norms)):
        raise ValueError("Every row must have a finite, nonzero norm.")
    return values / norms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--compute-dtype", choices=("float64", "float32"), default="float64")
    args = parser.parse_args()
    if args.n < 2 or args.dim < 1 or args.iterations < 1:
        parser.error("--n must be >= 2; --dim and --iterations must be positive")

    rng = np.random.default_rng(args.seed)
    x = normalize_rows(rng.normal(size=(args.n, args.dim)))
    y = normalize_rows(rng.normal(size=(args.n, args.dim)) + 0.2)
    result = solve(x, y, max_iterations=args.iterations, random_state=args.seed,
                   device=args.device, compute_dtype=args.compute_dtype)

    # Evaluate only matched pairs in float64, without building an N-by-N matrix.
    similarities = np.sum(x * y[result.sigma], axis=1, dtype=np.float64)
    cosine_cost64 = float(np.mean(1.0 - similarities, dtype=np.float64))
    print(f"Normalized squared Euclidean cost sum (solver): {result.final_cost:.9f}")
    print(f"Mean cosine cost (solver sum / (2*N)): {result.final_cost / (2 * args.n):.9f}")
    print(f"Mean cosine cost (independent float64): {cosine_cost64:.9f}")
    print("Cosine cost is 1 - similarity; floating-point estimates may differ slightly.")


if __name__ == "__main__":
    main()
