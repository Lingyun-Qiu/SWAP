"""Solve in a shared PCA space, then continue SWAP in the original space.

This example stacks both clouds to fit PCA with NumPy SVD. The warm start
transfers the permutation. Costs in the two spaces measure different objectives.
"""

import argparse

import numpy as np

from swapot import solve


def mean_squared_cost(x: np.ndarray, y: np.ndarray, sigma: np.ndarray) -> float:
    """Evaluate an assignment independently of the solver's running cost."""
    residual = x.astype(np.float64) - y.astype(np.float64)[sigma]
    return float(np.sum(residual * residual, dtype=np.float64) / len(x))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--components", type=int, default=8)
    parser.add_argument("--coarse-iterations", type=int, default=5)
    parser.add_argument("--fine-iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--compute-dtype", choices=("float64", "float32"), default="float64")
    args = parser.parse_args()
    if args.n < 2 or args.dim < 2:
        parser.error("--n and --dim must both be >= 2")
    if not (1 <= args.components < args.dim and args.components <= min(2 * args.n, args.dim)):
        parser.error("--components must be >= 1, < dim, and <= min(2*n, dim)")
    if args.coarse_iterations < 1 or args.fine_iterations < 1:
        parser.error("both iteration budgets must be positive")

    # Two high-dimensional clouds with a shared low-rank structure and noise.
    rng = np.random.default_rng(args.seed)
    rank = min(8, args.dim)
    basis, _ = np.linalg.qr(rng.normal(size=(args.dim, rank)))
    x = rng.normal(size=(args.n, rank)) @ basis.T
    y = 1.2 * rng.normal(size=(args.n, rank)) @ basis.T + 0.2
    x = x + 0.05 * rng.normal(size=x.shape)
    y = y + 0.05 * rng.normal(size=y.shape)

    # Fit ONE mean and basis to both clouds, keeping their coordinate systems
    # aligned. New centered arrays leave the original inputs unchanged.
    joined = np.concatenate((x, y), axis=0)
    mean = joined.mean(axis=0)
    _, _, vt = np.linalg.svd(joined - mean, full_matrices=False)
    components = vt[:args.components].T
    x_pca = (x - mean) @ components
    y_pca = (y - mean) @ components

    options = dict(random_state=args.seed, device=args.device, compute_dtype=args.compute_dtype)
    coarse = solve(x_pca, y_pca, max_iterations=args.coarse_iterations, **options)
    coarse_cost = mean_squared_cost(x_pca, y_pca, coarse.sigma)
    handoff_cost = mean_squared_cost(x, y, coarse.sigma)

    # Only the feasible permutation transfers. This is a fresh solve, not a
    # continuation of the coarse RNG state; solve copies the supplied sigma.
    fine = solve(x, y, initial_sigma=coarse.sigma,
                 max_iterations=args.fine_iterations, **options)
    final_cost = mean_squared_cost(x, y, fine.sigma)

    print(f"PCA space ({args.components}D): mean squared cost = {coarse_cost:.6f}")
    print(f"Original space ({args.dim}D): handoff mean squared cost = {handoff_cost:.6f}")
    print(f"Original space ({args.dim}D): final mean squared cost = {final_cost:.6f}")
    print("Costs are independently evaluated in float64; the two spaces have different objectives.")
    print("Warm start transfers the permutation; the fine solve starts a fresh random stream.")


if __name__ == "__main__":
    main()
