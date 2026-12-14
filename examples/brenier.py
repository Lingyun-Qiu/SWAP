"""Check SWAP against a known optimum using the 64D map from Section 5.2.

Run from the repository root with python examples/brenier.py.
The default problem is a small CPU example with a reduced direction budget.
"""

import argparse

import numpy as np

from swapot import solve


def brenier_map(x: np.ndarray) -> np.ndarray:
    """Apply the gradient of the strongly convex potential in Section 5.2."""
    # L = D.T @ D for the first-difference matrix D along the feature axis.
    diff = np.diff(x, axis=1)
    laplacian = np.zeros_like(x)
    laplacian[:, :-1] -= diff
    laplacian[:, 1:] += diff
    return 0.80 * x + 0.15 * laplacian + 0.35 * np.tanh(x)


def mean_cost(x: np.ndarray, paired_y: np.ndarray) -> float:
    return float(np.sum((x - paired_y) ** 2, dtype=np.float64) / len(x))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1024, help="Points per cloud")
    parser.add_argument("--iterations", type=int, default=50, help="20 directions each")
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.n < 2 or args.iterations < 1 or args.seed < 0:
        parser.error("Require n >= 2, iterations >= 1 and seed >= 0")

    rng = np.random.default_rng(args.seed)
    x = rng.normal(size=(args.n, 64))
    # A gradient of a convex function gives an optimal quadratic-cost pairing.
    y_star = brenier_map(x)
    optimal_cost = mean_cost(x, y_star)
    y = y_star[rng.permutation(args.n)]

    # Only the shuffled targets are supplied to the solver.
    result = solve(x, y, max_iterations=args.iterations, random_state=args.seed,
                   device=args.device, compute_dtype="float64")
    np.testing.assert_array_equal(np.sort(result.sigma), np.arange(args.n))
    final_cost = mean_cost(x, y[result.sigma])
    np.testing.assert_allclose(result.final_cost / args.n, final_cost, rtol=1e-9)

    print(f"N={args.n}  d=64  seed={args.seed}  device={args.device}")
    print(f"Known optimal mean squared cost = {optimal_cost:.6f}")
    print("Directions    Mean squared cost    Relative gap (%)")
    # Report prefixes of one run. The last row uses an independent evaluation.
    last = result.iterations_completed
    for k in sorted({0, 1, 5, 10, 20, last}):
        if k > last:
            continue
        cost = final_cost if k == last else result.iteration_history[k] / args.n
        gap = 100.0 * (cost - optimal_cost) / optimal_cost
        print(f"{20 * k:10d}    {cost:17.6f}    {gap:16.6f}")


if __name__ == "__main__":
    main()
