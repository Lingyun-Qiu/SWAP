"""Three small point-cloud examples; no data downloads."""

import argparse

import numpy as np

from swapot import solve


def make_clouds(family: str, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if family == "gaussian":
        return rng.normal(size=(n, 3)), rng.normal(size=(n, 3)) + [0.6, -0.2, 0.3]
    if family == "mixture":
        centers = np.array([[-1.0, 0.0], [1.0, 0.6], [0.0, 1.8]])
        x = centers[rng.integers(3, size=n)] + 0.2 * rng.normal(size=(n, 2))
        y = centers[rng.integers(3, size=n)] + 0.3 * rng.normal(size=(n, 2)) + [0.5, 0.2]
        return x, y
    if family == "low_rank":
        basis, _ = np.linalg.qr(rng.normal(size=(16, 3)))
        x = rng.normal(size=(n, 3)) @ basis.T
        y = (rng.normal(size=(n, 3)) * [1.5, 0.7, 1.0] + [0.2, 0.0, 0.5]) @ basis.T
        return x, y
    raise ValueError(f"Unknown family: {family}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("all", "gaussian", "mixture", "low_rank"), default="all")
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.n < 2 or args.iterations < 1:
        parser.error("--n must be >= 2 and --iterations must be positive")
    families = ("gaussian", "mixture", "low_rank") if args.family == "all" else (args.family,)
    for family in families:
        x, y = make_clouds(family, args.n, args.seed)
        result = solve(x, y, max_iterations=args.iterations, random_state=args.seed, device=args.device)
        np.testing.assert_array_equal(np.sort(result.sigma), np.arange(args.n))
        np.testing.assert_allclose(result.final_cost, np.sum((x - y[result.sigma]) ** 2), rtol=1e-9)
        print(f"{family:9s} n={len(x)} d={x.shape[1]:2d}  mean squared cost "
              f"{result.initial_cost / len(x):.6f} -> {result.final_cost / len(x):.6f}")


if __name__ == "__main__":
    main()
