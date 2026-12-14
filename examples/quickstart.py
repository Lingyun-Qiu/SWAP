"""Minimal CPU example: python examples/quickstart.py."""

import numpy as np

from swapot import solve


def main() -> None:
    rng = np.random.default_rng(200)
    x = rng.normal(size=(128, 3))
    y = rng.normal(size=(128, 3)) + [0.2, -0.1, 0.3]
    result = solve(x, y, max_iterations=5, random_state=200)
    np.testing.assert_array_equal(np.sort(result.sigma), np.arange(len(x)))
    cost = np.sum((x - y[result.sigma]) ** 2)
    np.testing.assert_allclose(result.final_cost, cost, rtol=1e-10)
    print(f"Squared cost sum: {result.initial_cost:.6f} -> {result.final_cost:.6f}")
    print(f"Mean squared cost: {cost / len(x):.6f}")
    print(f"Iterations: {result.iterations_completed}; directions: {result.direction_steps_completed}")
    print(f"First five target indices: {result.sigma[:5]}")


if __name__ == "__main__":
    main()
