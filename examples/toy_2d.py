"""Plot a 2D assignment before and after SWAP, plus its cost history."""

import argparse
from pathlib import Path

import numpy as np

from swapot import solve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/toy_2d.png"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    try:
        import matplotlib
        if not args.show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
    except ImportError as exc:
        raise SystemExit('Install plotting support: pip install -e ".[plot]"') from exc

    rng = np.random.default_rng(200)
    x = rng.normal(size=(80, 2)) * [0.7, 0.45]
    y = (x @ np.array([[1.2, 0.3], [0.3, 0.8]]) + [1.4, 0.7])[rng.permutation(len(x))]
    initial_sigma = rng.permutation(len(x))
    result = solve(x, y, max_iterations=15, initial_sigma=initial_sigma, random_state=200)

    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
        for ax, sigma, title in zip(axes[:2], (initial_sigma, result.sigma), ("Initial assignment", "After SWAP")):
            ax.add_collection(LineCollection(np.stack((x, y[sigma]), axis=1), colors="#94a3b8", linewidths=0.65, alpha=0.5))
            ax.scatter(*x.T, s=18, color="#2563eb", label="Source X", zorder=3)
            ax.scatter(*y.T, s=18, color="#ea580c", label="Target Y", zorder=3)
            ax.set(title=title, xlabel="Coordinate 1", ylabel="Coordinate 2")
            ax.set_aspect("equal", adjustable="datalim")
            ax.legend(frameon=False, fontsize=9)
        axes[2].plot(np.arange(len(result.iteration_history)), np.array(result.iteration_history) / len(x), color="#2563eb", marker="o", markersize=3)
        axes[2].set(title="Assignment cost", xlabel="Iteration (20 directions)", ylabel="Mean squared cost")
        axes[2].grid(alpha=0.2)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=160)
        if args.show:
            plt.show()
        plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
