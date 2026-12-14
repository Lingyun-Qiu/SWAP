# SWAP

SWAP matches two equally sized, equally weighted point clouds using
projection-guided swaps that reduce the sum of squared Euclidean distances.
The output is a one-to-one assignment.

Paper: [SWAP: A Scalable, Warm-Startable, Anytime Permutation Solver for Optimal Transport](https://arxiv.org/abs/2609.28035).

[Quick start](#install-and-run) · [Paper experiments](#paper-experiments) · [GPU setup](#nvidia-gpu) · [API](#use-your-own-x-and-y)

![An 80-point assignment before and after SWAP, with mean squared cost over 15 iterations](examples/toy_2d.png)

*Random initialization and the refined matching. Recreate this figure with the [2D example](#cpu-examples).*

## Install and run

Python 3.10+ is required. The CPU solver needs only NumPy. The primary
platforms are macOS and Ubuntu; GPU execution requires Ubuntu/Linux with a
supported NVIDIA GPU. Windows CPU use is optional and has not been validated.
Replace `<repository-url>` with the clone URL of this repository:

```bash
git clone <repository-url> SWAP
cd SWAP
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/quickstart.py
```

On Windows, activate with `.venv\Scripts\activate` instead. Run the example
commands from the repository root; after installation, `import swapot` works
from any directory.

## Use your own X and Y

```python
import numpy as np
from swapot import solve

rng = np.random.default_rng(200)
X = rng.normal(size=(128, 3))
Y = rng.normal(size=(128, 3)) + [0.2, -0.1, 0.3]

result = solve(X, Y, max_iterations=5, random_state=200)
Y_matched = Y[result.sigma]  # X[i] is assigned to Y[result.sigma[i]]
print(result.initial_cost, result.final_cost)
print(result.iterations_completed, result.direction_steps_completed)

# Independently evaluate the assignment in float64.
cost = np.sum((X.astype(np.float64) - Y_matched.astype(np.float64)) ** 2)
print("Mean squared cost:", cost / len(X))
```

Supply finite real NumPy arrays of identical shape `(N, d)`, with `N >= 2` and
`d >= 1`. Every point has weight `1/N`. Inputs are not modified, centered, or
normalized; choose feature units and scaling before calling the solver. For
PyTorch tensors, explicitly use `tensor.detach().cpu().numpy()` first, including
on the CUDA path. The returned `sigma` is always a NumPy integer permutation.

The solver reports the squared cost sum `sum_i ||X[i] - Y[sigma[i]]||²`.
Divide by `N` for the mean squared transport cost of the returned assignment.

| `solve` option | Default | Meaning |
| --- | --- | --- |
| `max_iterations` | `50` | Positive upper limit on iterations |
| `random_state` | `None` | Integer seed for initialization and directions |
| `device` | `"cpu"` | NumPy CPU or `"cuda"` for PyTorch/Triton |
| `compute_dtype` | `"float64"` | Use `"float32"` explicitly for lower memory use |
| `init_policy` | `None` | One sorted random projection; `"random"` selects a random permutation |
| `initial_sigma` | `None` | Warm start with a permutation; omit `init_policy` |
| `initial_direction` | `None` | Optional nonzero direction for `"sliced_1d"` initialization |
| `target_cost` | `None` | Stop when the running cost sum is at or below this value |
| `recompute_final_cost` | `False` | Add a final same-dtype cost audit |
| `verbose` | `False` | Print progress |

With no initialization arguments, `solve` uses `"sliced_1d"` initialization.
Set `init_policy="random"` for a random permutation. An `initial_direction`
can be supplied with the default projection initialization or explicit
`init_policy="sliced_1d"`. To start from an existing assignment, provide
`initial_sigma` and omit `init_policy` and `initial_direction`.

**One iteration is exactly 20 random projection directions**, applied
sequentially. Each direction sees swaps accepted by earlier directions.
`solve` uses fixed stopping unless `target_cost` is supplied, which is checked
after complete iterations. The solver accepts only strictly negative exact
quadratic swap deltas.

Common result fields:

| Field | Meaning |
| --- | --- |
| `sigma` | Target index for each source row |
| `initial_cost`, `final_cost` | Initial and final running squared cost sums |
| `iteration_history` | Initial cost, then one running cost per completed iteration |
| `iterations_completed`, `direction_steps_completed` | Completed work |
| `accepted_swaps_total` | Total accepted swaps |
| `stopping_reason` | `"max_iterations"` or `"target_cost"` |

Other fields provide direction and backend diagnostics. With
`recompute_final_cost=True`, `recomputed_final_cost` evaluates `sigma` directly
in `compute_dtype`, and `accumulated_cost_error` is its absolute difference from
the running `final_cost`. With the audit off, these fields are `None` and `0.0`,
respectively. The example above shows an independent float64 evaluation.

Use `time.perf_counter()` around `solve` to measure wall-clock time for the
full call. `total_runtime` sums the solver's measured initialization and
descent times. On CUDA, initialization timing subtracts the time spent in the
explicit Triton warmup.

A seed controls initialization and random directions. CUDA floating-point
reductions can vary slightly between runs. Different dtypes, backends, or
library/hardware versions can produce different trajectories.

## Start from an existing assignment

Use `initial_sigma` to start from any feasible assignment, including one from
another method or a previous SWAP call. For the `X` and `Y` above:

```python
# Replace this identity assignment with your own source-to-target permutation.
sigma0 = np.arange(len(X), dtype=np.int64)
result = solve(X, Y, initial_sigma=sigma0, max_iterations=5, random_state=200)
print("Existing assignment:", result.initial_cost)
print("After SWAP:", result.final_cost)

# Give the returned assignment a further iteration budget.
continued = solve(X, Y, initial_sigma=result.sigma,
                  max_iterations=5, random_state=201)
print("After further SWAP:", continued.final_cost)
```

`initial_sigma` must be an integer array of shape `(N,)`, containing every
target index from `0` to `N-1` exactly once. Keep the same source and target row
ordering when reusing an assignment. Omit `init_policy` and `initial_direction`;
the supplied assignment replaces generated initialization. Inputs and the
supplied permutation are not modified. Each call starts its own random stream;
this workflow continues from an assignment without restoring an earlier run's
random state.

## PCA warm start for high-dimensional data

PCA can be combined with SWAP as an explicit preprocessing workflow. Fit one
shared mean and PCA basis to both point clouds, solve in the projected space,
then pass that permutation to SWAP on the original coordinates:

```python
coarse = solve(X_pca, Y_pca, max_iterations=5, random_state=200)
fine = solve(X, Y, initial_sigma=coarse.sigma,
             max_iterations=5, random_state=201)
```

Only the permutation transfers between stages. PCA-space cost and
original-space cost describe different objectives; report them separately.
Evaluate the low-dimensional assignment on the original `X` and `Y` at the
handoff, then compare it with the final original-space assignment.

Run the complete small example, which includes the shared PCA transform:

```bash
python examples/pca_warm_start.py
python examples/pca_warm_start.py --dim 128 --components 16 --compute-dtype float32
```

The example uses NumPy SVD on small synthetic data and evaluates costs in
float64. For larger workloads, use a shared PCA implementation suited to the
data size and the same permutation handoff.

## Cosine matching

Normalize each nonzero row of `X` and `Y` to unit length, then call `solve`.
For unit vectors, squared Euclidean cost is twice cosine cost (`1 - similarity`).
The mean cosine cost is therefore `result.final_cost / (2*N)`. A desired mean
cosine threshold `t` corresponds to `target_cost=2*N*t`.

The example checks for zero vectors, normalizes the inputs explicitly, and
independently evaluates the returned assignment in float64:

```bash
python examples/cosine.py
python examples/cosine.py --compute-dtype float32
```

## Paper experiments

The [Brenier-map example](examples/brenier.py) uses the 64-dimensional map
from Section 5.2 on a smaller problem. It reports the mean squared cost and
the relative gap to the known optimum as SWAP progresses.

```bash
python examples/brenier.py
```

With 1,024 points per cloud and seed 200, the reference CPU run reached
the optimal mean cost of 9.127072 after 1,000 directions.

## CPU examples

```bash
python examples/synthetic.py                       # Gaussian, mixture, low-rank
python examples/synthetic.py --family mixture --n 512 --iterations 20
python -m pip install -e ".[plot]"
python examples/toy_2d.py                         # writes outputs/toy_2d.png
python examples/toy_2d.py --show                   # also opens the plot
```

The toy plots the initial and final 2D assignment and the cost at each
iteration. All examples call the same installed package.

## NVIDIA GPU

The supported GPU path is CUDA/Triton on Linux. Install a CUDA-enabled PyTorch
build suitable for your GPU and driver using the
[official PyTorch installer](https://pytorch.org/get-started/locally/), then:

```bash
python -m pip install -e ".[cuda]"
python examples/gpu_smoke.py
python examples/synthetic.py --device cuda
```

Use `solve(X, Y, device="cuda", compute_dtype="float32", ...)` for your own
data. To select a GPU, set `CUDA_VISIBLE_DEVICES` before launching Python.
Kernel compilation can add to the first call's wall-clock time.

The CUDA tests used Ubuntu with an RTX 5090, PyTorch `2.10.0+cu128`, and
Triton `3.6.0`.

## Optional ImageNet example

Use local `.npy` embeddings or local images and ResNet-50 weights. See the
[ImageNet example instructions](examples/imagenet.md) for inputs, dependencies,
and saved assignment fields. No data or model weights are downloaded.

## Tests and layout

```bash
python -m unittest discover -s tests -v
```

Local CPU checks used Python `3.12.14` and NumPy `2.3.5`.

The suite checks fixed numerical reference cases, initialization, direction
sampling, strict swap acceptance, iteration/stopping boundaries, dtypes, API
parity, and the ImageNet file path. GPU tests skip without CUDA/Triton; run the
GPU smoke test as well on a supported machine.

Examples are included in the repository and source archive. The wheel installs
the `swapot` package.

`src/swapot/` is the only solver implementation. `examples/` contains runnable
clients; `tests/` contains small regressions. Generated plots and assignments
belong in the ignored `outputs/` directory.

## Citation

If you use SWAP in research, please cite the [paper](https://arxiv.org/abs/2609.28035).
BibTeX is provided in [CITATION.bib](CITATION.bib).
