"""Match a small ImageNet feature subset using the packaged SWAP solver.

Accepts local .npy embeddings, or ImageFolder images and local ResNet-50
weights. No dataset or model weights are downloaded.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from swapot import solve


def load_embeddings(path: Path, n: int, seed: int, split: Path | None = None):
    """Read only the requested feature rows; optionally keep a saved X/Y split."""
    embeddings = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(embeddings, np.ndarray) or embeddings.ndim != 2 or embeddings.shape[1] < 1:
        raise ValueError("--embeddings must be a two-dimensional .npy array.")
    if not np.issubdtype(embeddings.dtype, np.floating):
        raise ValueError("Embeddings must have a real floating dtype.")
    if n < 2 or 2 * n > len(embeddings):
        raise ValueError("Need n >= 2 and at least 2*n embedding rows.")
    if split is None:
        rows = np.random.default_rng(seed).choice(len(embeddings), size=2 * n, replace=False)
        source_rows, target_rows = rows[:n], rows[n:]
    else:
        with np.load(split, allow_pickle=False) as saved:
            if "input_kind" in saved and saved["input_kind"].item() != "embeddings":
                raise ValueError("--split must refer to embedding rows, not image-directory rows.")
            if "x_embedding_indices" in saved and "y_embedding_indices" in saved:
                row_keys = ("x_embedding_indices", "y_embedding_indices")
            elif "input_kind" in saved and "source_rows" in saved and "target_rows" in saved:
                row_keys = ("source_rows", "target_rows")
            else:
                raise ValueError("--split requires an embedding result or x_embedding_indices/y_embedding_indices.")
            source_rows, target_rows = (np.asarray(saved[key]) for key in row_keys)
        for rows in (source_rows, target_rows):
            if rows.ndim != 1 or len(rows) < n or not np.issubdtype(rows.dtype, np.integer):
                raise ValueError("Saved split must contain integer vectors with at least n rows each.")
        source_rows, target_rows = source_rows[:n], target_rows[:n]
        selected = np.concatenate((source_rows, target_rows))
        if np.any(selected < 0) or np.any(selected >= len(embeddings)) or np.unique(selected).size != 2 * n:
            raise ValueError("Selected split rows must be distinct, disjoint, and in range.")
    x = np.array(embeddings[source_rows], dtype=np.float32, order="C")
    y = np.array(embeddings[target_rows], dtype=np.float32, order="C")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Selected embeddings must remain finite in float32.")
    return x, y, source_rows, target_rows


def extract_images(root: Path, weights: Path, n: int, seed: int, batch_size: int, device: str):
    """Extract raw ResNet-50 features with Resize + ToTensor preprocessing."""
    if not root.is_dir():
        raise ValueError("--images must point to an ImageFolder directory with class subdirectories.")
    if not weights.is_file():
        raise ValueError("--weights must point to a local ResNet-50 state dictionary; nothing is downloaded.")
    try:
        import torch
        from torch.utils.data import DataLoader, Subset
        from torchvision import datasets, models, transforms
    except ImportError as exc:
        raise RuntimeError('Install image support with pip install -e ".[imagenet]"') from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; install CUDA-enabled PyTorch for GPU execution.")
    if n < 2 or batch_size < 1:
        raise ValueError("n must be >= 2 and batch_size must be positive.")
    dataset = datasets.ImageFolder(root, transform=transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
    ]))
    if 2 * n > len(dataset):
        raise ValueError(f"Need at least {2 * n} images, found {len(dataset)}.")
    rows = np.random.default_rng(seed).choice(len(dataset), size=2 * n, replace=False)
    paths = np.asarray([
        Path(dataset.samples[int(row)][0]).relative_to(root).as_posix() for row in rows
    ])
    loader = DataLoader(Subset(dataset, rows.tolist()), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    model = models.resnet50(weights=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    # Raw average-pool features: no Normalize, CenterCrop, PCA, or L2 normalization.
    features = []
    # Use float32 cuDNN inference, restoring the caller's settings afterwards.
    with (
        torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=False),
        torch.inference_mode(),
    ):
        for images, _labels in loader:
            features.append(model(images.to(device)).cpu().numpy())
    embeddings = np.concatenate(features).astype(np.float32, copy=False)
    if embeddings.shape != (2 * n, 2048) or not np.isfinite(embeddings).all():
        raise ValueError("Expected finite 2048-dimensional ResNet-50 features.")
    return embeddings[:n], embeddings[n:], rows[:n], rows[n:], paths[:n], paths[n:]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--embeddings", type=Path, help="Local floating .npy matrix, shape (m, d), m >= 2*n")
    source.add_argument("--images", type=Path, help="Local ImageFolder root: class_name/image.JPEG")
    parser.add_argument("--split", type=Path, help="Saved embedding result or .npz with x_embedding_indices and y_embedding_indices")
    parser.add_argument("--weights", type=Path, help="Local torchvision ResNet-50 state dictionary")
    parser.add_argument("--n", type=int, default=256, help="Points per cloud (default: 256)")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, default=Path("outputs/imagenet_assignment.npz"))
    args = parser.parse_args(argv)
    if args.n < 2 or args.iterations < 1 or args.batch_size < 1:
        parser.error("--n must be >= 2; --iterations and --batch-size must be positive")
    if args.images is not None and (args.weights is None or args.split is not None):
        parser.error("--images requires --weights; --split is only for --embeddings")
    if args.embeddings is not None and args.weights is not None:
        parser.error("--weights is only for --images")
    if args.output.suffix != ".npz":
        parser.error("--output must have an .npz suffix")
    image_paths = {}
    try:
        if args.embeddings is not None:
            x, y, source_rows, target_rows = load_embeddings(args.embeddings, args.n, args.seed, args.split)
        else:
            x, y, source_rows, target_rows, source_paths, target_paths = extract_images(
                args.images, args.weights, args.n, args.seed, args.batch_size, args.device,
            )
            image_paths = {"source_paths": source_paths, "target_paths": target_paths}
        result = solve(x, y, max_iterations=args.iterations, random_state=args.seed,
                       device=args.device, compute_dtype="float32")
    except (ValueError, OSError, ImportError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"ImageNet example: {exc}\n")
    np.testing.assert_array_equal(np.sort(result.sigma), np.arange(args.n))
    if result.direction_steps_completed != 20 * args.iterations:
        raise AssertionError("Expected complete iterations of 20 directions.")
    # Evaluate the actual float32 features independently in float64.
    cost = 0.0
    for start in range(0, len(x), 1024):
        stop = min(start + 1024, len(x))
        diff = x[start:stop].astype(np.float64) - y[result.sigma[start:stop]].astype(np.float64)
        cost += float(np.sum(diff * diff))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, sigma=result.sigma, source_rows=source_rows, target_rows=target_rows,
             initial_cost=result.initial_cost, final_cost=result.final_cost,
             evaluated_cost=cost, iteration_history=result.iteration_history,
             iterations=result.iterations_completed, seed=args.seed,
             input_kind="embeddings" if args.embeddings is not None else "imagefolder", **image_paths)
    print(json.dumps({"n": len(x), "d": x.shape[1], "device": result.device,
                      "iterations": result.iterations_completed,
                      "directions": result.direction_steps_completed,
                      "initial_cost_sum": result.initial_cost,
                      "running_cost_sum": result.final_cost,
                      "evaluated_cost_sum": cost, "mean_squared_cost": cost / len(x),
                      "assignment": str(args.output)}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
