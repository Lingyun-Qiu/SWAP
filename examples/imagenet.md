# ImageNet example

Run these commands from the repository or source-archive root.

Start with a small subset and use local images and weights or precomputed
embeddings. The example matches raw feature vectors with squared Euclidean cost.

**Existing embeddings:** provide a floating `.npy` matrix with at least `2*N`
rows. It is opened read-only with memory mapping; only the selected rows are
gathered. CPU execution (`--device cpu`) needs only NumPy. CUDA execution
needs the CUDA dependencies; precomputed embeddings do not require torchvision:

```bash
python examples/imagenet.py --embeddings /path/to/embeddings.npy --n 256 --iterations 10
```

Selection uses a seeded random disjoint subset. Add `--split /path/to/split.npz`
to reuse a selection from the same embedding matrix. This accepts a previous
embedding result or a split with integer `x_embedding_indices` and
`y_embedding_indices`; the first `N` entries of each are used for a new solve.
Add `--device cpu` for a small CPU check.

**Local images:** install the image dependencies and provide ImageNet images
arranged as `image_root/class_name/image.JPEG`, plus a local torchvision
ResNet-50 ImageNet-1K V1 state dictionary (`resnet50-0676ba61.pth`):

```bash
python -m pip install -e ".[cuda,imagenet]"
python examples/imagenet.py --images /path/to/image_root \
  --weights /path/to/resnet50-0676ba61.pth --n 256 --batch-size 32
```

Use a torchvision build matching your PyTorch installation. Image
preprocessing consists of resizing RGB images directly to `224×224` and
converting them to tensors. ResNet-50 runs in evaluation mode with the
classifier replaced by identity and returns 2048-dimensional average-pool
features. CUDA extraction uses deterministic cuDNN with TF32 disabled and
restores the previous settings before running SWAP.

The default output is `outputs/imagenet_assignment.npz`. It includes `sigma`,
`source_rows`, `target_rows`, cost history, and a separately evaluated float64
cost. Source row `source_rows[i]` maps to `target_rows[sigma[i]]`. Rows index
the supplied matrix, or torchvision ImageFolder's sorted sample order for
image input. Keep the same matrix or image directory to interpret the mapping.
Image input also saves `source_paths` and `target_paths` relative to the image
root: `source_paths[i]` maps to `target_paths[sigma[i]]`.
Use `--output` to save another assignment; the named output is overwritten.

