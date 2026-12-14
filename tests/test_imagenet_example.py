import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np


spec = importlib.util.spec_from_file_location("imagenet_example", Path(__file__).resolve().parents[1] / "examples/imagenet.py")
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


class ImageNetExampleTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.features = np.random.default_rng(4).normal(size=(32, 16)).astype(np.float32)
        self.path = self.root / "features.npy"
        np.save(self.path, self.features)

    def test_mmap_selection_is_disjoint_and_reproducible(self):
        first = example.load_embeddings(self.path, 8, 200)
        second = example.load_embeddings(self.path, 8, 200)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
        x, y, source, target = first
        self.assertEqual(np.unique(np.concatenate((source, target))).size, 16)
        np.testing.assert_array_equal(x, self.features[source])
        np.testing.assert_array_equal(y, self.features[target])

    def test_saved_split_uses_exact_prefix_and_rejects_overlap(self):
        split = self.root / "split.npz"
        np.savez(split, x_embedding_indices=np.arange(16), y_embedding_indices=np.arange(16, 32))
        x, y, _, _ = example.load_embeddings(self.path, 4, 200, split)
        np.testing.assert_array_equal(x, self.features[:4])
        np.testing.assert_array_equal(y, self.features[16:20])
        np.savez(split, x_embedding_indices=np.arange(16), y_embedding_indices=np.arange(16))
        with self.assertRaises(ValueError):
            example.load_embeddings(self.path, 4, 200, split)

    def test_cpu_feature_path_saves_a_usable_assignment(self):
        output = self.root / "assignment.npz"
        with contextlib.redirect_stdout(io.StringIO()):
            example.main(["--embeddings", str(self.path), "--n", "8", "--iterations", "2",
                          "--device", "cpu", "--output", str(output)])
        with np.load(output, allow_pickle=False) as saved:
            np.testing.assert_array_equal(np.sort(saved["sigma"]), np.arange(8))
            source = self.features[saved["source_rows"]].astype(np.float64)
            target = self.features[saved["target_rows"][saved["sigma"]]].astype(np.float64)
            self.assertAlmostEqual(float(saved["evaluated_cost"]), np.sum((source - target) ** 2))
            self.assertEqual(int(saved["iterations"]), 2)
            self.assertNotIn("source_paths", saved.files)
            self.assertNotIn("target_paths", saved.files)
            for n in (8, 4):
                with self.subTest(n=n):
                    x, y, source_rows, target_rows = example.load_embeddings(self.path, n, 999, output)
                    np.testing.assert_array_equal(source_rows, saved["source_rows"][:n])
                    np.testing.assert_array_equal(target_rows, saved["target_rows"][:n])
                    np.testing.assert_array_equal(x, self.features[source_rows])
                    np.testing.assert_array_equal(y, self.features[target_rows])

    def test_result_split_requires_embedding_rows(self):
        split = self.root / "result.npz"
        for keys, input_kind in (
            (("source_rows", "target_rows"), None),
            (("source_rows", "target_rows"), "unknown"),
            (("source_rows", "target_rows"), "imagefolder"),
            (("x_embedding_indices", "y_embedding_indices"), "imagefolder"),
        ):
            with self.subTest(keys=keys, input_kind=input_kind):
                fields = {keys[0]: np.arange(8), keys[1]: np.arange(8, 16)}
                if input_kind is not None:
                    fields["input_kind"] = input_kind
                np.savez(split, **fields)
                with self.assertRaises(ValueError):
                    example.load_embeddings(self.path, 4, 200, split)

    def test_image_output_paths_identify_the_matched_rows(self):
        output = self.root / "images_assignment.npz"
        source_rows = np.array([18, 3, 27, 5])
        target_rows = np.array([9, 30, 12, 1])
        source_paths = np.array([f"source_class/image_{row}.JPEG" for row in source_rows])
        target_paths = np.array([f"target_class/image_{row}.JPEG" for row in target_rows])
        extracted = (self.features[source_rows], self.features[target_rows],
                     source_rows, target_rows, source_paths, target_paths)
        with mock.patch.object(example, "extract_images", return_value=extracted), \
                contextlib.redirect_stdout(io.StringIO()):
            example.main(["--images", str(self.root / "images"), "--weights", str(self.root / "weights.pth"),
                          "--n", "4", "--iterations", "1", "--device", "cpu", "--output", str(output)])
        with np.load(output, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["source_rows"], source_rows)
            np.testing.assert_array_equal(saved["target_rows"], target_rows)
            np.testing.assert_array_equal(saved["source_paths"], source_paths)
            np.testing.assert_array_equal(saved["target_paths"], target_paths)
            self.assertEqual(saved["source_paths"].dtype.kind, "U")
            self.assertEqual(saved["target_paths"].dtype.kind, "U")
            self.assertEqual(str(saved["input_kind"]), "imagefolder")
            np.testing.assert_array_equal(np.sort(saved["sigma"]), np.arange(4))
            features_by_path = {
                path: self.features[row].astype(np.float64)
                for path, row in zip(np.concatenate((source_paths, target_paths)),
                                     np.concatenate((source_rows, target_rows)))
            }
            matched_paths = zip(saved["source_paths"], saved["target_paths"][saved["sigma"]])
            cost = sum(float(np.sum((features_by_path[source] - features_by_path[target]) ** 2))
                       for source, target in matched_paths)
            self.assertAlmostEqual(float(saved["evaluated_cost"]), cost)

    def test_bad_data_and_missing_weights_fail_without_downloads(self):
        np.save(self.path, np.zeros((5, 16), dtype=np.float32))
        with self.assertRaises(ValueError):
            example.load_embeddings(self.path, 4, 200)
        with self.assertRaises(ValueError):
            example.extract_images(self.root, self.root / "missing.pth", 4, 200, 4, "cuda")


if __name__ == "__main__":
    unittest.main()
