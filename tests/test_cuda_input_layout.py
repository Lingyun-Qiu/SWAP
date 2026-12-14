"""Host-side CUDA input preparation; these tests do not require a GPU."""

from __future__ import annotations

import unittest
import warnings

import numpy as np

from swapot import _core as swap_ot


def _layout_cases(dtype: str):
    ordinary = np.arange(24, dtype=dtype).reshape(6, 4).copy()
    yield "C", ordinary, ordinary

    fortran = np.asfortranarray(ordinary)
    yield "F", fortran, fortran

    yield "transpose", ordinary.T, ordinary

    column_storage = np.arange(48, dtype=dtype).reshape(6, 8)
    yield "strided columns", column_storage[:, ::2], column_storage

    row_storage = np.arange(48, dtype=dtype).reshape(12, 4)
    yield "strided rows", row_storage[::2], row_storage

    yield "reversed rows", ordinary[::-1], ordinary
    yield "reversed columns", ordinary[:, ::-1], ordinary

    singleton = np.arange(6, dtype=dtype).reshape(6, 1)
    yield "singleton reversed columns", singleton[:, ::-1], singleton

    broadcast_storage = np.arange(4, dtype=dtype)
    yield "broadcast rows", np.broadcast_to(broadcast_storage, (6, 4)), broadcast_storage


class CudaHostInputLayoutTests(unittest.TestCase):
    def test_warning_reports_only_clouds_that_need_layout_copies(self):
        cloud = np.arange(24, dtype=np.float32).reshape(6, 4)
        fortran = np.asfortranarray(cloud)
        singleton = np.arange(6, dtype=np.float64).reshape(6, 1)
        reversed_singleton = singleton[:, ::-1]
        for x, y, copies in (
            (cloud, cloud, None),
            (fortran, cloud, "x"),
            (cloud, fortran, "y"),
            (fortran, cloud[::-1], "x and y"),
            (singleton, reversed_singleton, "y"),
        ):
            with self.subTest(copies=copies, x_strides=x.strides, y_strides=y.strides):
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always")
                    swap_ot._warn_cuda_host_layout_copies(x, y)
                if copies is None:
                    self.assertEqual(captured, [])
                else:
                    self.assertEqual(len(captured), 1)
                    self.assertIs(captured[0].category, UserWarning)
                    self.assertIn(f"copy {copies} on the CPU", str(captured[0].message))

    def test_preparation_preserves_coordinates_and_satisfies_kernel_layout(self):
        for dtype in ("float32", "float64"):
            for name, cloud, _ in _layout_cases(dtype):
                with self.subTest(dtype=dtype, layout=name):
                    expected = cloud.copy(order="C")

                    prepared = swap_ot._prepare_cuda_host_point_cloud(cloud)

                    self.assertEqual(prepared.shape, cloud.shape)
                    self.assertEqual(prepared.dtype, cloud.dtype)
                    np.testing.assert_array_equal(prepared, expected)
                    self.assertTrue(prepared.flags.c_contiguous)
                    self.assertTrue(all(stride >= 0 for stride in prepared.strides))

    def test_preparation_does_not_modify_input_or_backing_storage(self):
        for dtype in ("float32", "float64"):
            for name, cloud, storage in _layout_cases(dtype):
                with self.subTest(dtype=dtype, layout=name):
                    expected_cloud = cloud.copy()
                    expected_storage = storage.copy()
                    original_strides = cloud.strides
                    original_writeable = cloud.flags.writeable

                    swap_ot._prepare_cuda_host_point_cloud(cloud)

                    np.testing.assert_array_equal(cloud, expected_cloud)
                    np.testing.assert_array_equal(storage, expected_storage)
                    self.assertEqual(cloud.strides, original_strides)
                    self.assertEqual(cloud.flags.writeable, original_writeable)

    def test_compatible_C_arrays_are_reused(self):
        for dtype in ("float32", "float64"):
            for shape in ((6, 4), (6, 1)):
                for writeable in (True, False):
                    with self.subTest(dtype=dtype, shape=shape, writeable=writeable):
                        cloud = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
                        cloud.setflags(write=writeable)

                        prepared = swap_ot._prepare_cuda_host_point_cloud(cloud)

                        self.assertIs(prepared, cloud)

    def test_C_flag_does_not_hide_singleton_negative_stride(self):
        for dtype in ("float32", "float64"):
            with self.subTest(dtype=dtype):
                storage = np.arange(6, dtype=dtype).reshape(6, 1)
                cloud = storage[:, ::-1]
                self.assertTrue(cloud.flags.c_contiguous)
                self.assertTrue(any(stride < 0 for stride in cloud.strides))

                prepared = swap_ot._prepare_cuda_host_point_cloud(cloud)

                self.assertTrue(prepared.flags.c_contiguous)
                self.assertTrue(all(stride >= 0 for stride in prepared.strides))
                self.assertFalse(np.shares_memory(prepared, storage))
                np.testing.assert_array_equal(prepared, cloud)


if __name__ == "__main__":
    unittest.main()
