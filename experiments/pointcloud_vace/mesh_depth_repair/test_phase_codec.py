import unittest
from unittest.mock import patch

import numpy as np

from experiments.pointcloud_vace.mesh_depth_full import geometry
from experiments.pointcloud_vace.mesh_depth_repair import codec, phase_codec


class PhaseTests(unittest.TestCase):
    def test_two_wraps_preserve_depth_and_background(self):
        depth = np.linspace(0, 1, 8193, dtype=np.float32)
        fg = np.ones_like(depth)
        fg[::13] = 0
        native = np.stack((depth, depth, fg), axis=-1)
        color = phase_codec.pack(native)
        result = phase_codec.unpack(color)
        np.testing.assert_allclose(result[fg > 0, 0], depth[fg > 0], atol=3e-7)
        np.testing.assert_array_equal(result[..., 2] >= .5, fg > 0)
        self.assertEqual(phase_codec.PERIODS, 2)
        self.assertEqual(codec.SUPPORTED, ("two-phase-planar-v1",))

    def test_blue_can_disambiguate_depths_with_same_phase(self):
        depth = np.array([.15, .65], dtype=np.float32)
        video = np.stack((depth, depth, np.ones_like(depth)), axis=-1)
        color = phase_codec.pack(video)
        np.testing.assert_allclose(color[0, :2], color[1, :2], atol=3e-7)
        color[:, :2] += .005
        np.testing.assert_allclose(phase_codec.unpack(color)[:, 0], depth, atol=.004)

    def test_no_surface_after_cleanup_counts_as_failed_reconstruction(self):
        dummy = (np.ones((3, 3)), np.array([[0, 1, 2]]))
        with patch.object(geometry, "fuse_tsdf", return_value=dummy), \
             patch.object(codec.postprocess, "regularize_mesh", return_value=(dummy[0][:0], dummy[1][:0])):
            with self.assertRaises(geometry.EmptyReconstruction):
                codec.reconstruct(codec.NAME, None, None)


if __name__ == "__main__":
    unittest.main()
