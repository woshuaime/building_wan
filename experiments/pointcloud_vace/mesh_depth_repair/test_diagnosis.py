"""CPU unit tests for geometry-channel interventions and independent error bins."""
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.pointcloud_vace.mesh_depth_repair import diagnosis as diag


class DiagnosisTests(unittest.TestCase):
    def test_false_positive_depth_undefined_and_sensitivity_bounded(self):
        rig = SimpleNamespace(near=1., far=9.)
        gt = np.zeros((1, 20, 20), np.float32)
        gt[0, 8:11, 8:11] = 5.
        output = np.zeros((*gt.shape, 3), dtype=np.float32)
        output[..., :2] = .25
        output[0, 8, 7, 2] = 1   # false positive, one pixel from the measured boundary
        output[0, 0, 0, 2] = 1   # false positive too far to extrapolate
        output[0, 9, 9, 2] = 1
        arms = dict(diag.interventions(gt, output, rig))
        self.assertEqual(arms["gt_d_vae_a_intersection"][0, 8, 7], 0)
        self.assertEqual(arms["gt_d_vae_a_nearest_5px"][0, 8, 7], 5)
        self.assertEqual(arms["gt_d_vae_a_nearest_5px"][0, 0, 0], 0)
        self.assertEqual(arms["vae_d_gt_a"][0, 10, 10], 3)
        self.assertEqual(arms["vae_d_vae_a"][0, 8, 7], 3)

    def test_same_class_partitions_disjoint_and_sum_to_one(self):
        distance = np.array([.25,.20,.5,1.])
        normal_ok = np.array([True,False,True,False])
        bins=diag.classification(distance,normal_ok,distance/4,~normal_ok)
        keys=("near_and_aligned","near_wrong_normal","far_aligned","far_wrong_normal")
        self.assertEqual(tuple(bins[k] for k in keys),(.25,)*4)
        self.assertEqual(bins["near_any_surface"],1.)

    def test_exact_reproduction_loop_and_bands(self):
        rig=SimpleNamespace(near=2.,far=10.)
        gt=np.zeros((17,32,32),np.float32)
        gt[:,4:28,4:28]=4
        gt[:,16:28,4:28]=6
        mask=gt>0
        raw=np.stack((np.where(mask,(gt-2)/8,0),np.where(mask,(gt-2)/8,0),mask),axis=-1).astype(np.float32)
        raw[-1,10,10,:2]+=.25
        x=diag.image_metrics(gt,raw,rig)
        self.assertEqual(x["unique16"]["iou"],1.)
        self.assertEqual(x["unique16"]["intersection"]["mae_m"],0.)
        self.assertGreater(x["loop"]["VAE_last_minus_first_depth_m"]["mae_m"],0)
        self.assertTrue(x["loop"]["identical_GT"])
        self.assertEqual(sum(r["views"] for r in x["causal_position_unique_views"].values()),16)
        self.assertEqual(x["unique16"]["edge_union"]["n"]+x["unique16"]["interior"]["n"],
                         x["unique16"]["intersection"]["n"])

    def test_protocol_rejects_another_building(self):
        with self.assertRaises(ValueError):
            diag.scene(64)


if __name__ == "__main__":
    unittest.main()
