"""Input-based encoding objectives run identically for targets and observations."""
import unittest
from unittest.mock import patch

import torch

from experiments.pointcloud_vace.mesh_depth_repair import latent_refine as refine


class LatentRefinementTests(unittest.TestCase):
    def test_objective_prefers_flat_visible_surface_and_stable_thin_edge(self):
        clip = torch.zeros(5,24,24,3)
        clip[:,4:20,4:20,:2] = .55
        clip[:,4:20,4:20,2] = 1
        loss = refine.GeometryObjective(clip)
        self.assertEqual(float(loss(clip)),0)
        damaged = clip.clone()
        damaged[:,8:14,8:14,:2] += .08
        damaged[:,4,4:20,2] = 0
        x = damaged.requires_grad_()
        loss(x).backward()
        self.assertGreater(float(x.grad.abs().sum()),0)
        empty = torch.zeros_like(clip)
        self.assertTrue(torch.isfinite(refine.GeometryObjective(empty)(empty)))

    def test_only_code_changes(self):
        class VAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.8),requires_grad=False)
                self.model = type("State",(),{"clear_cache":lambda self: None})()
            def single_decode(self,z,device):
                return self.weight*z
        vae = VAE()
        clip = torch.full((5,8,8,3),.75)
        clip[...,2] = 1
        initial = torch.zeros((1,3,5,8,8))
        losses = []
        with patch.object(refine.network,"encode_clip",return_value=initial):
            z = refine.encode_clip(vae,clip,steps=5,lr=.04,callback=lambda i,x,e: losses.append(e))
        self.assertEqual(float(vae.weight),float(torch.tensor(.8)))
        self.assertIsNone(vae.weight.grad)
        self.assertFalse(torch.equal(z.float(),initial))
        self.assertLess(losses[-1],losses[0])


if __name__ == "__main__":
    unittest.main()
