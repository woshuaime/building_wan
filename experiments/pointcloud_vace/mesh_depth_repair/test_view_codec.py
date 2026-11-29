"""View identity, closed orbit, matched noise and 5-slot memory contracts."""
import unittest
from unittest.mock import patch
import torch

from experiments.pointcloud_vace.mesh_depth_repair import view_codec as c


class TinyVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.model = torch.nn.Module()
        self.model.clear_cache = lambda: None
        self.calls = []

    def single_encode(self,x,device):
        self.calls.append(x.shape[2])
        return x[:,0:1,:,:, :].mean((-1,-2), keepdim=True).expand(1,16,1,2,2).clone()

    def single_decode(self,z,device):
        return z[:,:1,:,:1,:1].expand(1,3,1,16,16).clone()


class ViewCodecTests(unittest.TestCase):
    def setUp(self):
        p = patch.multiple(c,HEIGHT=16,WIDTH=16)
        p.start()
        self.addCleanup(p.stop)

    def test_each_view_isolated_and_closure_retained(self):
        vae = TinyVAE()
        clip = (torch.arange(c.VIEWS) % 16)[:,None,None,None].expand(17,16,16,3).float() / 16
        z = c.encode_views(vae,clip)
        self.assertEqual(vae.calls,[1]*16)
        torch.testing.assert_close(c.decode_views(vae,z),clip)
        arcs = [c.arc_latent(z,i) for i in range(c.ARC_COUNT)]
        for i,a in enumerate(arcs):
            torch.testing.assert_close(a[:,:,0],z[:,:,i*4])
            torch.testing.assert_close(a[:,:,-1],z[:,:,(i*4+4)%16])
        arcs[-1][:,:,-1] = .25
        decoded = c.decode_views(vae,c.join_arcs(arcs))
        torch.testing.assert_close(decoded[:16],clip[:16])
        self.assertFalse(torch.equal(decoded[0],decoded[-1]))

    def test_group_gradients_and_paired_noise(self):
        weight = torch.nn.Parameter(torch.tensor(1.))
        views = torch.zeros((1,16,16,2,2))
        seen = []
        def loss(net,gt,obs,*,seed):
            self.assertEqual(gt.shape[2],5)
            seen.append(seed)
            return weight.square()
        with patch.object(c.network,"flow_loss",loss):
            self.assertEqual(c.backward_building(None,views,views,seed=7,accumulating_buildings=4),1)
        self.assertEqual(seen,[28,29,30,31])
        self.assertEqual(weight.grad.item(),.5)
        def sample(net,obs,*,seed):
            return obs + seed
        with patch.object(c.network,"sample",sample):
            a = c.sample_views(None,views,seed=7)
            b = c.sample_views(None,views+1,seed=7)
        torch.testing.assert_close(b - a,torch.ones_like(a))
        self.assertEqual(tuple(a.shape),(1,16,17,2,2))
        self.assertEqual(c.inactive_arc(TinyVAE()).shape,(1,16,5,2,2))


if __name__ == "__main__":
    unittest.main()
