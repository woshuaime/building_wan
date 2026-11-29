"""CPU checks for continuous geometry, VACE conditioning, sampling and restart state."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
try:
    from . import network
except ImportError:
    import network

from diffsynth.diffusion import FlowMatchScheduler
from diffsynth.diffusion.base_pipeline import BasePipeline
from safetensors.torch import load_file


class SmallVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(0, dtype=torch.bfloat16), requires_grad=False)
        self.model = torch.nn.Module()
        self.model.clear_cache = lambda: None

    def single_encode(self, video, device):
        self.encoded_video = video.clone()
        return torch.zeros(network.LATENT_SHAPE, dtype=video.dtype)

    def single_decode(self, latent, device):
        return self.encoded_video


class SmallPipeline:
    device = "cpu"
    torch_dtype = torch.bfloat16
    generate_noise = BasePipeline.generate_noise
    cfg_guided_model_fn = BasePipeline.cfg_guided_model_fn

    def __init__(self):
        self.dit = None
        self.vace = torch.nn.Linear(1, 1, bias=False)
        self.scheduler = FlowMatchScheduler("Wan")
        self.scheduler.set_timesteps(1000, training=True)
        self.first_inputs = []

    def model_fn(self, *, timestep, latents, context, vace_context, **kwargs):
        if int(timestep) == 1000:
            self.first_inputs.append(latents.detach().clone())
        velocity = vace_context[:, 16:32] + context + self.vace.weight.sum()
        return velocity.to(dtype=latents.dtype)


class NetworkTest(unittest.TestCase):
    def setUp(self):
        context = patch.multiple(network, CLIP_SHAPE=(17, 16, 16, 3), LATENT_SHAPE=(1, 16, 5, 2, 2))
        context.start()
        self.addCleanup(context.stop)

    def make_training(self):
        pipe = SmallPipeline()
        parameter = pipe.vace.weight
        return network.TrainingNetwork(pipe, None, torch.optim.AdamW([parameter]), {"layer.lora_B.default.weight": parameter},
                                       torch.tensor(0.75), torch.tensor(-0.5),
                                       torch.full(network.LATENT_SHAPE, -1.0, dtype=torch.bfloat16))

    def test_vae_passes_continuous_depth_and_decodes_channel_order(self):
        vae = SmallVAE()
        clip = torch.empty(network.CLIP_SHAPE)
        clip[..., :2] = 0.5004   # would collapse to 127/255 or 128/255 in an image conversion
        clip[..., 2] = 1.0
        z = network.encode_clip(vae, clip)
        y = network.decode_clip(vae, z)
        self.assertEqual(z.dtype, torch.bfloat16)
        self.assertEqual(y.dtype, torch.float32)
        self.assertTrue(torch.allclose(y, clip, atol=0.00001, rtol=0))
        self.assertEqual(vae.encoded_video[0, 0, 0, 0, 0], (clip[0, 0, 0, 0] * 2 - 1).bfloat16())
        with self.assertRaises(ValueError):
            network.encode_clip(vae, torch.zeros(network.CLIP_SHAPE, dtype=torch.uint8))
        clip[0, 0, 0, 2] = float("nan")
        with self.assertRaises(ValueError):
            network.encode_clip(vae, clip)

    def test_mismatched_condition_uses_identical_noise_and_preserves_training_scheduler(self):
        net = self.make_training()
        first = torch.zeros_like(net.inactive)
        second = torch.ones_like(first)
        condition = network.vace_condition(net.inactive, first)
        torch.testing.assert_close(condition[:, :16], net.inactive)
        torch.testing.assert_close(condition[:, 16:32], first)
        self.assertTrue((condition[:, 32:] == 1).all())
        self.assertEqual(condition.shape[1], 96)
        training_grid = net.pipe.scheduler.timesteps.clone()
        a = network.sample(net, first, seed=728)
        b = network.sample(net, second, seed=728)
        self.assertFalse(torch.equal(a, b))
        torch.testing.assert_close(a, network.sample(net, first, seed=728))
        self.assertTrue(all(torch.equal(noisy, net.pipe.first_inputs[0]) for noisy in net.pipe.first_inputs))
        torch.testing.assert_close(net.pipe.scheduler.timesteps, training_grid)
        self.assertTrue(net.pipe.scheduler.training and net.pipe.vace.training)

    def test_flow_and_exact_lora_restart(self):
        net = self.make_training()
        active = torch.zeros_like(net.inactive)
        target = torch.ones_like(active)
        before = network.lora_state(net)
        loss = network.flow_loss(net, target, active, seed=4, timestep_index=500)
        self.assertTrue(torch.isfinite(loss) and loss.requires_grad)
        torch.testing.assert_close(loss, network.flow_loss(net, target, active, seed=4, timestep_index=500))
        loss.backward()
        self.assertGreater(net.parameters[0].grad.abs().max().item(), 0)
        net.optimizer.step()
        after = network.lora_state(net)
        self.assertFalse(torch.equal(next(iter(before.values())), next(iter(after.values()))))
        network.restore_lora(net, before)
        with self.assertRaises(ValueError):
            network.restore_lora(net, {"missing": torch.ones(1)})
        with self.assertRaises(ValueError):
            network.restore_lora(net, {k: v.to(torch.bfloat16) for k, v in before.items()})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.safetensors"
            network.save_lora(net, path, 1)
            state_from_disk = load_file(str(path))
            for k in before:
                torch.testing.assert_close(state_from_disk[k], before[k])
        restarted = self.make_training()
        network.restore_lora(restarted, after)
        restarted.optimizer.load_state_dict(net.optimizer.state_dict())
        torch.testing.assert_close(restarted.parameters[0].detach(), next(iter(after.values())))
        self.assertEqual(int(restarted.optimizer.state[restarted.parameters[0]]["step"]), 1)


if __name__ == "__main__":
    unittest.main()
