"""Full-resolution independent Wan I-frames for a closed, calibrated 16-view orbit.

Each native denoiser call keeps the 5-time-slot contract by using a four-view
arc and its following anchor. Four arcs cover the whole building. Only the VAE
has independent single-view processing: VACE still attends to all five views.
"""
from collections.abc import Sequence

import torch

from experiments.pointcloud_vace.mesh_depth_full import network

UNIQUE = 16
VIEWS = UNIQUE + 1
ARC_COUNT = 4
ARC_SIZE = 5
HEIGHT = WIDTH = 512
CODEC_ID = "wan-bf16-512-iframes-16-closed-four-overlapping-arcs-v1"


def _check_views(latent, count):
    expected = (1, 16, count, HEIGHT // 8, WIDTH // 8)
    if not isinstance(latent, torch.Tensor) or tuple(latent.shape) != expected or not latent.is_floating_point():
        raise ValueError(f"Expected a floating point Wan view latent with shape {expected}")


def _encode_image(vae, normalized):
    parameter = next(vae.parameters())
    try:
        z = vae.single_encode(normalized.to(device=parameter.device, dtype=parameter.dtype), parameter.device)
    finally:
        vae.model.clear_cache()
    _check_views(z, 1)
    return z.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()


@torch.no_grad()
def encode_views(vae, clip):
    """Encode each distinct [0,1] view at 512² as its own causal first frame."""
    clip = torch.as_tensor(clip)
    if tuple(clip.shape) != (VIEWS, HEIGHT, WIDTH, 3) or not clip.is_floating_point():
        raise ValueError("Expected 16 full-resolution float views and one repeated closing view")
    lo, hi = torch.aminmax(clip)
    if not (lo.item() >= 0 and hi.item() <= 1) or not torch.equal(clip[0], clip[-1]):
        raise ValueError("Input views must be finite, in [0,1], and the input camera loop must close")
    views = []
    for image in clip[:UNIQUE]:
        normalized = image.float().mul(2).sub_(1).permute(2,0,1)[None, :, None].contiguous()
        views.append(_encode_image(vae, normalized))
    return torch.cat(views, dim=2)


def arc_latent(views, arc):
    """Inject a calibrated five-view arc into the original 1×16×5×64×64 interface."""
    _check_views(views, UNIQUE)
    if arc not in range(ARC_COUNT):
        raise ValueError("Expected arc in [0,3]")
    indices = [(4*arc + i) % UNIQUE for i in range(ARC_SIZE)]
    return views[:, :, indices].contiguous()


def join_arcs(arcs: Sequence):
    """Preserve predicted closure from the final arc, even when it disagrees with view 0."""
    if len(arcs) != ARC_COUNT:
        raise ValueError("All four predicted arcs are required")
    for arc in arcs:
        _check_views(arc, ARC_SIZE)
    return torch.cat([arc[:, :, :4] for arc in arcs[:3]] + [arcs[-1]], dim=2)


@torch.no_grad()
def decode_views(vae, latent):
    """Decode 16 independent I-frame latents (GT) or 17 joined predictions to THWC."""
    count = latent.shape[2]
    if count not in (UNIQUE, VIEWS):
        raise ValueError("Expected 16 encoded or 17 generated view latents")
    _check_views(latent, count)
    parameter = next(vae.parameters())
    frames = []
    for index in range(count):
        z = latent[:, :, index:index+1].to(device=parameter.device, dtype=parameter.dtype).contiguous()
        try:
            output = vae.single_decode(z, parameter.device)
        finally:
            vae.model.clear_cache()
        if tuple(output.shape) != (1,3,1,HEIGHT,WIDTH):
            raise ValueError("Unexpected independent Wan VAE decoding shape")
        image = output[0, :, 0].permute(1,2,0).to(device="cpu", dtype=torch.float32).contiguous()
        frames.append(image.clamp_(-1,1).add_(1).mul_(.5))
    if count == UNIQUE:
        frames.append(frames[0])
    clip = torch.stack(frames)
    if not torch.isfinite(clip).all():
        raise ValueError("Invalid Wan VAE output")
    return clip


@torch.no_grad()
def inactive_arc(vae):
    """Official all-white inactive input is normalized zero for each independent image."""
    blank = torch.zeros((1,3,1,HEIGHT,WIDTH), dtype=torch.bfloat16)
    return _encode_image(vae, blank).expand(-1,-1,ARC_SIZE,-1,-1).contiguous()


def build_training(**kwargs):
    """A standard VACE model with the inactive channel encoded using the same I-frame mapping."""
    net = network.build_training(**kwargs)
    net.inactive = inactive_arc(net.vae).to(device=net.pipe.device, dtype=net.pipe.torch_dtype)
    return net


def arc_seed(building_seed, arc):
    if arc not in range(ARC_COUNT):
        raise ValueError("Expected arc in [0,3]")
    return int(building_seed)*ARC_COUNT + arc


def backward_building(net, target_views, active_views, *, seed, accumulating_buildings=1):
    """Visit every camera. Aggregate one building with at most one five-slot graph resident."""
    if accumulating_buildings < 1:
        raise ValueError("The count of contributing buildings must be positive")
    total = 0.
    for arc in range(ARC_COUNT):
        loss = network.flow_loss(net, arc_latent(target_views, arc), arc_latent(active_views, arc),
                                 seed=arc_seed(seed, arc))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite independent-view VACE objective")
        (loss / (ARC_COUNT * accumulating_buildings)).backward()
        total += float(loss.detach()) / ARC_COUNT
    return total


@torch.no_grad()
def sample_views(net, active_views, *, seed):
    """Return 17 independently decodable I-frame latents. Both crossed arms reuse the four seeds."""
    return join_arcs([network.sample(net, arc_latent(active_views, arc), seed=arc_seed(seed, arc))
                      for arc in range(ARC_COUNT)])
