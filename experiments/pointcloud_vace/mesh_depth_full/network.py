"""Wan2.1-VACE-1.3B on continuous [depth, depth, silhouette] geometry clips."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/DiffSynth-Studio"))
sys.path.insert(0, str(ROOT / "scripts"))

from vace_p01 import MODEL_SOURCES, load_local_vace, verify_file_sha256
from vace_roof_training import configure_lora, make_optimizer

CLIP_SHAPE = (17, 512, 512, 3)
LATENT_SHAPE = (1, 16, 5, 64, 64)
DEFAULT_PROMPT = (
    "A calibrated camera orbit around one complete building. The first and second "
    "channels show the same normalized depth. The third channel shows the building "
    "silhouette. Flat wall and roof surfaces meet along straight building edges."
)
DEFAULT_NEGATIVE_PROMPT = "RGB textures, shadows, decorations, blurry edges, moving or distorted structures."
LORA_SETTINGS = {
    "lora_base_model": "vace", "lora_target_modules": ["q", "k", "v", "o", "ffn.0", "ffn.2"],
    "lora_rank": 16, "lora_alpha": 16, "lora_dropout": 0.0, "lora_bias": "none",
    "lora_use_rslora": False, "lora_use_dora": False, "lora_init_lora_weights": True,
    "lora_parameter_dtype": "float32", "backbone_dtype": "bfloat16", "scheduler_training_steps": 1000,
    "learning_rate": 5e-5, "weight_decay": 0.0, "adam_betas": (0.9, 0.999), "adam_eps": 1e-8,
}


def _model_paths(*, vae_only=False):
    sources = json.loads(MODEL_SOURCES.read_text())
    components = sources["reused_components"]
    paths = {}
    names = ("vae",) if vae_only else ("vae", "text_encoder", "tokenizer", "checkpoint")
    for name in names:
        if name == "checkpoint":
            item = sources["checkpoint"]
            path = ROOT / item["default_local_path"]
            verify_file_sha256(path, [entry["sha256"] for entry in item["accepted_files"]], name)
        else:
            item = components[name]
            path = ROOT / item["path"]
            if name == "tokenizer":
                for filename, checksum in item["files_sha256"].items():
                    verify_file_sha256(path / filename, [checksum], filename)
            else:
                verify_file_sha256(path, [item["sha256"]], name)
        paths[name] = str(path)
    return paths


def load_vae(device="cuda"):
    """Load only the frozen local Wan VAE, for the independent reconstruction gate."""
    from diffsynth.models.wan_video_vae import WanVideoVAE
    from diffsynth.utils.state_dict_converters.wan_video_vae import WanVideoVAEStateDictConverter
    from safetensors.torch import load_file

    path = _model_paths(vae_only=True)["vae"]
    vae = WanVideoVAE()
    vae.load_state_dict(WanVideoVAEStateDictConverter(load_file(path)), strict=True, assign=True)
    return vae.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)


def _check_latent(latent):
    if tuple(latent.shape) != LATENT_SHAPE or not latent.is_floating_point():
        raise ValueError(f"Expected one floating-point latent with shape {LATENT_SHAPE}, got {latent.shape}")


def _encode_normalized(vae, video):
    parameter = next(vae.parameters())
    # Official full-frame encode for batch size 1. Keep inputs continuous and let the
    # causal VAE handle frame 0 separately, followed by four groups of four frames.
    try:
        latent = vae.single_encode(video.to(device=parameter.device, dtype=parameter.dtype), parameter.device)
    finally:
        vae.model.clear_cache()
    _check_latent(latent)
    return latent.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()


@torch.no_grad()
def encode_clip(vae, geometry):
    """Continuous THWC [0,1] -> frozen CPU BF16 latent [1,16,5,64,64]."""
    clip = torch.as_tensor(geometry)
    if tuple(clip.shape) != CLIP_SHAPE or not clip.is_floating_point():
        raise ValueError(f"Expected a floating-point geometry clip with shape {CLIP_SHAPE}")
    low, high = torch.aminmax(clip)
    if not (low.item() >= 0 and high.item() <= 1):
        raise ValueError("Geometry clip contains nonfinite or out-of-range values")
    normalized = clip.float().mul(2).sub_(1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    return _encode_normalized(vae, normalized)


@torch.no_grad()
def decode_clip(vae, latent):
    """Decode a CPU/GPU latent to continuous CPU FP32 [17,512,512,3] in [0,1]."""
    _check_latent(latent)
    parameter = next(vae.parameters())
    try:
        decoded = vae.single_decode(latent.to(device=parameter.device, dtype=parameter.dtype), parameter.device)
    finally:
        vae.model.clear_cache()
    clip = decoded[0].permute(1, 2, 3, 0).to(device="cpu", dtype=torch.float32).contiguous()
    if tuple(clip.shape) != CLIP_SHAPE or not torch.isfinite(clip).all():
        raise ValueError("Invalid Wan VAE output")
    return clip.clamp_(-1, 1).add_(1).mul_(0.5)


@dataclass
class TrainingNetwork:
    pipe: object
    vae: torch.nn.Module
    optimizer: torch.optim.Optimizer
    named_lora: dict
    positive: torch.Tensor
    negative: torch.Tensor
    inactive: torch.Tensor

    @property
    def parameters(self):
        """Exactly the FP32 VACE LoRA parameters, in optimizer order."""
        return tuple(self.named_lora.values())


def build_training(*, seed=20261130, prompt=DEFAULT_PROMPT, negative_prompt=DEFAULT_NEGATIVE_PROMPT):
    """Fresh adapter and AdamW. The trainer owns accumulation, clipping and optimizer steps."""
    from diffsynth.pipelines.wan_video import WanVideoUnit_PromptEmbedder

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Wan VACE training requires a BF16-capable CUDA GPU")
    pipe = load_local_vace(_model_paths(), memory_mode="full")
    for name in ("dit", "vace", "vae", "text_encoder"):
        parameter = next(getattr(pipe, name).parameters())
        if parameter.device.type != "cuda" or parameter.dtype != torch.bfloat16:
            raise RuntimeError(f"The frozen {name} was not loaded onto CUDA in BF16")
    torch.manual_seed(seed)
    named = configure_lora(pipe, LORA_SETTINGS)
    named_lora = {name.removeprefix("vace."): p for name, p in named}
    # The pinned checkpoint has 15 VACE blocks × (8 attention + 2 FFN) matrices.
    if len(named_lora) != 300 or sum(p.numel() for p in named_lora.values()) != 10_936_320:
        raise RuntimeError("Injected LoRA does not cover the original VACE-1.3B target matrices")
    optimizer = make_optimizer(pipe, LORA_SETTINGS)
    with torch.no_grad():
        embedder = WanVideoUnit_PromptEmbedder()
        positive = embedder.process(pipe, prompt, positive=True)["context"].detach()
        negative = embedder.process(pipe, negative_prompt, positive=False)["context"].detach()
        # For the official all-white mask the inactive *pixels* are normalized
        # zero, including outside the silhouette. The encoded latent is nonzero.
        zeros = torch.zeros((1, 3, 17, 512, 512), dtype=pipe.torch_dtype)
        inactive = _encode_normalized(pipe.vae, zeros).to(pipe.device)
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    return TrainingNetwork(pipe, pipe.vae, optimizer, named_lora, positive, negative, inactive)


def vace_condition(inactive, active):
    """Use the same geometry condition on both branches of classifier-free guidance."""
    _check_latent(inactive)
    _check_latent(active)
    active = active.to(device=inactive.device, dtype=inactive.dtype)
    white = inactive.new_ones((1, 64, *inactive.shape[2:]))
    return torch.cat((inactive, active, white), dim=1)


def flow_loss(net, target, active, *, seed, timestep_index=None):
    """Official FlowMatch SFT with explicit reproducible noise, for one training window."""
    _check_latent(target)
    pipe = net.pipe
    scheduler = pipe.scheduler
    if not scheduler.training or len(scheduler.timesteps) != 1000:
        raise RuntimeError("The Wan training scheduler must retain its 1,000-step training grid")
    generator = torch.Generator(device=pipe.device).manual_seed(int(seed))
    if timestep_index is None:
        timestep_index = int(torch.randint(1000, (1,), generator=generator, device=pipe.device))
    if not 0 <= timestep_index < 1000:
        raise ValueError("Training timestep index is outside [0,1000)")
    timestep = scheduler.timesteps[[timestep_index]].to(device=pipe.device, dtype=pipe.torch_dtype)
    clean = target.to(device=pipe.device, dtype=pipe.torch_dtype)
    noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
    noisy = scheduler.add_noise(clean, noise, timestep)
    velocity = scheduler.training_target(clean, noise, timestep)
    with torch.autocast(device_type=torch.device(pipe.device).type, dtype=torch.bfloat16):
        predicted = pipe.model_fn(dit=pipe.dit, vace=pipe.vace, latents=noisy, timestep=timestep,
                                  context=net.positive, vace_context=vace_condition(net.inactive, active),
                                  vace_scale=1.0, use_gradient_checkpointing=True)
    return torch.nn.functional.mse_loss(predicted.float(), velocity.float()) * scheduler.training_weight(timestep)


@torch.no_grad()
def sample(net, active, *, seed):
    """Run 30 official Wan flow steps, CFG 5, from pure noise. Takes no target/GT."""
    from diffsynth.diffusion import FlowMatchScheduler

    pipe = net.pipe
    scheduler = FlowMatchScheduler("Wan")
    scheduler.set_timesteps(30, denoising_strength=1.0, shift=5.0)
    latent = pipe.generate_noise(LATENT_SHAPE, seed=int(seed), rand_device="cpu")
    condition = vace_condition(net.inactive, active)
    was_training = pipe.vace.training
    pipe.vace.eval()
    try:
        with torch.autocast(device_type=torch.device(pipe.device).type, dtype=torch.bfloat16):
            for t in scheduler.timesteps:
                inputs = dict(dit=pipe.dit, vace=pipe.vace, latents=latent,
                              timestep=t.reshape(1).to(device=pipe.device, dtype=pipe.torch_dtype),
                              vace_context=condition, vace_scale=1.0)
                velocity = pipe.cfg_guided_model_fn(pipe.model_fn, 5.0, inputs,
                                                    {"context": net.positive}, {"context": net.negative})
                # Wan uses the original FP32 scheduler timestep here, not the BF16 network input.
                latent = scheduler.step(velocity, t, latent)
    finally:
        pipe.vace.train(was_training)
    return latent.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()


def lora_state(net):
    """A CPU snapshot in DiffSynth's VACE-only safetensors naming convention."""
    return {name: parameter.detach().to(device="cpu", copy=True).contiguous()
            for name, parameter in net.named_lora.items()}


@torch.no_grad()
def restore_lora(net, state):
    """Validate the whole mapping before copying into the existing optimizer parameters."""
    if state.keys() != net.named_lora.keys():
        raise ValueError("LoRA state does not exactly match the VACE adapter keys")
    for name, parameter in net.named_lora.items():
        value = state[name]
        if value.shape != parameter.shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Invalid VACE LoRA tensor {name}")
    for name, parameter in net.named_lora.items():
        parameter.copy_(state[name])


def save_lora(net, path, step):
    """Atomically export the inference delta. Full trainer resumes also require AdamW and cursor/RNG."""
    from safetensors.torch import save_file

    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as f:
        temp_path = Path(f.name)
    try:
        save_file(lora_state(net), str(temp_path),
                  metadata={"base_model": "vace", "optimizer_update": str(step),
                            "checkpoint_type": "lora_delta_not_resume_state"})
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
