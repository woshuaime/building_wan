"""Refine a single geometry code against its own input through a frozen native Wan decoder."""
import math

import torch
import torch.nn.functional as F

from experiments.pointcloud_vace.mesh_depth_full import network


# The fixed camera orbit has near = R/sin(22.5deg)-R and far = R/sin(22.5deg)+R.
NEAR_OVER_RANGE = (1 / math.sin(math.pi/8) - 1) / 2


class GeometryObjective:
    def __init__(self, clip, near_over_range=NEAR_OVER_RANGE):
        self.depth = clip[...,:2].mean(-1)
        self.foreground = clip[...,2] >= .5
        a = self.foreground.float()[:,None]
        upper = F.max_pool2d(a,5,1,2)
        lower = -F.max_pool2d(-a,5,1,2)
        self.edge = (upper-lower)[:,0]
        self.near = float(near_over_range)
        self.inv = 1 / (self.near + self.depth)
        self.pairs = []
        for axis in (1,2):
            for stride in (1,4):
                left = [slice(None)]*3
                right = left.copy()
                left[axis] = slice(None,-stride)
                right[axis] = slice(stride,None)
                left,right = tuple(left),tuple(right)
                target_diff = self.inv[left]-self.inv[right]
                inside = (self.foreground[left] & self.foreground[right]
                          & ((self.depth[left]-self.depth[right]).abs() < .04*stride))
                self.pairs.append((left,right,target_diff,inside))

    @staticmethod
    def masked_mean(values, mask):
        return (values*mask).sum() / mask.sum().clamp_min(1)

    def __call__(self, decoded):
        depth = decoded[...,:2].mean(-1)
        alpha = decoded[...,2]
        delta = depth-self.depth
        fit = self.masked_mean(delta.abs(),self.foreground)
        foreground = self.foreground.float()
        opacity_error = (alpha-foreground).square()
        opacity = .5*(self.masked_mean(opacity_error, self.foreground)
                      + self.masked_mean(opacity_error, ~self.foreground))
        edge = self.masked_mean(opacity_error,self.edge)
        inv = 1/(self.near+depth)
        slope = sum(self.masked_mean((inv[a]-inv[b]-reference).abs(), mask)
                    for a,b,reference,mask in self.pairs) / len(self.pairs)
        return fit + 3*slope + .20*opacity + .12*edge


@torch.enable_grad()
def encode_clip(vae, geometry, *, steps=8, lr=.055, near_over_range=NEAR_OVER_RANGE, callback=None):
    """Optimize only this input's latent. GT is required only when the input is a training target."""
    if steps < 1 or lr <= 0 or near_over_range <= 0:
        raise ValueError("Expected a positive refinement budget, learning rate and metric near/depth range")
    if any(p.requires_grad for p in vae.parameters()):
        raise ValueError("Encoding refinement requires a frozen Wan VAE")
    param = next(vae.parameters())
    initial = network.encode_clip(vae,geometry).to(device=param.device,dtype=torch.float32)
    reference = torch.as_tensor(geometry,device=param.device,dtype=torch.float32)
    objective = GeometryObjective(reference,near_over_range)
    latent = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam([latent],lr=lr)
    for step in range(1,steps+1):
        optimizer.zero_grad(set_to_none=True)
        try:
            video = vae.single_decode(latent.to(param.dtype),param.device)
            decoded = video[0].permute(1,2,3,0).float().add(1).mul(.5)
            loss = objective(decoded) + .002*(latent-initial).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite geometry encoding objective")
            loss.backward()
        finally:
            vae.model.clear_cache()
        if latent.grad is None or not torch.isfinite(latent.grad).all():
            raise FloatingPointError("Invalid geometry encoding gradient")
        optimizer.step()
        if callback is not None:
            callback(step, latent.detach(), float(loss.detach()))
        del video,decoded,loss
    return latent.detach().to(device="cpu",dtype=torch.bfloat16).contiguous()
