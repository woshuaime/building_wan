"""Encode calibrated surface elevation; camera rays convert it back to metric depth."""
import numpy as np

from .planes import _rays


def _parameters(rig, observed_z):
    low, high = observed_z
    r = (rig.far - rig.near) / 2
    # Give missing low walls space even when the measured points are only on roofs.
    lo = low - max(1.0, .12*r, .22*(high-low))
    hi = high + max(.5, .045*r, .10*(high-low))
    return lo, hi


def _height_code(z, lo, hi):
    span = hi-lo
    u = (z-lo)/span
    # Allocate most of the signal to the observed height interval. Both tails
    # stay invertible, including unobserved wall feet below the point cloud.
    low = .10/(1+np.maximum(-u,0)*8)
    high = 1-.10/(1+np.maximum(u-1,0)*8)
    return np.where(u<0, low, np.where(u>1,high,.1+.8*u))


def _height(rgb, lo, hi):
    v = np.clip(rgb, .002, .998)
    u = np.where(v<.1, (1-.10/v)/8, np.where(v>.9, 1+(.10/(1-v)-1)/8, (v-.10)/.8))
    return lo + (hi-lo)*u


def _world_ray_z(rays, e):
    eye = -e[:3,:3].T @ e[:3,3]
    return float(eye[2]), (rays @ e[:3, :3][:, 2]).astype(np.float32)


def pack(depth, rig, observed_z, mode='duplicate'):
    lo, hi = _parameters(rig, observed_z)
    rays = _rays(rig)
    out = np.zeros((*depth.shape,3),np.float32)
    for i,e in enumerate(rig.local_extrinsics[:16]):
        eye,zray=_world_ray_z(rays,e)
        d=depth[i]; valid=d>0
        z=eye+rig.origin[2]+d*zray
        h=np.where(valid,_height_code(z,lo,hi),0)
        out[i,...,0]=h
        out[i,...,1]=h if mode=='duplicate' else np.where(valid,(d-rig.near)/(rig.far-rig.near),0)
        out[i,...,2]=valid
    out[-1]=out[0]
    return out


def unpack(video, rig, observed_z, mode='duplicate'):
    video=np.asarray(video,dtype=np.float32)
    lo,hi=_parameters(rig,observed_z)
    rays=_rays(rig)
    depth=np.zeros(video.shape[:3],np.float32)
    for i,e in enumerate(rig.local_extrinsics[:16]):
        eye,zray=_world_ray_z(rays,e)
        rgb=video[i]
        h=(rgb[...,0]+rgb[...,1])*.5 if mode=='duplicate' else rgb[...,0]
        z=_height(h,lo,hi)
        d=(z-rig.origin[2]-eye)/np.where(abs(zray)>.01,zray,np.nan)
        valid=(rgb[...,2]>=.5)&(d>=rig.near)&(d<=rig.far)
        depth[i]=np.where(valid,d,0)
    depth[-1]=depth[0]
    return depth
