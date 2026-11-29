"""Encode fine depth as quadrature phase, with absolute range and silhouette on blue.

Input and returned decoded geometry use the original floating [D,D,A] convention.
Only normalized camera-z and its validity mask enter this representation.
"""
import numpy as np

PERIODS = 2
AMPLITUDE = .44
PEDESTAL = .28


def pack(clip, periods=PERIODS):
    image = np.asarray(clip, dtype=np.float32)
    d = (image[..., 0] + image[..., 1]) * .5
    mask = image[..., 2] >= .5
    phase = (2 * np.pi * periods) * d
    return np.stack((.5 + AMPLITUDE * np.cos(phase) * mask, .5 + AMPLITUDE * np.sin(phase) * mask,
                     np.where(mask, PEDESTAL + (1 - PEDESTAL) * d, 0)), axis=-1).astype(np.float32)


def unpack(clip, periods=PERIODS):
    image = np.asarray(clip, dtype=np.float32)
    x, y, blue = image[..., 0] - .5, image[..., 1] - .5, image[..., 2]
    coarse = (blue - PEDESTAL) / (1 - PEDESTAL)
    fraction = np.arctan2(y, x) / (2 * np.pi)
    depth = (np.rint(periods * coarse - fraction) + fraction) / periods
    # Blue's large gap between the background and near range carries the silhouette.
    mask = np.clip(blue / PEDESTAL, 0, 1)
    return np.stack((depth.clip(0, 1), depth.clip(0, 1), mask), axis=-1)
