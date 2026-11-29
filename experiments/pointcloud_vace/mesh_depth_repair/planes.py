"""Wan RGB representation of a surface normal and signed plane distance in survey-local coordinates."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

OFFSET_GAIN = .37
OFFSET_BIAS = .57
NORMAL_GAIN = .46


def _rays(rig):
    y, x = np.indices((rig.size, rig.size), dtype=np.float32)
    return np.stack(((x-rig.K[0, 2])/rig.K[0, 0], (y-rig.K[1, 2])/rig.K[1, 1],
                     np.ones_like(x)), axis=-1).astype(np.float32)


def _encode_normals(normal):
    flat = normal / np.maximum(np.abs(normal).sum(-1, keepdims=True), 1e-12)
    xy = flat[..., :2]
    return np.where(flat[..., 2:] < 0, (1-np.abs(xy[..., ::-1])) * np.where(xy < 0, -1., 1.), xy)


def _decode_normals(xy):
    xy = np.asarray(xy).clip(-1, 1)
    z = 1 - np.abs(xy).sum(axis=-1)
    t = np.maximum(-z, 0)[..., None]
    raw = np.concatenate((xy - np.where(xy < 0, -t, t), z[..., None]), axis=-1)
    return raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-12)


def _tangent(points, d, axis):
    # Prefer the smaller local depth jump so a foreground boundary does not
    # connect front and back faces. Isolated measured points get a view-facing plane.
    before = np.roll(d, 1, axis=axis)
    after = np.roll(d, -1, axis=axis)
    boundary = [slice(None)] * 2
    boundary[axis] = 0
    before[tuple(boundary)] = 0
    boundary[axis] = -1
    after[tuple(boundary)] = 0
    use_after = (after > 0) & ((before <= 0) | (np.abs(after - d) <= np.abs(before - d)))
    left = points - np.roll(points, 1, axis=axis)
    right = np.roll(points, -1, axis=axis) - points
    return np.where(use_after[..., None], right, left), (before > 0) | (after > 0)


def pack(depth, rig):
    """Convert a metric camera-z sequence to [octahedral normal.xy, plane offset with matte]."""
    rays = _rays(rig)
    radius = (rig.far-rig.near)*.5
    out = np.empty((*depth.shape, 3), dtype=np.float32)
    for i, e in enumerate(rig.local_extrinsics[:16]):
        d = depth[i]
        p = d[..., None] * rays
        dx, xok = _tangent(p, d, 1)
        dy, yok = _tangent(p, d, 0)
        norm = np.cross(dx, dy)
        size = np.linalg.norm(norm, axis=-1)
        ok = xok & yok & (size > 1e-10)
        norm = np.where(ok[..., None], norm / np.maximum(size[..., None], 1e-10), [0, 0, -1])
        norm *= np.where(np.sum(norm*rays, axis=-1) > 0, -1., 1.)[..., None]
        r, t = e[:3, :3], e[:3, 3]
        world_n = norm @ r
        # n_world dot P_world_local = n_camera dot (P_camera - t).
        h = np.sum(norm*(p-t), axis=-1)
        valid = d > 0
        out[i, ..., :2] = np.where(valid[..., None], .5 + NORMAL_GAIN*_encode_normals(world_n), .5)
        out[i, ..., 2] = np.where(valid, (OFFSET_BIAS + OFFSET_GAIN*h/radius).clip(.12, 1), 0)
    out[-1] = out[0]
    return out


def _palette(colors, bins=80):
    # Every visible plane has the same code from all its observing cameras.
    # Extract well-supported modes in this shared space; sparse unmatched colours
    # can still be represented without borrowing a GT face or normal.
    rgb = colors.reshape(-1, 3)
    rgb = rgb[rgb[:, 2] > .15]
    if not len(rgb):
        return np.empty((0, 3))
    hist, _ = np.histogramdd(rgb, bins=bins, range=((0, 1),)*3)
    smooth = ndimage.gaussian_filter(hist, .9)
    peaks = (smooth == ndimage.maximum_filter(smooth, size=5)) & (smooth > max(.45, len(rgb)*.000055))
    centres = (np.argwhere(peaks)+.5)/bins
    if not len(centres):
        return np.empty((0, 3))
    tree = cKDTree(centres)
    dist, idx = tree.query(rgb)
    order = np.argsort(idx)
    bounds = np.searchsorted(idx[order], np.arange(len(centres)+1))
    for k in range(len(centres)):
        group = order[bounds[k]:bounds[k+1]]
        close = group[dist[group] < .035]
        if len(close) >= 8:
            centres[k] = np.median(rgb[close], axis=0)
    return centres.astype(np.float32)


def unpack(video, rig, *, regularize=True):
    """Decode only the generated clip and observed camera calibration into camera-z."""
    video = np.asarray(video, dtype=np.float32)
    out = np.zeros(video.shape[:3], np.float32)
    rays = _rays(rig)
    radius = (rig.far-rig.near)*.5
    palette = _palette(video[:16, ::3, ::3, :]) if regularize else []
    tree = cKDTree(palette) if len(palette) else None
    for i, e in enumerate(rig.local_extrinsics[:16]):
        image = video[i]
        mask = image[..., 2] > .14
        raw = image[mask]
        if not len(raw):
            continue
        pixel_ray = rays[mask] @ e[:3,:3]
        eye = -e[:3,:3].T @ e[:3,3]
        def intersect(rgb):
            n = _decode_normals((rgb[..., :2]-.5)/NORMAL_GAIN)
            denom = np.sum(n*pixel_ray, axis=-1)
            h = (rgb[...,2]-OFFSET_BIAS) * (radius/OFFSET_GAIN)
            z = (h - n @ eye)/np.where(np.abs(denom) > .02, denom, np.nan)
            return z, (denom < -.035) & (z >= rig.near) & (z <= rig.far)
        z, valid = intersect(raw)
        if tree is not None:
            count = min(len(palette), 5)
            delta, indices = tree.query(raw, k=list(range(1, count+1)))
            snapped = np.zeros(raw.shape[0], dtype=bool)
            for j in range(count):
                zz, good = intersect(palette[indices[:, j]])
                select = ~snapped & good & (delta[:, j] <= .135)
                z[select] = zz[select]
                snapped |= select
            valid |= snapped
            # Values confused at a contour can interpolate unrelated plane codes.
            # A nearby unambiguous interior assignment is more stable there.
            certainty = np.zeros_like(mask)
            certainty[mask] = snapped & (delta[:, 0] < .087)
            if certainty.any():
                uncertain = mask & ~certainty
                dist, nearest = ndimage.distance_transform_edt(~certainty, return_indices=True)
                idx = np.zeros_like(mask, dtype=np.int32)
                idx[mask] = np.arange(len(raw))
                borrowed = uncertain & (dist <= 3.)
                if borrowed.any():
                    dest = idx[borrowed]
                    src = idx[tuple(nearest[:, borrowed])]
                    rgb = raw.copy()
                    rgb[dest] = palette[indices[src,0]]
                    zz, good = intersect(rgb)
                    dest = dest[good[dest]]
                    z[dest] = zz[dest]
                    valid[dest] = True
        values = np.where(valid, z, 0).astype(np.float32)
        out[i][mask] = values
    out[-1] = out[0]
    return out
