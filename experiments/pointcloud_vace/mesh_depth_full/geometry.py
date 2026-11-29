"""Observed-only camera construction, metric camera-z clips and sparse TSDF fusion."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit
from scipy.spatial import Delaunay, QhullError, cKDTree

from experiments.pointcloud_vace.adapter_gt_v2.scripts.data import read_xyz as read_points


SIZE = 512
VIEWS = 16


@dataclass(frozen=True)
class CameraRig:
    origin: np.ndarray
    K: np.ndarray
    local_extrinsics: np.ndarray
    near: float
    far: float
    voxel_size: float
    size: int = SIZE

    @property
    def extrinsics(self):
        """World-to-camera, camera looks along +Z, +X right, +Y down."""
        matrices = self.local_extrinsics.copy()
        matrices[:, :3, 3] -= matrices[:, :3, :3] @ self.origin
        return matrices


@dataclass
class Observation:
    points: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    cameras: CameraRig
    visible_points: list
    depth: np.ndarray
    video: np.ndarray


def make_cameras(points):
    """All calibration, range and TSDF resolution are functions of the observed XYZ."""
    lo, hi = np.min(points, axis=0), np.max(points, axis=0)
    span = float(np.linalg.norm(hi - lo))
    if not np.isfinite(span) or span < 1e-5:
        raise ValueError("Degenerate observed building extent")
    # Sparse airborne observations can contain only the roof. Reserve wall-foot room
    # from observed horizontal extent, without consulting an external ground elevation.
    lo[2] = min(lo[2], hi[2] - .60 * max(hi[0] - lo[0], hi[1] - lo[1]))
    origin = (lo + hi) * .5
    radius = 1.12 * float(np.linalg.norm(hi - lo)) / 2
    half_fov = np.radians(22.5)
    distance = radius / np.sin(half_fov)
    focal = (SIZE / 2) / np.tan(half_fov)
    center = (SIZE - 1) / 2
    K = np.array([[focal, 0., center], [0., focal, center], [0., 0., 1.]])
    elevation = np.radians(25.)
    views = []
    for azimuth in np.arange(VIEWS) * (2 * np.pi / VIEWS):
        eye = distance * np.array([np.cos(elevation) * np.cos(azimuth),
                                   np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
        forward = -eye / distance
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        rotation = np.stack((right, np.cross(forward, right), forward))
        view = np.eye(4)
        view[:3, :3] = rotation
        view[:3, 3] = -rotation @ eye
        views.append(view)
    return CameraRig(origin, K, np.stack(views + views[:1]), distance - radius,
                     distance + radius, float(np.clip(span / 230., .035, .15)))


def read_mesh(path):
    """Read world-coordinate OBJ, including indexed normals, UVs and negative indices."""
    vertices, faces = [], []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            words = line.partition("#")[0].split()
            if not words:
                continue
            if words[0] == "v":
                vertices.append(tuple(map(float, words[1:4])))
            elif words[0] == "f":
                raw = [int(word.split("/")[0]) for word in words[1:]]
                if any(index == 0 for index in raw):
                    raise ValueError(f"Invalid zero OBJ index in {path}")
                indices = [i - 1 if i > 0 else len(vertices) + i for i in raw]
                faces.extend((indices[0], a, b) for a, b in zip(indices[1:], indices[2:]))
    v, f = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    if not len(f) or not np.isfinite(v).all() or np.min(f) < 0 or np.max(f) >= len(v):
        raise ValueError(f"Invalid triangle geometry in {path}")
    v, remap = np.unique(v, axis=0, return_inverse=True)
    f = remap[f]
    _, keep = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    f = f[np.sort(keep)]
    tri = v[f]
    nonzero = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) > 1e-10
    if not nonzero.any():
        raise ValueError(f"No nondegenerate faces in {path}")
    return v, np.ascontiguousarray(f[nonzero])


def conservative_mesh(points):
    """Triangulate only short, locally smooth, supported patches in three projections."""
    v = np.unique(points, axis=0)
    empty = np.empty((0, 3), dtype=np.int64)
    if len(v) < 4:
        return v, empty
    local = v - v.mean(0)
    tree = cKDTree(local)
    distances, near = tree.query(local, k=min(10, len(v)))
    neighborhoods = local[near] - local[near].mean(axis=1, keepdims=True)
    covariance = neighborhoods.transpose(0, 2, 1) @ neighborhoods / near.shape[1]
    eigen, axes = np.linalg.eigh(covariance)
    normals = axes[:, :, 0]
    stable = eigen[:, 0] <= .22 * np.maximum(eigen[:, 1], 1e-12)
    # Metric cap avoids triangles across a wall opening in extremely sparse sampling.
    limits = np.clip(2.25 * distances[:, min(3, len(v) - 1)], .12, 1.2)
    result = []
    for axis in range(3):
        uv = np.delete(local, axis, axis=1)
        uv, index = np.unique(uv, axis=0, return_index=True)
        if len(index) < 3:
            continue
        try:
            f = index[Delaunay(uv).simplices]
        except QhullError:
            continue
        tri = local[f]
        sides = np.roll(tri, -1, axis=1) - tri
        lengths = np.linalg.norm(sides, axis=2)
        cross = np.cross(sides[:, 0], -sides[:, 2])
        area2 = np.linalg.norm(cross, axis=1)
        normal = cross / np.maximum(area2[:, None], 1e-12)
        endpoint_limit = np.minimum(limits[f], np.roll(limits[f], -1, axis=1))
        alignment = np.abs((normals[f] * normal[:, None]).sum(axis=2))
        ok = ((np.argmax(np.abs(normal), axis=1) == axis) & (area2 > .06 * lengths.max(axis=1)**2)
              & (lengths <= endpoint_limit).all(axis=1)
              & ((alignment >= .80) & stable[f]).all(axis=1))
        if ok.any():
            result.append(f[ok])
    if not result:
        return v, empty
    return v, np.ascontiguousarray(np.concatenate(result), dtype=np.int64)


@njit
def _raster(xy, z, faces, width, near, far):
    depth = np.zeros((width, width), np.float32)
    for ia, ib, ic in faces:
        a, b, c = xy[ia], xy[ib], xy[ic]
        za, zb, zc = z[ia], z[ib], z[ic]
        # The prescribed rig puts its scene in front of the eye. Never bridge the camera plane.
        if min(za, zb, zc) <= 0:
            continue
        x0 = max(0, int(np.ceil(min(a[0], b[0], c[0]))))
        x1 = min(width - 1, int(np.floor(max(a[0], b[0], c[0]))))
        y0 = max(0, int(np.ceil(min(a[1], b[1], c[1]))))
        y1 = min(width - 1, int(np.floor(max(a[1], b[1], c[1]))))
        bx, by = b[0] - a[0], b[1] - a[1]
        cx, cy = c[0] - a[0], c[1] - a[1]
        det = bx * cy - by * cx
        if abs(det) < 1e-10:
            continue
        for y in range(y0, y1 + 1):
            dy = y - a[1]
            for x in range(x0, x1 + 1):
                dx = x - a[0]
                u = (dx * cy - dy * cx) / det
                w = (bx * dy - by * dx) / det
                if u < -1e-8 or w < -1e-8 or u + w > 1.00000001:
                    continue
                value = 1 / ((1 - u - w) / za + u / zb + w / zc)
                if near <= value <= far and (depth[y, x] == 0 or value < depth[y, x]):
                    depth[y, x] = value
    return depth


def project(local, extrinsic, rig):
    cam = local @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    z = cam[:, 2]
    xy = cam[:, :2] / np.maximum(z[:, None], 1e-8) * rig.K[[0, 1], [0, 1]] + rig.K[:2, 2]
    return xy, z


def render_mesh(vertices, faces, rig):
    local = vertices - rig.origin
    depth = np.empty((VIEWS + 1, rig.size, rig.size), dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.int64)
    for i, e in enumerate(rig.local_extrinsics[:VIEWS]):
        xy, z = project(local, e, rig)
        depth[i] = _raster(xy, z, f, rig.size, rig.near, rig.far)
    depth[-1] = depth[0]
    return depth


def encode_depth(depth, rig):
    """Float32 [D,D,A]. D is linear near→far; validity is represented only by A."""
    valid = (depth >= rig.near) & (depth <= rig.far) & np.isfinite(depth)
    d = np.where(valid, (depth - rig.near) / (rig.far - rig.near), 0).astype(np.float32)
    return np.stack((d, d, valid.astype(np.float32)), axis=-1)


def decode_depth(video, rig):
    video = np.asarray(video)
    if video.shape != (VIEWS + 1, rig.size, rig.size, 3) or not np.issubdtype(video.dtype, np.floating):
        raise ValueError("Geometry clip requires float [17,H,W,3] in [0,1]")
    if not np.isfinite(video).all() or video.min() < 0 or video.max() > 1:
        raise ValueError("Invalid geometry clip values")
    d = (video[..., 0].astype(np.float32) + video[..., 1]) * .5
    return np.where(video[..., 2] >= .5, rig.near + d * (rig.far - rig.near), 0).astype(np.float32)


def render_observation(points, vertices, faces, rig):
    """Project an existing observed point set and measured local triangles into a fixed rig."""
    depth = render_mesh(vertices, faces, rig)
    visible_points = []
    for i, e in enumerate(rig.local_extrinsics[:VIEWS]):
        xy, z = project(points - rig.origin, e, rig)
        uv = np.rint(xy).astype(np.int64)
        inside = ((uv >= 0) & (uv < rig.size)).all(axis=1) & (z >= rig.near) & (z <= rig.far)
        ix = np.flatnonzero(inside)
        x, y = uv[ix].T
        # Z-buffer original point centers against each other and the local observed surface.
        foreground = np.where(depth[i] > 0, depth[i], np.float32(np.inf))
        np.minimum.at(foreground, (y, x), z[ix].astype(np.float32))
        visible = z[ix] <= foreground[y, x] + .5 * rig.voxel_size
        visible_points.append(points[ix[visible]])
        depth[i] = np.where(np.isfinite(foreground), foreground, 0)
    depth[-1] = depth[0]
    visible_points.append(visible_points[0])
    return Observation(points, vertices, faces, rig, visible_points, depth, encode_depth(depth, rig))


def prepare_observation(point_path):
    points = read_points(point_path)
    rig = make_cameras(points)
    vertices, faces = conservative_mesh(points)
    return render_observation(points, vertices, faces, rig)


def prepare_donor(point_path, target_rig):
    """Project a replacement condition into the target camera with an observed-only similarity."""
    points = read_points(point_path)
    donor_rig = make_cameras(points)
    # Determine neighbour support and triangulate at the physical density of the original scan.
    vertices, faces = conservative_mesh(points)
    scale = (target_rig.far - target_rig.near) / (donor_rig.far - donor_rig.near)
    def in_target(coords):
        return (coords - donor_rig.origin) * scale + target_rig.origin
    return render_observation(in_target(points), in_target(vertices), faces, target_rig)


class EmptyReconstruction(ValueError):
    """No metric surface could be extracted from an otherwise valid depth clip."""


def fuse_tsdf(depth, rig):
    """Integrate 16 unique metric-z images in a local metric frame; return world XYZ."""
    import open3d as o3d

    depth = np.asarray(depth)
    if depth.shape != (VIEWS + 1, rig.size, rig.size) or not np.isfinite(depth).all():
        raise ValueError("TSDF expects finite metric depth with shape [17,H,W]")
    integration = o3d.pipelines.integration
    volume = integration.ScalableTSDFVolume(voxel_length=rig.voxel_size, sdf_trunc=4 * rig.voxel_size,
                                            color_type=integration.TSDFVolumeColorType.NoColor,
                                            depth_sampling_stride=1)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(rig.size, rig.size, rig.K[0, 0], rig.K[1, 1],
                                                   rig.K[0, 2], rig.K[1, 2])
    black = o3d.geometry.Image(np.zeros((rig.size, rig.size, 3), dtype=np.uint8))
    for d, extrinsic in zip(depth[:VIEWS], rig.local_extrinsics):
        metric = np.ascontiguousarray(np.where((d >= rig.near) & (d <= rig.far), d, 0), dtype=np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            black, o3d.geometry.Image(metric), depth_scale=1., depth_trunc=rig.far + .001,
            convert_rgb_to_intensity=False)
        volume.integrate(rgbd, intrinsic, extrinsic)
    surface = volume.extract_triangle_mesh()
    vertices = np.asarray(surface.vertices).copy() + rig.origin
    faces = np.asarray(surface.triangles).copy()
    if not len(faces):
        raise EmptyReconstruction("No TSDF zero crossing with sufficient observation")
    return vertices, faces


def write_obj(path, vertices, faces):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".obj.tmp")
    with tmp.open("w", encoding="ascii") as stream:
        stream.write("# World-coordinate meters\n")
        np.savetxt(stream, vertices, fmt="v %.9f %.9f %.9f")
        np.savetxt(stream, np.asarray(faces) + 1, fmt="f %d %d %d")
    tmp.replace(path)
