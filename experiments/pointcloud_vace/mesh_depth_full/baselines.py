"""Point-only Poisson baseline and local, observation-constrained planar correction."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import geometry as geo

MAX_OFFSET_M = .75


def poisson_depth(obs):
    """Oriented observed points -> screened Poisson surface -> the fixed camera-z images."""
    import open3d as o3d

    rig = obs.cameras
    points = np.unique(obs.points - rig.origin, axis=0)
    empty = np.zeros_like(obs.depth, dtype=np.float32)
    if len(points) < 6 or np.linalg.matrix_rank(points - points.mean(0)) < 2:
        return empty
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=min(18, len(points))))
    # Orient each observed tangent outward from the observed building centre. Above-
    # ground roof normals face the sensor even for a perfectly coplanar roof scan.
    normals = np.asarray(cloud.normals).copy()
    signs = np.einsum("ij,ij->i", normals, points)
    ambiguous = np.abs(signs) < 1e-7
    signs[ambiguous] = normals[ambiguous, 2]
    normals[signs < 0] *= -1
    cloud.normals = o3d.utility.Vector3dVector(normals)
    mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud, depth=8, scale=1.1, linear_fit=False, n_threads=2)
    if not len(density):
        return empty
    mesh.remove_vertices_by_mask(np.asarray(density) < np.quantile(density, .02))
    faces = np.asarray(mesh.triangles)
    if not len(faces):
        return empty
    return geo.render_mesh(np.asarray(mesh.vertices) + rig.origin, faces, rig)


def _normals(triangles):
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(cross, axis=1)
    return cross / np.maximum(length[:, None], 1.e-12), length * .5


@dataclass
class Patch:
    centre: np.ndarray
    normal: np.ndarray
    samples: np.ndarray
    offset: float = 0.


def _planes(vertices, faces):
    """Connected measured triangles sharing an edge and a compatible tangent plane."""
    if len(faces) < 4:
        return []
    tri = vertices[faces]
    normals, areas = _normals(tri)
    n = len(faces)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(n), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    same = (edges[1:] == edges[:-1]).all(1)
    a, b = owner[1:][same], owner[:-1][same]
    good = np.abs((normals[a] * normals[b]).sum(1)) >= np.cos(np.radians(10))
    graph = coo_matrix((np.ones(good.sum()), (a[good], b[good])), shape=(n, n))
    _, groups = connected_components(graph, directed=False)
    patches = []
    for face_ids in np.split(np.argsort(groups, kind="stable"), np.cumsum(np.bincount(groups))[:-1]):
        if len(face_ids) < 4 or areas[face_ids].sum() < .5:
            continue
        points = vertices[np.unique(faces[face_ids])]
        if len(points) < 6:
            continue
        centre = points.mean(0)
        _, singular, axes = np.linalg.svd(points - centre, full_matrices=False)
        normal = axes[-1]
        if singular[1] / np.sqrt(len(points)) < .12 or np.quantile(np.abs((points-centre) @ normal), .95) > .065:
            continue
        patches.append(Patch(centre, normal, np.concatenate([points, tri[face_ids].mean(1)])))
    return patches


class Surface:
    def __init__(self, verts, faces):
        import open3d as o3d

        self.scene = o3d.t.geometry.RaycastingScene(nthreads=2)
        self.scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(verts, dtype=np.float32)),
                                 o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32)))
        self.normals, _ = _normals(verts[faces])
        self.centroids = verts[faces].mean(1)

    def cast(self, origin, directions):
        rays = np.concatenate([np.broadcast_to(origin, directions.shape), directions], axis=1)
        hit = self.scene.cast_rays(np.ascontiguousarray(rays, dtype=np.float32), nthreads=2)
        return hit["t_hit"].numpy(), hit["primitive_ids"].numpy().astype(np.int64)

    def near(self, points):
        nearest = self.scene.compute_closest_points(np.ascontiguousarray(points, dtype=np.float32), nthreads=2)
        return nearest["points"].numpy(), nearest["primitive_ids"].numpy().astype(np.int64)


def _assign(patches, surface):
    """One signed, bounded shift per supported patch. Ambiguous raw faces are locked."""
    face_labels = np.full(len(surface.centroids), -1, dtype=np.int32)
    if not patches:
        return face_labels, []
    centres_tree = cKDTree(surface.centroids)
    accepted = []
    for patch in patches:
        nearest, face = surface.near(patch.samples)
        parallel = np.abs(surface.normals[face] @ patch.normal) >= np.cos(np.radians(15))
        local = np.linalg.norm(nearest-patch.samples, axis=1) <= MAX_OFFSET_M + .08
        compatible = parallel & local
        if compatible.sum() < max(6, .60 * len(compatible)):
            continue
        offsets = (nearest[compatible] - patch.centre) @ patch.normal
        offset = float(np.median(offsets))
        if not .02 <= abs(offset) <= MAX_OFFSET_M or np.quantile(np.abs(offsets-offset), .90) > .08:
            continue
        support_radius = .65
        reach = float(np.linalg.norm(patch.samples - patch.centre, axis=1).max()) + support_radius + abs(offset) + .085
        ids = np.asarray(centres_tree.query_ball_point(patch.centre, reach), dtype=np.int64)
        centres = surface.centroids[ids]
        projected = centres - ((centres - patch.centre) @ patch.normal)[:, None] * patch.normal
        supported = cKDTree(patch.samples).query(projected, distance_upper_bound=support_radius)[0] < support_radius
        parallel = np.abs(surface.normals[ids] @ patch.normal) >= np.cos(np.radians(15))
        aligned = np.abs((centres - patch.centre) @ patch.normal - offset) <= .085
        selected = ids[supported & parallel & aligned]
        if not len(selected):
            continue
        # -2 marks competing measured planes; this face must never be reassigned.
        face_labels[selected] = np.where(face_labels[selected] == -1, len(accepted), -2)
        patch.offset = offset
        accepted.append(patch)
    return face_labels, accepted


def _rays(rig, view, ys, xs):
    extrinsic = rig.local_extrinsics[view]
    direction = np.column_stack(((xs - rig.K[0, 2]) / rig.K[0, 0],
                                 (ys - rig.K[1, 2]) / rig.K[1, 1], np.ones(len(xs))))
    rotation = extrinsic[:3, :3]
    return -rotation.T @ extrinsic[:3, 3], direction @ rotation


def _new_seams(before, after, voxel):
    jumps = 0
    for axis in (1, 2):
        a = np.diff(before, axis=axis)
        b = np.diff(after, axis=axis)
        lo = np.take(before, np.arange(before.shape[axis] - 1), axis=axis)
        hi = np.take(before, np.arange(1, before.shape[axis]), axis=axis)
        jumps += np.count_nonzero((lo > 0) & (hi > 0) & (np.abs(a) <= max(.06, voxel))
                                  & (np.abs(b) > max(.18, 2.5 * voxel)))
    return int(jumps)


def _shift_depth(depth, rig, surface, labels, patches):
    corrected = depth.copy()
    normals = np.asarray([p.normal for p in patches])
    shifts = np.asarray([p.offset for p in patches])
    centres = np.asarray([p.centre for p in patches])
    supports = [cKDTree(p.samples) for p in patches]
    for view in range(geo.VIEWS):
        ys, xs = np.nonzero(depth[view] > 0)
        if not len(ys):
            continue
        origin, dirs = _rays(rig, view, ys, xs)
        z, face = surface.cast(origin, dirs)
        value = depth[view, ys, xs]
        hit = np.isfinite(z) & (np.abs(z-value) <= max(.12, 2*rig.voxel_size))
        candidates = np.full(len(face), -1, dtype=np.int32)
        candidates[hit] = labels[face[hit]]
        # TSDF marching cubes can trim a pixel strip at the silhouette of an
        # otherwise continuous sheet. Extend the same offset onto a missing ray
        # only within one projected voxel of a unique label and finite support.
        width = min(3, max(1, int(np.ceil(rig.K[0, 0]*rig.voxel_size / rig.near))))
        votes = np.full((rig.size, rig.size), -1, dtype=np.int32)
        votes[ys, xs] = candidates
        highest = maximum_filter(votes, size=2*width+1)
        lowest = minimum_filter(np.where(votes >= 0, votes, len(patches)), size=2*width+1)
        fill = ~np.isfinite(z) & (highest[ys,xs] >= 0) & (highest[ys,xs] == lowest[ys,xs])
        for label in np.unique(highest[ys[fill], xs[fill]]):
            ix = np.flatnonzero(fill & (highest[ys,xs] == label))
            xyz = origin + dirs[ix] * value[ix,None]
            signed = (xyz-centres[label]) @ normals[label]
            projected = xyz - signed[:,None]*normals[label]
            supported = supports[label].query(projected, distance_upper_bound=.65)[0] < .65
            candidates[ix[supported & (np.abs(signed - shifts[label]) <= .06)]] = label
        ids = np.flatnonzero(candidates >= 0)
        patch_ids = candidates[ids]
        cos = (normals[patch_ids] * dirs[ids]).sum(1)
        usable = np.abs(cos) > .4 * np.linalg.norm(dirs[ids], axis=1)
        ids, cos, patch_ids = ids[usable], cos[usable], patch_ids[usable]
        # For a fixed ray, moving a plane normally by -offset gives this camera-z change.
        revised = value[ids] - shifts[patch_ids] / cos
        valid = (revised >= rig.near) & (revised <= rig.far)
        corrected[view, ys[ids[valid]], xs[ids[valid]]] = revised[valid]
    corrected[-1] = corrected[0]
    return corrected


def _double_hits(surface, patches, voxel):
    """Count distinct parallel layers directly behind/in front of measured support."""
    points = np.concatenate([p.samples[::max(1, len(p.samples)//200)] for p in patches])
    normals = np.concatenate([np.broadcast_to(p.normal, p.samples[::max(1,len(p.samples)//200)].shape)
                              for p in patches])
    half_width = MAX_OFFSET_M + .10
    rays = np.ascontiguousarray(np.concatenate((points - half_width*normals, normals), axis=1), dtype=np.float32)
    hits = surface.scene.list_intersections(rays, nthreads=2)
    idx, t = hits["ray_ids"].numpy().astype(np.int64), hits["t_hit"].numpy()
    n = surface.normals[hits["primitive_ids"].numpy().astype(np.int64)]
    inside = (t <= 2*half_width) & (np.abs((normals[idx] * n).sum(1)) >= np.cos(np.radians(20)))
    minimum = np.full(len(points), np.inf)
    maximum = np.full(len(points), -np.inf)
    np.minimum.at(minimum, idx[inside], t[inside])
    np.maximum.at(maximum, idx[inside], t[inside])
    return (maximum - minimum) > max(2*voxel, .12)


def _occlusion(surface, obs):
    """Fraction of observed rays newly obstructed, and fraction left without any hit."""
    total = bad = missing = 0
    for view in range(geo.VIEWS):
        ys, xs = np.nonzero(obs.depth[view, ::5, ::5] > 0)
        if not len(xs):
            continue
        ys, xs = ys * 5, xs * 5
        origin, dirs = _rays(obs.cameras, view, ys, xs)
        z, _ = surface.cast(origin, dirs)
        bad += np.count_nonzero(z < obs.depth[view, ys, xs] - max(.18, 2*obs.cameras.voxel_size))
        missing += np.count_nonzero(~np.isfinite(z))
        total += len(xs)
    return float(bad/max(1,total)), float(missing/max(1,total))


def calibrated_mesh(obs, depth, raw_mesh, *, reconstruct=None):
    """Correct unique, locally supported planes, re-fuse and accept only with observed evidence."""
    vertices, faces = raw_mesh
    rig = obs.cameras
    depth = np.asarray(depth, dtype=np.float32)
    if depth.shape != obs.depth.shape or not np.isfinite(depth).all():
        raise ValueError("Calibration expects the finite 17-frame metric camera-z clip")
    report = {"accepted": False, "supported_patches": 0}
    def fallback(reason):
        report["reason"] = reason
        return vertices, faces, report
    if not len(faces) or not len(obs.faces):
        return fallback("no predicted or locally observed triangles")
    surface = Surface(vertices - rig.origin, faces)
    planes = _planes(obs.vertices - rig.origin, obs.faces)
    labels, patches = _assign(planes, surface)
    report.update(observed_patches=len(planes), supported_patches=len(patches),
                  offsets_m=[p.offset for p in patches], ambiguous_faces=int((labels == -2).sum()))
    if not patches or not (labels >= 0).any():
        return fallback("no unique bounded planar offset")
    corrected = _shift_depth(depth, rig, surface, labels, patches)
    changed = int(np.count_nonzero(corrected[:geo.VIEWS] != depth[:geo.VIEWS]))
    seams = _new_seams(depth[:geo.VIEWS], corrected[:geo.VIEWS], rig.voxel_size)
    report.update(changed_pixels=changed, new_depth_jump_edges=seams)
    if changed == 0:
        return fallback("no eligible pixels")
    if seams:
        return fallback("new internal depth seam")
    try:
        new_v, new_f = (reconstruct or geo.fuse_tsdf)(corrected, rig)
    except ValueError as exc:
        if str(exc) != "No TSDF zero crossing with sufficient observation":
            raise
        return fallback("corrected TSDF has no surface")
    candidate = Surface(new_v - rig.origin, new_f)
    points = obs.points - rig.origin
    def evidence(mesh):
        nearest, _ = mesh.near(points)
        d = np.linalg.norm(points - nearest, axis=1)
        occluded, missing = _occlusion(mesh, obs)
        return {"mean_m": float(d.mean()), "p95_m": float(np.quantile(d, .95)),
                "occluded_fraction": occluded, "missing_fraction": missing}
    before, after = evidence(surface), evidence(candidate)
    new_double = int(np.sum(_double_hits(candidate, patches, rig.voxel_size)
                            & ~_double_hits(surface, patches, rig.voxel_size)))
    report.update(before=before, after=after, new_parallel_double_hit_rays=new_double)
    guards = {
        "mean residual did not improve": after["mean_m"] > before["mean_m"] - .0005,
        "observed-point P95 increased": after["p95_m"] > before["p95_m"] + .01,
        "observed rays newly occluded": after["occluded_fraction"] > before["occluded_fraction"] + .002,
        "observed-ray coverage decreased": after["missing_fraction"] > before["missing_fraction"] + .002,
        "new parallel double layer": new_double > 0,
    }
    failures = [reason for reason, failed in guards.items() if failed]
    if failures:
        return fallback(", ".join(failures))
    report.update(accepted=True, reason="observed mean residual improved and geometric guards passed")
    return new_v, new_f, report
