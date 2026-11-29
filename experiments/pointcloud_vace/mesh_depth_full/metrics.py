"""CPU area-weighted surface metrics in a shared, metre-based, Z-up frame."""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

if __package__:
    from .protocol import load_protocol
else:
    from protocol import load_protocol


@lru_cache(maxsize=1)
def _protocol():
    return load_protocol()


GATE_METRICS = (
    "raw_to_pred_p95_m", "low_support_wall_recall_030", "pred_precision_030",
    "parallel_false_wall_ratio",
)
SCORES = GATE_METRICS + (
    "gt_to_pred_mean_m", "pred_to_gt_mean_m", "symmetric_surface_distance_m",
    "parallel_false_wall_area_m2", "parallel_false_wall_fraction_total",
)


def read_obj_m(path):
    """Read double-precision OBJ vertices without applying world-coordinate rounding."""
    vertices, faces = [], []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            words = line.partition("#")[0].split()
            if not words:
                continue
            if words[0] == "v":
                vertices.append([float(v) for v in words[1:4]])
            elif words[0] == "f":
                indices = [int(i.split("/", 1)[0]) for i in words[1:]]
                if len(indices) != 3:
                    raise ValueError(f"Expected triangulated original mesh: {path}")
                faces.append([j - 1 if j > 0 else len(vertices) + j for j in indices])
    return np.asarray(vertices, dtype=np.float64).reshape(-1, 3), np.asarray(faces, dtype=np.int64).reshape(-1, 3)


def read_raw_xyz_m(path):
    """Original APC2Mesh PLY files are ASCII. Preserve encoded coordinate decimals."""
    with Path(path).open(encoding="ascii") as stream:
        count, properties, section = None, [], None
        for line in stream:
            fields = line.split()
            if fields[:1] == ["format"] and fields[1] != "ascii":
                raise ValueError(f"Expected source ASCII PLY: {path}")
            if fields[:1] == ["element"]:
                section = fields[1]
                if section == "vertex":
                    count = int(fields[2])
            if fields[:1] == ["property"] and section == "vertex":
                properties.append(fields[-1])
            if fields == ["end_header"]:
                break
        if not count:
            raise ValueError(f"Missing observed vertices: {path}")
        return np.loadtxt(stream, dtype=np.float64, max_rows=count,
                          usecols=[properties.index(k) for k in ("x", "y", "z")], ndmin=2)


def _mesh(vertices, faces, origin):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError("missing vertices")
    if not np.isfinite(vertices).all():
        raise ValueError("nonfinite vertices")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("missing triangular faces")
    if faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("invalid vertex index")
    vertices = vertices - origin
    edges = vertices[faces[:, 1:]] - vertices[faces[:, :1]]
    cross = np.cross(edges[:, 0], edges[:, 1])
    magnitude = np.linalg.norm(cross, axis=1)
    keep = magnitude > 1e-12
    if not keep.any():
        raise ValueError("entire mesh has degenerate faces")
    return vertices, np.asarray(faces[keep], np.uint32), magnitude[keep] * 0.5, cross[keep] / magnitude[keep, None]


def _samples(mesh, seed, n):
    vertices, faces, areas, normals = mesh
    if n <= 0 or n & (n - 1):
        raise ValueError("Sobol sample count must be a positive power of two")
    u = qmc.Sobol(3, scramble=True, seed=seed).random_base2(n.bit_length()-1)
    cdf = np.cumsum(areas)
    index = np.searchsorted(cdf, u[:, 0] * cdf[-1], side="right").clip(max=len(areas)-1)
    tris = vertices[faces[index]]
    radius = np.sqrt(u[:, 1])
    pts = (tris[:, 0] * (1-radius)[:, None] +
           tris[:, 1] * (radius*(1-u[:, 2]))[:, None] + tris[:, 2] * (radius*u[:, 2])[:, None])
    return pts, normals[index]


class _Surface:
    def __init__(self, mesh):
        import open3d as o3d
        vertices, faces, _, _ = mesh
        self.vertices, self.faces = vertices, faces
        self.o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=2)
        self.scene.add_triangles(
            o3d.core.Tensor(np.ascontiguousarray(vertices, dtype=np.float32)),
            o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32)),
        )

    def closest(self, points):
        query = self.o3d.core.Tensor(np.ascontiguousarray(points, dtype=np.float32))
        hit = self.scene.compute_closest_points(query, nthreads=2)
        indices = hit["primitive_ids"].numpy()
        # The BVH identifies the closest face in local metres. Reproject in double:
        # rounding a float32 closest point can flip all exact 30 cm boundary cases.
        tri = self.vertices[self.faces[indices]]
        starts = tri
        edges = np.roll(tri, -1, axis=1) - starts
        rel = points[:, None] - starts
        t = np.einsum("nij,nij->ni", rel, edges) / np.einsum("nij,nij->ni", edges, edges)
        on_edges = starts + np.clip(t, 0., 1.)[:, :, None] * edges
        edge_distance2 = np.sum((points[:, None]-on_edges)**2, axis=2)
        xyz = on_edges[np.arange(len(points)), np.argmin(edge_distance2, axis=1)]
        normal = np.cross(edges[:, 0], -edges[:, 2])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        projection = points - np.einsum("ni,ni->n", rel[:, 0], normal)[:, None] * normal
        side = np.einsum("nij,nj->ni", np.cross(edges, projection[:, None] - starts), normal)
        inside = np.all(side >= 0, axis=1)
        xyz[inside] = projection[inside]
        return np.linalg.norm(points - xyz, axis=1), xyz, indices


def _seed(building_id, salt):
    encoded = f"{salt}|{int(building_id)}".encode("ascii")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")


def evaluate_building(building_id, raw_points, gt_vertices, gt_faces, pred_vertices, pred_faces):
    """Evaluate one building, including explicit failed meshes. Do not supply independently normalized arrays."""
    cfg = _protocol()["metrics"]
    n = cfg["surface_samples_per_direction"]
    seed = _seed(building_id, cfg["sampling_seed"])
    raw = np.asarray(raw_points, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3 or not len(raw) or not np.isfinite(raw).all():
        raise ValueError("raw points are missing or invalid")
    origin = raw.mean(axis=0)
    raw = raw - origin
    gt = _mesh(gt_vertices, gt_faces, origin)
    gt_area = float(gt[2].sum())
    threshold = cfg["match_distance_m"] + cfg["distance_comparison_epsilon_m"]
    tilt = cfg["max_abs_wall_normal_z"]
    gt_pts, gt_normals = _samples(gt, seed, n)
    raw_tree = cKDTree(raw)
    low = (np.abs(gt_normals[:, 2]) <= tilt) & (raw_tree.query(gt_pts, workers=1)[0] > cfg["raw_support_radius_m"])
    low_count = int(low.sum())
    meta = {
        "building_id": int(building_id), "raw_point_count": len(raw), "gt_face_count": len(gt[1]),
        "gt_area_m2": gt_area, "surface_samples": n, "low_support_wall_samples": low_count,
        "low_support_wall_area_m2": gt_area * low_count/n, "low_support_wall_eligible": bool(low_count),
        "failure_penalty_distance_m": max(1., float(np.linalg.norm(np.ptp(gt[0][np.unique(gt[1])], axis=0)))),
    }
    try:
        pred = _mesh(pred_vertices, pred_faces, origin)
    except (ValueError, TypeError, OverflowError) as err:
        penalty = meta["failure_penalty_distance_m"]
        return dict(meta, status="failed", failure_reason=str(err), pred_face_count=0, pred_area_m2=0.,
                    pred_vertical_area_m2=0., raw_to_pred_p95_m=penalty, low_support_wall_recall_030=0.,
                    pred_precision_030=0., gt_to_pred_mean_m=penalty, pred_to_gt_mean_m=penalty,
                    symmetric_surface_distance_m=penalty, parallel_false_wall_area_m2=gt_area,
                    measured_parallel_false_wall_area_m2=None, parallel_false_wall_ratio=1.,
                    parallel_false_wall_fraction_total=1.)
    pred_pts, pred_normals = _samples(pred, seed, n)
    pred_scene = _Surface(pred)
    d_gt, _, _ = pred_scene.closest(gt_pts)
    d_raw, _, _ = pred_scene.closest(raw)
    d_pred, nearest, nearest_face = _Surface(gt).closest(pred_pts)
    gt_nearest_normals = gt[3][nearest_face]
    vertical = np.abs(pred_normals[:, 2]) <= tilt
    normal_cos = np.abs(np.einsum("ij,ij->i", gt_nearest_normals, pred_normals))
    normal_projection = np.abs(np.einsum("ij,ij->i", gt_nearest_normals, pred_pts-nearest))
    false = vertical & (d_pred > threshold) & (np.abs(gt_nearest_normals[:, 2]) <= tilt)
    false &= normal_cos >= np.cos(np.deg2rad(cfg["parallel_normal_tolerance_deg"]))
    false &= normal_projection >= d_pred*np.cos(np.deg2rad(cfg["false_wall_offset_alignment_deg"]))
    area = float(pred[2].sum())
    false_area = area * float(false.mean())
    return dict(meta, status="ok", failure_reason=None, pred_face_count=len(pred[1]), pred_area_m2=area,
                pred_vertical_area_m2=area*float(vertical.mean()), raw_to_pred_p95_m=float(np.percentile(d_raw, 95)),
                low_support_wall_recall_030=float((d_gt[low] <= threshold).mean()) if low_count else 1.,
                pred_precision_030=float((d_pred <= threshold).mean()), gt_to_pred_mean_m=float(d_gt.mean()),
                pred_to_gt_mean_m=float(d_pred.mean()), symmetric_surface_distance_m=float((d_gt.mean()+d_pred.mean())/2),
                measured_parallel_false_wall_area_m2=false_area, parallel_false_wall_area_m2=false_area,
                parallel_false_wall_ratio=float(false.sum()/vertical.sum()) if vertical.any() else 0.,
                parallel_false_wall_fraction_total=float(false.mean()))


def _checked(rows, expected_ids):
    ids = [int(i) for i in expected_ids]
    rows = list(rows)
    mapped = {int(row["building_id"]): row for row in rows}
    if len(ids) != len(set(ids)) or len(mapped) != len(rows) or set(mapped) != set(ids) or not ids:
        raise ValueError("cohort has missing, duplicate or unexpected IDs")
    for row in rows:
        if row["status"] not in {"ok", "failed"} or not all(np.isfinite(row[k]) for k in SCORES):
            raise ValueError("invalid metric row")
    return [mapped[i] for i in ids]


def aggregate(rows, expected_ids):
    ordered = _checked(rows, expected_ids)
    eligible = [r for r in ordered if r["low_support_wall_eligible"]]
    result = {k: float(np.mean([r[k] for r in ordered])) for k in SCORES}
    result.update(n_buildings=len(ordered), n_success=sum(r["status"] == "ok" for r in ordered),
                  failed_ids=[r["building_id"] for r in ordered if r["status"] == "failed"],
                  n_low_support_eligible=len(eligible),
                  wall_recall_eligible_only=float(np.mean([r["low_support_wall_recall_030"] for r in eligible])) if eligible else None)
    return result


def _same_targets(left, right):
    for a, b in zip(left, right):
        for k in ("building_id", "raw_point_count", "gt_face_count", "gt_area_m2",
                  "low_support_wall_samples", "low_support_wall_area_m2"):
            if a[k] != b[k]:
                raise ValueError(f"paired targets differ for ID {a['building_id']}, field {k}")


def paired_probe_report(correct_rows, mismatched_rows, protocol=None):
    cfg = protocol or _protocol()
    ids = cfg["probe_ids"]
    a, b = _checked(correct_rows, ids), _checked(mismatched_rows, ids)
    _same_targets(a, b)
    def difference(x, y):
        return {k: x[k]-y[k] for k in SCORES}
    ma, mb = aggregate(a, ids), aggregate(b, ids)
    return {
        "optimizer_update": cfg["paired_probe"]["optimizer_update"],
        "correct": ma, "mismatched": mb, "correct_minus_mismatched": difference(ma, mb),
        "buildings": [{"building_id": i, "donor_id": cfg["donor_by_id"][str(i)], "correct": x, "mismatched": y,
                       "correct_minus_mismatched": difference(x, y)} for i, x, y in zip(ids, a, b)],
    }


def third_epoch_decision(epoch1_rows, epoch2_rows, protocol=None):
    cfg = protocol or _protocol()
    ids, gate = cfg["validation_ids"], cfg["third_epoch_gate"]
    try:
        a, b = _checked(epoch1_rows, ids), _checked(epoch2_rows, ids)
        _same_targets(a, b)
        previous, current = aggregate(a, ids), aggregate(b, ids)
    except (ValueError, KeyError, TypeError) as err:
        return {"allow": False, "checks": {"complete_paired_cohort": False}, "deltas": {}, "error": str(err)}
    delta = {k: current[k]-previous[k] for k in (*GATE_METRICS, "n_success")}
    eps = 1e-12
    checks = {
        "complete_paired_cohort": True,
        "wall_recall_gain": delta["low_support_wall_recall_030"] + eps >= gate["min_wall_recall_gain"],
        "raw_p95_noninferiority": delta["raw_to_pred_p95_m"] <= gate["max_raw_p95_increase_m"] + eps,
        "precision_noninferiority": delta["pred_precision_030"] + eps >= -gate["max_precision_drop"],
        "parallel_false_wall_noninferiority": delta["parallel_false_wall_ratio"] <= gate["max_false_wall_ratio_increase"] + eps,
        "mesh_success_noninferiority": delta["n_success"] >= gate["min_success_count_change"],
    }
    return {"allow": all(checks.values()), "checks": checks, "deltas": delta, "epoch1": previous, "epoch2": current}
