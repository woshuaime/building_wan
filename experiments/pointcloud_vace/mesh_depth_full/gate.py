"""Pre-training three-building metric meshing gate, with a real Wan VAE round trip."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from experiments.pointcloud_vace.mesh_depth_full import geometry as geo
from experiments.pointcloud_vace.mesh_depth_full.run_data import (
    checked_codec, decode_metric, encode_metric, file_sha, load_json, plan_codec, reconstruct_metric)

IDS = (358, 3538, 1796)
SAMPLES = 32768
TOLERANCE_M = .5
COVERAGE = .90
MAX_FALSE_WALL = .05
ANGLE = np.cos(np.radians(25.))
WALL_Z = np.sin(np.radians(20.))
ROOF_Z = np.sin(np.radians(35.))
RULES = {
    "views": "16 distinct calibrated cameras; frame 17 repeats frame 1 only for the VAE.",
    "domain": "GT surface area seen by >=1 camera, incidence cos>=0.15; no floor/hidden geometry credit.",
    "wall": "Vertical if |unit normal z|<=sin(20deg). Connected coplanar GT triangles within 2deg group together.",
    "major_wall": "Visible area >=max(1 square metre,5% of all visible GT wall area). At least one required.",
    "correspondence": "Nearest point on the predicted surface of the same class; unoriented normal agreement within 25deg. Distances in metres; world alignment frozen.",
    "signed_offset": "Median displacement along each GT wall normal oriented toward its best visible observing camera. Absolute median strictly <0.50m on every major wall; both signs reported.",
    "coverage": "For each major wall and aggregate visible roof (|normal z|>=sin(35deg)), >=90% of visible area matched at strict distance <0.50m. Roof required.",
    "false_wall": "Among all predicted vertical area, including hidden surfaces, fraction at distance >=0.50m from any GT vertical triangle <=5%. Report total and estimated false area.",
    "sampling": "32768 deterministic area-weighted Sobol samples per surface, seed 20261130. Every near/far, camera, voxel length is set by observed points only.",
}


def atomic_json(path, record):
    path = Path(path)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def triangles(vertices, faces):
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    mag = np.linalg.norm(cross, axis=1)
    return tri, cross / np.maximum(mag[:, None], 1e-12), .5 * mag


def sample_surface(tri, areas):
    total = areas.sum()
    if total <= 0:
        raise ValueError("Surface area must be positive")
    uvw = qmc.Sobol(d=3, scramble=True, seed=20261130).random_base2(int(np.log2(SAMPLES)))
    idx = np.minimum(np.searchsorted(np.cumsum(areas), uvw[:, 0] * total, side="right"), len(tri) - 1)
    a = np.sqrt(uvw[:, 1])
    xyz = ((1 - a)[:, None] * tri[idx, 0] + (a * (1 - uvw[:, 2]))[:, None] * tri[idx, 1]
           + (a * uvw[:, 2])[:, None] * tri[idx, 2])
    return xyz, idx, float(total / SAMPLES)


def class_closest(vertices, faces, face_mask, xyz):
    """Metric BVH includes only triangles in the destination class. Coordinates are local."""
    import open3d as o3d
    keep = np.flatnonzero(face_mask)
    if not len(keep):
        return np.full_like(xyz, np.inf), np.zeros_like(xyz)
    if not len(xyz):
        return np.empty((0, 3)), np.empty((0, 3))
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices, dtype=np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(faces[keep], dtype=np.uint32)))
    out = scene.compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(xyz, dtype=np.float32)), nthreads=2)
    return out["points"].numpy().astype(np.float64), out["primitive_normals"].numpy().astype(np.float64)


def visibility(xyz, normal, depth, rig):
    """Report both visibility and the strongest incident camera direction for signed errors."""
    score = np.zeros(len(xyz))
    sign = np.ones(len(xyz))
    tolerance = max(.05, 1.25 * rig.voxel_size)
    for d, e in zip(depth[:geo.VIEWS], rig.local_extrinsics):
        xy, z = geo.project(xyz, e, rig)
        uv = np.rint(xy).astype(np.int64)
        inside = ((uv >= 0) & (uv < rig.size)).all(axis=1) & (z >= rig.near) & (z <= rig.far)
        ix = np.flatnonzero(inside)
        x, y = uv[ix].T
        eye = -e[:3, :3].T @ e[:3, 3]
        rays = eye - xyz[ix]
        cosine = np.sum(normal[ix] * rays, axis=1) / np.linalg.norm(rays, axis=1)
        selected = ((d[y, x] > 0) & (np.abs(z[ix] - d[y, x]) <= tolerance)
                    & (np.abs(cosine) >= .15) & (np.abs(cosine) > score[ix]))
        score[ix[selected]] = np.abs(cosine[selected])
        sign[ix[selected]] = np.sign(cosine[selected])
    return score > 0, sign


def wall_groups(vertices, faces, normals, wall):
    selected = np.flatnonzero(wall)
    edges = {}
    rows, cols = [], []
    for face_id in selected:
        face = faces[face_id]
        for a, b in zip(face, np.roll(face, -1)):
            key = tuple(sorted((int(a), int(b))))
            for other in edges.get(key, []):
                if abs(normals[face_id] @ normals[other]) >= np.cos(np.radians(2.)):
                    rows.append(face_id)
                    cols.append(other)
            edges.setdefault(key, []).append(face_id)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(faces), len(faces)))
    _, ids = connected_components(graph, directed=False)
    return np.where(wall, ids, -1)


def assess_surface(gt, prediction, rig, gt_depth):
    gv, gf = gt
    pv, pf = prediction
    gv, pv = gv - rig.origin, pv - rig.origin
    gt_tri, gn, ga = triangles(gv, gf)
    pr_tri, pn, pa = triangles(pv, pf)
    gpos, gface, gw = sample_surface(gt_tri, ga)
    ppos, pface, pw = sample_surface(pr_tri, pa)
    visible, facing = visibility(gpos, gn[gface], gt_depth, rig)
    gwall, pwall = np.abs(gn[:, 2]) <= WALL_Z, np.abs(pn[:, 2]) <= WALL_Z
    groof, proof = np.abs(gn[:, 2]) >= ROOF_Z, np.abs(pn[:, 2]) >= ROOF_Z
    w_idx, r_idx = np.flatnonzero(visible & gwall[gface]), np.flatnonzero(visible & groof[gface])
    groups = wall_groups(gv, gf, gn, gwall)[gface[w_idx]]
    nearest, normals = class_closest(pv, pf, pwall, gpos[w_idx])
    wall_displacement = nearest - gpos[w_idx]
    aligned = np.abs((gn[gface[w_idx]] * normals).sum(axis=1)) >= ANGLE
    wall_distance = np.linalg.norm(wall_displacement, axis=1)
    major_area = max(1., .05 * len(w_idx) * gw)
    walls = []
    for gid in np.unique(groups):
        mask = groups == gid
        if mask.sum() * gw < major_area:
            continue
        targets = w_idx[mask]
        coverage = float(np.mean(aligned[mask] & (wall_distance[mask] < TOLERANCE_M)))
        valid = aligned[mask]
        signed = None
        if valid.any():
            signed = float(np.median(np.sum(wall_displacement[mask][valid] * gn[gface[targets[valid]]],
                                            axis=1) * facing[targets[valid]]))
        walls.append(dict(group=int(gid), visible_area_m2=float(mask.sum() * gw), coverage=coverage,
                          median_signed_offset_m=signed, matched_normal_samples=int(valid.sum()),
                          passed=signed is not None and abs(signed) < TOLERANCE_M and coverage >= COVERAGE))
    roof_points, roof_n = class_closest(pv, pf, proof, gpos[r_idx])
    roof_aligned = np.abs((gn[gface[r_idx]] * roof_n).sum(axis=1)) >= ANGLE
    roof_coverage = float(np.mean(roof_aligned & (np.linalg.norm(roof_points - gpos[r_idx], axis=1) < TOLERANCE_M))) if len(r_idx) else 0.
    pwalls = ppos[pwall[pface]]
    wall_gt, _ = class_closest(gv, gf, gwall, pwalls)
    false_count = int(np.sum(np.linalg.norm(pwalls - wall_gt, axis=1) >= TOLERANCE_M))
    false_fraction = false_count / len(pwalls) if len(pwalls) else 1.
    return dict(passed=bool(walls) and all(w["passed"] for w in walls) and roof_coverage >= COVERAGE
                and false_fraction <= MAX_FALSE_WALL, majors=walls, major_threshold_m2=major_area,
                visible_wall_area_m2=len(w_idx) * gw, visible_roof_area_m2=len(r_idx) * gw,
                roof_coverage=roof_coverage, roof_passed=roof_coverage >= COVERAGE,
                false_wall_area_m2=false_count * pw, all_predicted_wall_area_m2=len(pwalls) * pw,
                false_wall_fraction=false_fraction, false_wall_passed=false_fraction <= MAX_FALSE_WALL,
                mesh_vertices=len(pv), mesh_triangles=len(pf))


def reconstruction(depth, rig, gt, gt_depth, path, codec="native"):
    try:
        vertices, faces = reconstruct_metric(codec, depth, rig)
    except geo.EmptyReconstruction as exc:
        return dict(passed=False, obj=None, mesh_vertices=0, mesh_triangles=0, error=str(exc))
    geo.write_obj(path, vertices, faces)
    stats = assess_surface(gt, (vertices, faces), rig, gt_depth)
    return dict(obj=str(path), **stats)


def now():
    return datetime.now(timezone.utc).astimezone().isoformat()


def run(data_root, output, device, codec="native", plan_sha=None):
    from experiments.pointcloud_vace.mesh_depth_full.network import load_vae
    checked_codec(codec)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists() or (output / "first_vae.json").exists():
        raise FileExistsError(f"Gate output already has a run record: {output}")
    result = dict(passed=False, status="running", started=now(), pid=os.getpid(), ids=list(IDS),
                  rules=RULES, buildings={}, geometry_codec=codec, plan_sha256=plan_sha)
    result_path = output / "result.json"
    atomic_json(result_path, result)
    vae = None
    try:
        for building in IDS:
            row = result["buildings"][str(building)] = {}
            candidates = [p for ext in ("ply", "xyz") if (p := data_root / "pointcloud" / f"{building}.{ext}").is_file()]
            if len(candidates) != 1:
                raise ValueError(f"Expected one raw observation for {building}: {candidates}")
            obs = geo.prepare_observation(candidates[0])
            gt = geo.read_mesh(data_root / "mesh" / f"{building}.obj")
            rig = obs.cameras
            folder = output / str(building)
            geo.write_obj(folder / "observed_local.obj", obs.vertices, obs.faces)
            row["calibration"] = dict(origin_world_m=rig.origin.tolist(), intrinsic=rig.K.tolist(),
                                      world_to_camera=rig.extrinsics.tolist(), near_m=rig.near, far_m=rig.far,
                                      voxel_m=rig.voxel_size, truncation_m=4 * rig.voxel_size,
                                      input_points=len(obs.points), input_triangles=len(obs.faces))
            gt_depth = geo.render_mesh(*gt, rig)
            row["direct"] = reconstruction(gt_depth, rig, gt, gt_depth, folder / "gt_direct.obj")
            atomic_json(result_path, result)
            if vae is None:
                vae = load_vae(device=device)
            latent = encode_metric(codec, vae, gt_depth, rig)
            if building == IDS[0]:
                atomic_json(output / "first_vae.json", dict(pid=os.getpid(), building_id=building, device=device,
                            time=now(), stage="actual_gt_encode_completed", geometry_codec=codec, plan_sha256=plan_sha,
                            input_shape=[*gt_depth.shape, 3] if codec == "native" else list(gt_depth.shape),
                            input_domain="native_THWC" if codec == "native" else "metric_camera_z_THW",
                            latent_shape=list(latent.shape), latent_dtype=str(latent.dtype)))
            metric = decode_metric(codec, vae, latent, rig)
            row["vae"] = reconstruction(metric, rig, gt, gt_depth, folder / "gt_vae.obj", codec)
            row["passed"] = bool(row["direct"]["passed"] and row["vae"]["passed"])
            atomic_json(result_path, result)
        result["passed"] = all(result["buildings"][str(i)]["passed"] for i in IDS)
        result["status"] = "passed" if result["passed"] else "failed_threshold"
        return result["passed"]
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["finished"] = now()
        atomic_json(result_path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/pointcloud_vace/sample-data-organized")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--run", type=Path, help="Use the geometry codec frozen in this run's plan.")
    args = parser.parse_args()
    codec_name, signature = "native", None
    if args.run is not None:
        if args.output.resolve() != (args.run / "gate").resolve():
            parser.error("Gate output must belong to the specified run")
        plan_path = args.run / "plan.json"
        codec_name, signature = plan_codec(load_json(plan_path)), file_sha(plan_path)
    sys.exit(0 if run(args.data_root, args.output, args.device, codec_name, signature) else 1)
