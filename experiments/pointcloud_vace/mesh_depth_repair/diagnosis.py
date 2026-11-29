"""Fixed three-building diagnosis of geometry versus silhouette in the frozen Wan VAE."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

from experiments.pointcloud_vace.mesh_depth_full import gate, geometry as geo

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/pointcloud_vace/sample-data-organized"
DEFAULT = ROOT / "outputs/pointcloud_vace/mesh_depth_repair/diagnosis_20261130_023223"


def scene(i):
    if i not in gate.IDS:
        raise ValueError(f"Not in the fixed three-building diagnostic: {i}")
    raw = geo.read_points(DATA / "pointcloud" / f"{i}.ply")
    return geo.make_cameras(raw), geo.read_mesh(DATA / "mesh" / f"{i}.obj")


def atomic_array(path, array):
    pending = path.with_suffix(".partial")
    with pending.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    pending.replace(path)


def capture(output):
    from experiments.pointcloud_vace.mesh_depth_full import network
    from experiments.pointcloud_vace.mesh_depth_full.supervisor import exclusive

    output.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    with exclusive(output):
        if any((output / str(i) / "decoded.npy").exists() for i in gate.IDS):
            raise FileExistsError("Retained decoded arrays already exist")
        state = dict(pid=os.getpid(), started=gate.now(), ids=list(gate.IDS), buildings={}, status="running")
        gate.atomic_json(output / "capture.json", state)
        try:
            vae = network.load_vae("cuda")
            for i in (1796, 358, 3538):
                start = time.monotonic()
                rig, gt = scene(i)
                folder = output / str(i)
                folder.mkdir(exist_ok=True)
                depth = geo.render_mesh(*gt, rig)
                atomic_array(folder / "gt_depth.npy", depth)
                record = dict(origin=rig.origin.tolist(), K=rig.K.tolist(),
                              local_extrinsics=rig.local_extrinsics.tolist(), near=rig.near,
                              far=rig.far, voxel_size=rig.voxel_size, size=rig.size)
                gate.atomic_json(folder / "camera.json", record)
                clip = geo.encode_depth(depth, rig)
                latent = network.encode_clip(vae, clip)
                decoded = network.decode_clip(vae, latent).numpy()
                atomic_array(folder / "decoded.npy", decoded)
                state["buildings"][str(i)] = dict(elapsed_s=time.monotonic()-start,
                    raw_shape=list(decoded.shape), raw_dtype=str(decoded.dtype), gt_metric_dtype=str(depth.dtype),
                    latent_shape=list(latent.shape), latent_dtype=str(latent.dtype))
                gate.atomic_json(output / "capture.json", state)
                print(f"Retained original Wan VAE raw arrays for {i}", flush=True)
            state["status"] = "complete"
        except Exception as exc:
            state.update(status="error", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            state.update(finished=gate.now(), elapsed_s=time.monotonic()-begin)
            gate.atomic_json(output / "capture.json", state)


def decoded_depth(decoded, rig):
    return rig.near + (decoded[..., 0] + decoded[..., 1]) * (.5 * (rig.far - rig.near))


def interventions(gt, decoded, rig):
    """True depth is undefined outside GT foreground. Two explicit counterfactual policies."""
    true_mask = gt > 0
    vae_mask = decoded[..., 2] >= .5
    predicted = decoded_depth(decoded, rig)
    yield "gt_d_gt_a", gt
    yield "vae_d_gt_a", np.where(true_mask, predicted, 0).astype(np.float32)
    yield "gt_d_vae_a_intersection", np.where(vae_mask & true_mask, gt, 0).astype(np.float32)
    extrapolated = np.where(vae_mask & true_mask, gt, 0).astype(np.float32)
    for i, (g, gm, vm) in enumerate(zip(gt, true_mask, vae_mask)):
        if not gm.any():
            continue
        dist, inds = distance_transform_edt(~gm, return_indices=True)
        eligible = vm & ~gm & (dist <= 5)
        y, x = inds[:, eligible]
        extrapolated[i][eligible] = g[y, x]
    yield "gt_d_vae_a_nearest_5px", extrapolated
    yield "vae_d_vae_a", np.where(vae_mask, predicted, 0).astype(np.float32)


def depth_stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return dict(n=0, signed_mean_m=None, mae_m=None, p95_abs_m=None)
    absolute = np.abs(values)
    return dict(n=int(values.size), signed_mean_m=float(np.mean(values)),
                mae_m=float(np.mean(absolute)), p95_abs_m=float(np.quantile(absolute, .95)))


def pool_images(rows):
    tp, fp, fn = (sum(row[key] for row in rows) for key in ("tp", "fp", "fn"))
    result = dict(views=len(rows), tp=tp, fp=fp, fn=fn, iou=tp / max(tp + fp + fn, 1))
    for name in ("intersection", "silhouette_edge", "internal_jump", "edge_union", "interior"):
        group = [row[name] for row in rows if row[name]["n"]]
        n = sum(r["n"] for r in group)
        result[name] = dict(n=n, mae_m=sum(r["mae_m"]*r["n"] for r in group)/n if n else None,
                            signed_mean_m=sum(r["signed_mean_m"]*r["n"] for r in group)/n if n else None)
    return result


def edge_bands(depth):
    visible = depth > 0
    silhouette = visible & (distance_transform_edt(np.pad(visible, 1))[1:-1, 1:-1] <= 3)
    jump = np.zeros_like(visible)
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        discontinuity = visible[a] & visible[b] & (np.abs(depth[a] - depth[b]) >= .25)
        jump[a] |= discontinuity
        jump[b] |= discontinuity
    jump_band = visible & (distance_transform_edt(~jump) <= 3) if jump.any() else jump
    return silhouette, jump_band


def image_metrics(gt, decoded, rig):
    vae = decoded_depth(decoded, rig)
    rows = []
    for i, (depth, vd, alpha) in enumerate(zip(gt, vae, decoded[..., 2])):
        gm, vm = depth > 0, alpha >= .5
        tp, fp, fn = gm & vm, ~gm & vm, gm & ~vm
        err = vd - depth
        sil, jump = edge_bands(depth)
        phase = "initial" if i == 0 else str((i - 1) % 4 + 1)
        distance_outside = distance_transform_edt(~gm)[fp] if gm.any() else np.full(int(fp.sum()), np.inf)
        row = dict(frame=i, azimuth_deg=(i % 16) * 22.5, causal_position=phase,
                   repeated_view=i == 16, tp=int(tp.sum()), fp=int(fp.sum()), fn=int(fn.sum()),
                   foreground_gt=int(gm.sum()), foreground_vae=int(vm.sum()),
                   iou=float(tp.sum()/max(int((gm|vm).sum()),1)),
                   alpha_fp_within_5px=int(np.sum(distance_outside <= 5)),
                   alpha_fp_beyond_5px=int(np.sum(distance_outside > 5)))
        for name, area in (("intersection", tp), ("silhouette_edge", tp & sil),
                           ("internal_jump", tp & jump), ("edge_union", tp & (sil | jump)),
                           ("interior", tp & ~(sil | jump))):
            row[name] = depth_stats(err[area])
        rows.append(row)
    unique = rows[:16]
    groups = {phase: pool_images([r for r in unique if r["causal_position"] == phase])
              for phase in ("initial", "1", "2", "3", "4")}
    a, b = decoded[0, ..., 2] >= .5, decoded[-1, ..., 2] >= .5
    both = a & b
    return dict(views=rows, unique16=pool_images(unique), causal_position_unique_views=groups,
                loop=dict(identical_GT=bool(np.array_equal(gt[0], gt[-1])),
                          VAE_alpha_iou=float(both.sum()/max((a|b).sum(), 1)),
                          VAE_last_minus_first_depth_m=depth_stats((vae[-1] - vae[0])[both])))


def classification(distance, aligned, any_distance, nearest_is_wall):
    near = distance < gate.TOLERANCE_M
    n = len(distance)
    bins = {
        "near_and_aligned": near & aligned,
        "near_wrong_normal": near & ~aligned,
        "far_aligned": ~near & aligned,
        "far_wrong_normal": ~near & ~aligned,
        "near_any_surface": any_distance < gate.TOLERANCE_M,
        "nearest_any_surface_is_vertical": nearest_is_wall,
    }
    return {key: int(mask.sum()) / n for key, mask in bins.items()}


def wall_details(gt, pred, rig, gt_depth, decoded):
    gv, gf = gt
    pv, pf = pred
    gv, pv = gv - rig.origin, pv - rig.origin
    tri, normal, area = gate.triangles(gv, gf)
    _, pn, _ = gate.triangles(pv, pf)
    pts, fi, unit_area = gate.sample_surface(tri, area)
    vis, facing = gate.visibility(pts, normal[fi], gt_depth, rig)
    walls = np.abs(normal[:, 2]) <= gate.WALL_Z
    keep = np.flatnonzero(vis & walls[fi])
    group = gate.wall_groups(gv, gf, normal, walls)[fi[keep]]
    p, sn = pts[keep], normal[fi[keep]]
    dst, dn = gate.class_closest(pv, pf, np.abs(pn[:, 2]) <= gate.WALL_Z, p)
    all_dst, all_normal = gate.class_closest(pv, pf, np.ones(len(pf), dtype=bool), p)
    d = np.linalg.norm(dst - p, axis=1)
    align = np.abs((dn * sn).sum(axis=1)) >= gate.ANGLE
    any_d = np.linalg.norm(all_dst - p, axis=1)
    nearest_wall = np.abs(all_normal[:, 2]) <= gate.WALL_Z
    minimum = max(1., .05*len(keep)*unit_area)
    decoded_z = decoded_depth(decoded, rig)
    result = []
    for gid in np.unique(group):
        take = group == gid
        if take.sum()*unit_area < minimum:
            continue
        xyz = p[take]
        # Facing may flip for a double-sided wall. Record the majority true visible normal direction.
        oriented = np.mean(sn[take] * facing[keep[take], None], axis=0)
        oriented /= max(np.linalg.norm(oriented), 1e-12)
        details = []
        for j, e in enumerate(rig.local_extrinsics[:16]):
            xy, z = geo.project(xyz, e, rig)
            uv = np.rint(xy).astype(np.int64)
            inside = (uv >= 0).all(axis=1) & (uv < rig.size).all(axis=1)
            ix = np.flatnonzero(inside)
            u, v = uv[ix].T
            eye = -e[:3,:3].T @ e[:3,3]
            rays = eye - xyz[ix]
            normal_cosine = (rays @ oriented) / np.linalg.norm(rays, axis=1)
            viewed = ((np.abs(z[ix] - gt_depth[j, v, u]) <= max(.05, 1.25*rig.voxel_size)) &
                      (gt_depth[j, v, u] > 0) & (np.abs(normal_cosine) >= .15))
            u, v = u[viewed], v[viewed]
            if not len(v):
                continue
            alpha = decoded[j, v, u, 2] >= .5
            truth = gt_depth[j, v, u]
            details.append(dict(frame=j, azimuth_deg=j*22.5, visible_samples=len(v),
                           mean_incidence_cosine=float(np.mean(np.abs(normal_cosine[viewed]))),
                           kept_fraction=float(alpha.mean()),
                           depth_intersection=depth_stats((decoded_z[j, v, u]-truth)[alpha])))
        frac = classification(d[take],align[take],any_d[take],nearest_wall[take])
        result.append(dict(group=int(gid), visible_area_m2=float(take.sum()*unit_area),
            visible_samples=int(take.sum()), world_center_m=(xyz.mean(axis=0)+rig.origin).tolist(),
            visible_world_min_m=(xyz.min(axis=0)+rig.origin).tolist(),
            visible_world_max_m=(xyz.max(axis=0)+rig.origin).tolist(), normal_xyz=oriented.tolist(),
            normal_azimuth_from_plus_X_deg=float(np.degrees(np.arctan2(oriented[1],oriented[0]))%360),
            same_class_distance=depth_stats(d[take]), fraction=frac, observed_in_views=details))
    return result


def analyze(output):
    begin = time.monotonic()
    doc = dict(ids=list(gate.IDS), started=gate.now(), original_gate_rules=gate.RULES, buildings={},
        definitions={"depth":"Continuous metric camera-Z in m; D is the mean of the two decoded depth channels on the common near/far interval.",
        "foreground":"GT positive metric z, VAE alpha>=0.5. Mixed VAE D/GT A uses D at all valid GT pixels regardless of VAE alpha.",
        "alpha_counterfactual":"GT D undefined at false-positive VAE foreground. Intersection leaves them invalid. Sensitivity arm copies depth of nearest GT foreground pixel in the same view if its centre is within five pixels; other false pixels remain invalid. Extrapolations are hypothetical, not measured truth.",
        "bands":"GT foreground within 3 pixels of silhouette edge or within 3px of an internal four-neighbour >=0.25m z discontinuity. Errors on GT and VAE foreground intersection only, in metres.",
        "phase":"Frame 0 is causal singleton, 1..16 position 1..4 in four-frame VAE groups; phase summaries exclude duplicate frame 16; view/time confounded by single orbit.",
        "surface":"All four cells (plus masking sensitivity) apply the unmodified original three-building gate. Detailed wall bins use its same GT area sequence, same class nearest surface, <0.50m and unoriented <=25deg."})
    for i in (1796,358,3538):
        rig, gt = scene(i)
        folder = output / str(i)
        depth = np.load(folder / "gt_depth.npy", mmap_mode="r")
        decoded = np.load(folder / "decoded.npy", mmap_mode="r")
        row = dict(image=image_metrics(depth, decoded, rig), arms={})
        for key,z in interventions(depth, decoded, rig):
            mesh = geo.fuse_tsdf(z, rig)
            score = gate.assess_surface(gt, mesh, rig, depth)
            walls = wall_details(gt, mesh, rig, depth, decoded)
            for wall in walls:
                reference = next(x for x in score["majors"] if x["group"]==wall["group"])
                if abs(reference["coverage"]-wall["fraction"]["near_and_aligned"]) > 1e-10:
                    raise ValueError("Detailed wall decomposition disagrees with frozen gate")
            row["arms"][key] = dict(gate=score, wall_details=walls)
        gate.atomic_json(folder / "diagnosis.json", row)
        doc["buildings"][str(i)] = {k: dict(passed=a["gate"]["passed"],
            min_wall_coverage=min(w["coverage"] for w in a["gate"]["majors"]),
            worst_group=min(a["gate"]["majors"], key=lambda w:w["coverage"])["group"],
            roof_coverage=a["gate"]["roof_coverage"], false_wall_fraction=a["gate"]["false_wall_fraction"])
            for k,a in row["arms"].items()}
        print(f"CPU interventions complete for {i}", flush=True)
    doc.update(finished=gate.now(), elapsed_cpu_analysis_s=time.monotonic()-begin, status="complete")
    gate.atomic_json(output / "diagnosis.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["capture","analyze"])
    parser.add_argument("--output",type=Path,default=DEFAULT)
    opts=parser.parse_args()
    (capture if opts.stage=="capture" else analyze)(opts.output)
