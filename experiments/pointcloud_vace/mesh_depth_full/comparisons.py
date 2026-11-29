"""Same-camera geometry controls on the frozen validation set, using the selected predictions."""
import argparse
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from . import baselines, geometry, metrics, network, protocol
from .evaluate import camera_record
from .run_data import (decode_metric, file_sha, load_json, mesh_path, now, plan_codec, point_path,
                       reconstruct_metric, write_json, write_world_ply)

EMPTY = (np.empty((0, 3)), np.empty((0, 3), dtype=np.int32))


def one(run, step, i, vae, signature, codec="native"):
    origin = run / "evaluation" / f"update_{step:05}" / "correct" / str(i)
    folder = run / "comparisons" / str(i)
    record = folder / "metrics.json"
    if record.is_file():
        stored = load_json(record)
        if stored["plan_sha256"] != signature or stored["update"] != step:
            raise ValueError("Unexpected comparison provenance")
        return stored["methods"]
    base = load_json(origin / "metrics.json")
    obs = geometry.prepare_observation(point_path(i))
    if load_json(origin / "camera.json") != camera_record(obs.cameras):
        raise RuntimeError("Validation camera changed while regenerating the selected depth")
    meshes, reports = {}, {}
    def reconstruct(depth, rig):
        return reconstruct_metric(codec, depth, rig)
    if base["status"] == "ok":
        raw = load_file(str(origin / "prediction.safetensors"), device="cpu")["prediction"]
        depth = decode_metric(codec, vae, raw, obs.cameras)
        pred_mesh = reconstruct(depth, obs.cameras)
        v, f, reports["V1"] = baselines.calibrated_mesh(obs, depth, pred_mesh, reconstruct=reconstruct)
        meshes["V1"] = (v, f)
    else:
        meshes["V1"] = EMPTY
        reports["V1"] = {"accepted": False, "reason": "V0 mesh unavailable"}
    geo_depth = baselines.poisson_depth(obs)
    try:
        geo_mesh = reconstruct(geo_depth, obs.cameras)
    except ValueError as e:
        if "No TSDF zero crossing" not in str(e):
            raise
        geo_mesh = EMPTY
    meshes["G0"] = geo_mesh
    if len(geo_mesh[1]):
        v, f, reports["G1"] = baselines.calibrated_mesh(obs, geo_depth, geo_mesh, reconstruct=reconstruct)
        meshes["G1"] = (v, f)
    else:
        meshes["G1"] = EMPTY
        reports["G1"] = {"accepted": False, "reason": "G0 mesh unavailable"}

    # GT is read after every condition, prediction, and calibration decision.
    gt = geometry.read_mesh(mesh_path(i))
    rows = {"V0": base}
    for label, (vertices, faces) in meshes.items():
        rows[label] = metrics.evaluate_building(i, obs.points, *gt, vertices, faces)
        if len(faces):
            write_world_ply(folder / (label + ".ply"), vertices, faces)
    write_json(record, {"update": step, "plan_sha256": signature, "methods": rows, "calibrations": reports})
    return rows


def run_all(run, step):
    selected = load_json(run / "selected_checkpoint.json")
    if selected["update"] != step:
        raise ValueError("Geometry comparisons require the validation-selected checkpoint")
    ids = protocol.load_protocol()["validation_ids"]
    sig = file_sha(run / "plan.json")
    codec = plan_codec(load_json(run / "plan.json"))
    vae = network.load_vae()
    records = []
    for i in ids:
        print(f"Frozen validation mesh controls, building {i}", flush=True)
        records.append(one(run, step, i, vae, sig, codec))
    report = {k: metrics.aggregate([r[k] for r in records], ids) for k in ("V0", "V1", "G0", "G1")}
    write_json(run / "comparisons/summary.json", {"validation_ids": ids, "update": step, "methods": report})
    write_json(run / "stages/comparisons.json", {"time": now(), "update": step, "plan_sha256": sig, "count": len(ids)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--update", type=int, required=True)
    args = parser.parse_args()
    run_all(args.run, args.update)
