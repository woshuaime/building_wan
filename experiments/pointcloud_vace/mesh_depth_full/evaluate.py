"""Fixed-cohort 3-D validation and same-noise crossed-condition probes."""
import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from . import geometry, metrics, network, protocol
from .run_data import (SEED, UPDATES, codec_prompts, decode_metric, encode_metric, file_sha, load_json,
                       mesh_path, now, observed_latent, plan_codec, reconstruct_metric,
                       point_path, save_latents, write_json, write_world_ply)


def camera_record(rig):
    return {"K": rig.K.tolist(), "world_to_camera": rig.extrinsics.tolist(),
            "origin_m": rig.origin.tolist(), "near_m": rig.near, "far_m": rig.far,
            "voxel_m": rig.voxel_size, "frames": 17, "unique_views": 16}


def condition_checks(target, supplied):
    if torch.equal(target, supplied):
        raise ValueError("Distinct identities produced identical VACE conditions")
    return float((target.float() - supplied.float()).abs().mean())


def prediction(run, directory, net, identity, donor, weight_sha, plan_sha, codec="native"):
    from safetensors import safe_open
    # Both arms render with the target rig and reconstruct in the target world frame.
    seed = SEED + int(identity)
    folder = directory / str(identity)
    record = folder / "metrics.json"
    expected = {"building_id": int(identity), "condition_id": int(donor), "seed": seed,
                "weight_sha256": weight_sha, "plan_sha256": plan_sha}
    if record.exists():
        row = load_json(record)
        if any(row[k] != v for k, v in expected.items()) or not (folder / "prediction.safetensors").is_file():
            raise ValueError(f"Prediction provenance mismatch at {record}")
        if row["status"] == "ok" and not (folder / "mesh.ply").is_file():
            raise ValueError(f"Missing successful mesh at {record}")
        return row
    obs = geometry.prepare_observation(point_path(identity))
    target_active = observed_latent(run, identity, net.vae, obs, codec)
    active, condition_delta = target_active, 0.
    if identity != donor:
        cache_root = run / "latents" if codec == "native" else run / "latents" / codec
        donor_cache = cache_root / "crossed" / f"{identity}_from_{donor}.safetensors"
        if donor_cache.exists():
            from .run_data import read_latents
            active = read_latents(donor_cache, ["active"])["active"]
        else:
            source = geometry.prepare_donor(point_path(donor), obs.cameras)
            active = encode_metric(codec, net.vae, source.depth, obs.cameras)
            save_latents(donor_cache, {"active": active})
        condition_delta = condition_checks(target_active, active)
    folder.mkdir(exist_ok=True, parents=True)
    raw = folder / "prediction.safetensors"
    metadata = {k: str(v) for k, v in expected.items()}
    if raw.exists():
        with safe_open(str(raw), framework="pt", device="cpu") as handle:
            if handle.metadata() != metadata:
                raise ValueError(f"Raw prediction provenance mismatch at {raw}")
            pred_latent = handle.get_tensor("prediction")
            if tuple(pred_latent.shape) != network.LATENT_SHAPE or pred_latent.dtype != torch.bfloat16:
                raise ValueError(f"Invalid saved prediction format at {raw}")
    else:
        pred_latent = network.sample(net, active, seed=seed)
        if tuple(pred_latent.shape) != network.LATENT_SHAPE or pred_latent.dtype != torch.bfloat16:
            raise ValueError("Invalid raw prediction format for the frozen geometry codec")
        save_latents(raw, {"prediction": pred_latent}, metadata)
    write_json(folder / "camera.json", camera_record(obs.cameras))
    vertices, faces = np.empty((0, 3)), np.empty((0, 3), dtype=np.int32)
    failure = None
    if not torch.isfinite(pred_latent).all():
        failure = "Nonfinite sampled latent"
    else:
        try:
            depth = decode_metric(codec, net.vae, pred_latent, obs.cameras)
            vertices, faces = reconstruct_metric(codec, depth, obs.cameras)
        except ValueError as exc:
            if str(exc) not in ("No TSDF zero crossing with sufficient observation", "Invalid Wan VAE output"):
                raise
            failure = str(exc)
    if len(faces):
        write_world_ply(folder / "mesh.ply", vertices, faces)
    # Prediction and fusion are complete before metric code may open the GT OBJ.
    gt_v, gt_f = geometry.read_mesh(mesh_path(identity))
    row = metrics.evaluate_building(identity, obs.points, gt_v, gt_f, vertices, faces)
    if failure:
        row["failure_reason"] = failure
    row.update(expected, condition_latent_mean_abs_delta=condition_delta, completed=now())
    write_json(record, row)
    return row


def execute(run, update, cohort):
    from safetensors import safe_open
    schedule = {32: "probe", **{e * UPDATES: "validation" for e in (1, 2, 3)}}
    if schedule.get(update) != cohort:
        raise ValueError("Wrong evaluation cohort for this formal checkpoint")
    spec = protocol.load_protocol()
    delta = run / "weights" / f"update_{update:05}.safetensors"
    signature = file_sha(delta)
    stage = load_json(run / "stages" / f"train_{update}.json")
    plan_sha = file_sha(run / "plan.json")
    if stage["delta_sha256"] != signature or stage["plan_sha256"] != plan_sha:
        raise ValueError("Selected checkpoint does not match completed training segment")
    with safe_open(str(delta), framework="pt", device="cpu") as f:
        if f.metadata()["optimizer_update"] != str(update):
            raise ValueError("Wrong checkpoint step")
    codec = plan_codec(load_json(run / "plan.json"))
    positive, negative = codec_prompts(codec)
    net = network.build_training(seed=SEED, prompt=positive, negative_prompt=negative)
    network.restore_lora(net, load_file(str(delta), device="cpu"))
    probes = spec["probe_ids"]
    ids = spec["validation_ids"] if cohort == "validation" else probes
    base = run / "evaluation" / f"update_{update:05}"

    def infer(target, donor, method):
        print(f"update={update} {method} target={target} condition={donor}", flush=True)
        return prediction(run, base / method, net, target, donor, signature, plan_sha, codec)

    correct = [infer(i, i, "correct") for i in ids]
    mapped = {r["building_id"]: r for r in correct}
    mismatched = [infer(i, spec["donor_by_id"][str(i)], "mismatched") for i in probes]
    paired = metrics.paired_probe_report([mapped[i] for i in probes], mismatched, spec)
    latent_effects = {}
    for i in probes:
        relative = Path(str(i)) / "prediction.safetensors"
        left = load_file(str(base / "correct" / relative))["prediction"].float()
        right = load_file(str(base / "mismatched" / relative))["prediction"].float()
        value = float((left - right).abs().mean())
        latent_effects[str(i)] = value if np.isfinite(value) else None
    paired.update(optimizer_update=update, same_noise_per_target=True, prediction_latent_delta=latent_effects,
                  any_prediction_response=any(v is not None and v > 0 for v in latent_effects.values()))
    write_json(base / "paired_conditions.json", paired)
    if cohort == "validation":
        write_json(base / "validation96.json",
                   {"update": update, "rows": correct, "aggregate": metrics.aggregate(correct, ids)})
    write_json(run / "stages" / f"eval_{update}.json",
               {"update": update, "correct": len(correct), "mismatched": len(mismatched),
                "weight_sha256": signature, "plan_sha256": plan_sha, "time": now()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--cohort", choices=("probe", "validation"), required=True)
    args = parser.parse_args()
    execute(args.run, args.update, args.cohort)
