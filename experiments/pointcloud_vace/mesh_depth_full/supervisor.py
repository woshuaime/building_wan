"""Serial, fail-closed A6000 queue. Status queries never start a worker."""
import argparse
import contextlib
import fcntl
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import protocol
from .run_data import (DATA, HERE, MANIFEST, PACKAGE, QA_IDS, ROOT, SEED, TRAIN_SIZE,
                       UPDATES, checked_codec, codec_prompts, file_sha, load_json, now, plan_codec, sources, train_ids, write_json)

OUT = ROOT / "outputs/pointcloud_vace/mesh_depth_full"
REPAIR_OUT = ROOT / "outputs/pointcloud_vace/mesh_depth_repair"


def status(run, phase, **record):
    payload = {"time": now(), "phase": phase, "supervisor_pid": os.getpid(), **record}
    write_json(run / "status.json", payload)
    print(payload, flush=True)


def verify_gate(run):
    gate = run / "gate"
    data = load_json(gate / "result.json")
    if data.get("passed") is not True or data.get("status") != "passed" or data.get("ids") != QA_IDS:
        raise ValueError("Three-building gate has not passed")
    if load_json(run / "exits/gate.json")["exit"] != 0:
        raise ValueError("The geometry gate did not exit cleanly")
    first = load_json(gate / "first_vae.json")
    codec = plan_codec(load_json(run / "plan.json"))
    if first["device"] != "cuda" or first["latent_shape"] != [1, 16, 5, 64, 64]:
        raise ValueError("No correctly shaped actual CUDA Wan VAE encode recorded for the frozen geometry codec")
    if data.get("geometry_codec", "native") != codec or first.get("geometry_codec", "native") != codec:
        raise ValueError("Geometry gate belongs to a different representation")
    if codec != "native" and (data.get("plan_sha256") != file_sha(run / "plan.json")
                              or first.get("plan_sha256") != data.get("plan_sha256")):
        raise ValueError("Repaired geometry gate does not match the frozen run plan")
    for i in QA_IDS:
        item = data["buildings"][str(i)]
        for arm in ("direct", "vae"):
            output = gate / str(i) / ("gt_direct.obj" if arm == "direct" else "gt_vae.obj")
            if item[arm]["passed"] is not True or item[arm]["mesh_triangles"] <= 0 or not output.is_file():
                raise ValueError(f"Missing passing mesh for gate building {i}, arm {arm}")


def preflight(codec="native"):
    checked_codec(codec)
    codec_prompts(codec)
    from . import gate
    import open3d
    from safetensors import safe_open
    from . import network
    cfg = protocol.load_protocol()
    train = train_ids()
    if not (len(cfg["validation_ids"]) == 96 and set(train).isdisjoint(cfg["validation_ids"])):
        raise ValueError("Train/validation leakage")
    if list(gate.IDS) != QA_IDS or cfg["paired_probe"]["optimizer_update"] != 32:
        raise ValueError("Unexpected gate or probe schedule")
    required = set(train) | set(cfg["validation_ids"]) | set(QA_IDS)
    seen = {}
    for p in (DATA / "pointcloud").iterdir():
        if p.suffix.lower() in {".ply", ".xyz"} and p.stem.isdecimal():
            i = int(p.stem)
            seen[i] = seen.get(i, 0) + 1
    meshes = {int(p.stem) for p in (DATA / "mesh").glob("*.obj") if p.stem.isdecimal()}
    if any(seen.get(i, 0) != 1 for i in required) or not required <= meshes:
        raise ValueError("Missing or duplicate paired natural source files")
    if open3d.__version__ != "0.19.0":
        raise RuntimeError("The reconstruction protocol requires Open3D CPU 0.19.0")
    with safe_open(str(ROOT / "models/Wan-Series-Converted-Safetensors/Wan2.1_VAE.safetensors"),
                   framework="pt", device="cpu") as f:
        nkeys = len(f.keys())
    if not nkeys or network.LORA_SETTINGS["lora_rank"] != 16:
        raise ValueError("Missing VAE weights or changed LoRA shape")
    free_gib = shutil.disk_usage(ROOT).free / 2**30
    if free_gib < 25:
        raise RuntimeError(f"Insufficient space for the full latent cache and meshes: {free_gib:.2f} GiB")
    return {"time": now(), "geometry_codec": codec, "validated_source_pairs": len(required), "train": len(train), "validation": 96,
            "independent_test": cfg["split_counts"]["test"], "gate_ids": QA_IDS,
            "accumulation": 4, "last_batch_size": TRAIN_SIZE % 4, "updates_per_epoch": UPDATES,
            "manifest_sha256": file_sha(MANIFEST), "protocol_sha256": file_sha(protocol.FROZEN),
            "open3d": open3d.__version__, "vae_tensor_count": nkeys, "free_gib": round(free_gib, 2)}


def prepare(run, audit, codec="native"):
    from .gate import RULES
    run = run.resolve()
    expected_root = OUT if codec == "native" else REPAIR_OUT
    if run.parent != expected_root or not run.name.startswith("run_"):
        raise ValueError("Use a new run directory under the experiment output root")
    check = preflight(codec)
    review = load_json(audit)
    verify_review(review, codec)
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "review.json", review)
    shutil.copyfile(protocol.FROZEN, run / "frozen_protocol.json")
    positive, negative = codec_prompts(codec)
    plan = {"experiment": "natural_metric_mesh_vace", "created": now(), "seed": SEED,
            "geometry_codec": codec, "geometry_prompt": positive, "geometry_negative_prompt": negative,
            "source_sha256": sources(codec), "preflight": check, "review_score": review["score"],
            "review_sha256": file_sha(run / "review.json"),
            "gate_rules": RULES, "gate_ids": QA_IDS, "training_count": TRAIN_SIZE,
            "target_epochs": 2, "max_epochs": 3, "batch": 1, "accumulate": 4,
            "epochs_end_at_updates": [UPDATES, 2 * UPDATES, 3 * UPDATES],
            "probe_updates": [32, UPDATES, 2 * UPDATES, 3 * UPDATES],
            "model": "Wan2.1-VACE-1.3B new VACE LoRA rank=alpha=16",
            "validation": "V0 metric mesh, exact frozen 96 and 8 crossed-condition buildings",
            "selection": "Among epochs that keep P95/precision/false-wall/success within the epoch-1 guards, choose highest low-support recall, then precision, then earliest update. Test split is sealed."}
    if codec != "native":
        plan["per_building_budget"] = {"condition_target_and_prediction_shape": [1, 16, 5, 64, 64],
                                       "unique_camera_views": 16, "vace_sequences_per_building": 1}
    write_json(run / "plan.json", plan)
    status(run, "prepared", train_updates=0)


def verify_review(review, codec="native"):
    score = review.get("score")
    if type(score) not in (int, float) or not math.isfinite(score) or not 98 <= score <= 100:
        raise ValueError("Implementation review score must be finite and between 98 and 100")
    if review.get("geometry_codec", "native") != codec:
        raise ValueError("Reviewed geometry codec differs from the requested codec")
    if review.get("source_sha256") != sources(codec):
        raise ValueError("A passing implementation review of this exact source is required")


def ensure_plan(run):
    plan = load_json(run / "plan.json")
    review = load_json(run / "review.json")
    codec = plan_codec(plan)
    verify_review(review, codec)
    if codec != "native" and tuple(codec_prompts(codec)) != (
            plan.get("geometry_prompt"), plan.get("geometry_negative_prompt")):
        raise ValueError("Geometry prompts differ from the reviewed plan")
    if (plan["source_sha256"] != review["source_sha256"] or plan["review_score"] != review["score"]
            or plan["review_sha256"] != file_sha(run / "review.json")):
        raise ValueError("The reviewed source or launch authorization differs from the prepared plan")
    if file_sha(run / "frozen_protocol.json") != file_sha(protocol.FROZEN):
        raise ValueError("Frozen cohort differs from the run")
    protocol.load_protocol()
    return plan


def verify_evaluation(run, update, spec):
    from . import metrics
    marker = load_json(run / "stages" / f"eval_{update}.json")
    expected = spec["probe_ids"] if update == 32 else spec["validation_ids"]
    directory = run / "evaluation" / f"update_{update:05}"
    if (marker["update"] != update or marker["correct"] != len(expected)
            or marker["mismatched"] != len(spec["probe_ids"])
            or marker["plan_sha256"] != file_sha(run / "plan.json")
            or load_json(run / "exits" / f"eval_{update}.json")["exit"] != 0):
        raise ValueError(f"Incomplete evaluation at update {update}")
    paired = load_json(directory / "paired_conditions.json")
    if paired["optimizer_update"] != update or [
        (r["building_id"], r["donor_id"]) for r in paired["buildings"]
    ] != [(i, spec["donor_by_id"][str(i)]) for i in spec["probe_ids"]]:
        raise ValueError("Mismatched probe identities or checkpoint")
    if update != 32:
        table = load_json(directory / "validation96.json")
        if table["update"] != update or metrics.aggregate(table["rows"], expected) != table["aggregate"]:
            raise ValueError("The fixed 96-building evaluation is incomplete")


def worker(run, stage, module, argv, lock):
    log = run / "logs" / f"{stage}.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("a", buffering=1) as stream:
        result = subprocess.run([sys.executable, "-u", "-m", PACKAGE + "." + module, *map(str, argv)],
                                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                pass_fds=(lock.fileno(),), check=False)
    write_json(run / "exits" / f"{stage}.json", {"time": now(), "exit": result.returncode, "log": str(log)})
    return result.returncode


@contextlib.contextmanager
def exclusive(run):
    from scripts.vace_p01_environment import _nvml_snapshot, _require_exclusive_gpu
    with (run / "owner.lock").open("a") as own, (ROOT / "logs/.wan_a6000_gpu.lock").open("a") as gpu:
        for handle in (own, gpu):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu_info = _nvml_snapshot()
        _require_exclusive_gpu(gpu_info, os.getpid())
        if "A6000" not in gpu_info["device_name"]:
            raise RuntimeError(f"Unexpected device: {gpu_info['device_name']}")
        write_json(run / "gpu_acquired.json", {"time": now(), **gpu_info})
        yield gpu


def choose_checkpoint(run, ends, spec):
    from .metrics import third_epoch_decision
    def rows(s):
        return load_json(run / "evaluation" / f"update_{s:05}" / "validation96.json")
    candidates = []
    ref = rows(ends[0])
    for step in ends:
        report = rows(step)
        checks = third_epoch_decision(ref["rows"], report["rows"], spec)["checks"]
        if all(v for k, v in checks.items() if k != "wall_recall_gain"):
            a = report["aggregate"]
            candidates.append((a["low_support_wall_recall_030"], a["pred_precision_030"], -step))
    return -max(candidates)[2]


def execute(run):
    ensure_plan(run)
    spec = protocol.load_protocol()
    with exclusive(run) as lock:
        try:
            if not (run / "gate/result.json").exists():
                status(run, "three_building_gate", ids=QA_IDS, formal_updates=0)
                rc = worker(run, "gate", "gate", ["--output", run / "gate", "--run", run], lock)
                if rc and not (run / "gate/result.json").is_file():
                    raise RuntimeError(f"Gate worker exited {rc} before creating its report")
            gate = load_json(run / "gate/result.json")
            if gate["status"] == "failed_threshold":
                status(run, "stopped_at_geometry_gate", failed=[i for i in QA_IDS if not gate["buildings"][str(i)]["passed"]],
                       formal_updates=0, result="gate/result.json")
                return 2
            verify_gate(run)
            ends = []
            for end in (32, UPDATES, 2 * UPDATES, 3 * UPDATES):
                if end == 3 * UPDATES:
                    from .metrics import third_epoch_decision
                    tables = [load_json(run / "evaluation" / f"update_{s:05}" / "validation96.json")["rows"]
                              for s in (UPDATES, 2 * UPDATES)]
                    decision = third_epoch_decision(*tables, spec)
                    write_json(run / "third_epoch_decision.json", decision)
                    if not decision["allow"]:
                        break
                cohort = "probe" if end == 32 else "validation"
                for stage, module, argv in (
                    (f"train_{end}", "train", ["--run", run, "--end", end]),
                    (f"eval_{end}", "evaluate", ["--run", run, "--update", end, "--cohort", cohort]),
                ):
                    marker = run / "stages" / f"{stage}.json"
                    if not marker.exists():
                        status(run, stage, cohort=cohort, training_ids=TRAIN_SIZE)
                        rc = worker(run, stage, module, argv, lock)
                        if rc:
                            raise RuntimeError(f"{stage} exited {rc}, see logs/{stage}.log")
                    if load_json(marker)["plan_sha256"] != file_sha(run / "plan.json"):
                        raise RuntimeError(f"Invalid completion record for {stage}")
                    if load_json(run / "exits" / f"{stage}.json")["exit"] != 0:
                        raise RuntimeError(f"Worker {stage} did not exit cleanly")
                    if module == "evaluate":
                        verify_evaluation(run, end, spec)
                if cohort == "validation":
                    ends.append(end)
            selected = choose_checkpoint(run, ends, spec)
            write_json(run / "selected_checkpoint.json", {"update": selected, "completed_epochs": len(ends),
                       "path": f"weights/update_{selected:05}.safetensors", "test_used": False})
            if not (run / "stages/comparisons.json").exists():
                status(run, "validation_geometry_comparisons", selected_update=selected)
                rc = worker(run, "comparisons", "comparisons", ["--run", run, "--update", selected], lock)
                if rc:
                    raise RuntimeError(f"Geometry comparisons exited {rc}")
            status(run, "complete_awaiting_visual_review", completed_epochs=len(ends),
                   actual_updates=ends[-1], selected_update=selected, validation=96)
            return 0
        except Exception as exc:
            status(run, "failed", error=f"{type(exc).__name__}: {exc}")
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "prepare", "execute", "status"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--codec", "--geometry-codec", dest="codec", help="Representation for check or prepare.")
    args = parser.parse_args()
    if args.mode == "check":
        print(preflight(args.codec or "native"))
        return 0
    if args.run is None:
        parser.error("--run required")
    if args.mode == "prepare":
        if not args.review:
            parser.error("--review is required for a new run")
        prepare(args.run, args.review, args.codec or "native")
    elif args.mode == "execute":
        if args.codec is not None:
            parser.error("execute obtains its geometry codec exclusively from plan.json")
        return execute(args.run.resolve())
    else:
        print((args.run / "status.json").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
