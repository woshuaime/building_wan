"""Run provenance, immutable split membership and building-local latent caches."""
import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "data/pointcloud_vace/sample-data-organized"
MANIFEST = ROOT / "data/pointcloud_vace/pointcloud_video_pairs_v2/manifest.csv"
QA_IDS = [358, 3538, 1796]
SEED = 20261130
ACCUM = 4
TRAIN_SIZE = 10747
UPDATES = (TRAIN_SIZE + ACCUM - 1) // ACCUM
PACKAGE = "experiments.pointcloud_vace.mesh_depth_full"


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".partial")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def load_json(path):
    return json.loads(read_json(path))


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_codec(name):
    if name != "native":
        from experiments.pointcloud_vace.mesh_depth_repair.codec import SUPPORTED
        if not isinstance(name, str) or name not in SUPPORTED:
            raise ValueError(f"Unsupported geometry codec: {name}")
    return name


def plan_codec(plan):
    return checked_codec(plan.get("geometry_codec", "native"))


def encode_metric(name, vae, depth, rig):
    if name == "native":
        from . import geometry, network
        return network.encode_clip(vae, geometry.encode_depth(depth, rig))
    from experiments.pointcloud_vace.mesh_depth_repair import codec
    return codec.encode(name, vae, depth, rig)


def decode_metric(name, vae, latent, rig):
    if name == "native":
        from . import geometry, network
        return geometry.decode_depth(network.decode_clip(vae, latent), rig)
    from experiments.pointcloud_vace.mesh_depth_repair import codec
    return codec.decode(name, vae, latent, rig)


def reconstruct_metric(name, depth, rig):
    if name == "native":
        from . import geometry
        return geometry.fuse_tsdf(depth, rig)
    from experiments.pointcloud_vace.mesh_depth_repair import codec
    return codec.reconstruct(name, depth, rig)


def codec_prompts(name):
    if name == "native":
        from . import network
        return network.DEFAULT_PROMPT, network.DEFAULT_NEGATIVE_PROMPT
    from experiments.pointcloud_vace.mesh_depth_repair import codec
    positive, negative = codec.prompt(name)
    if not isinstance(positive, str) or not isinstance(negative, str):
        raise ValueError(f"Invalid frozen prompts for {name}")
    return positive, negative


def sources(codec="native"):
    checked_codec(codec)
    paths = [*HERE.glob("*.py"), HERE / "run.sh", HERE / "frozen_protocol.json"]
    fingerprints = {p.name: file_sha(p) for p in sorted(paths) if not p.name.startswith("test_")}
    reused = (
        "configs/vace_p01_model_sources_v1.json", "scripts/vace_p01.py", "scripts/vace_roof_training.py",
        "experiments/pointcloud_vace/adapter_gt_v2/scripts/data.py",
        "code/DiffSynth-Studio/diffsynth/models/wan_video_vae.py",
        "code/DiffSynth-Studio/diffsynth/pipelines/wan_video.py",
        "code/DiffSynth-Studio/diffsynth/diffusion/flow_match.py",
    )
    fingerprints.update({path: file_sha(ROOT / path) for path in reused})
    if codec != "native":
        repair = HERE.parent / "mesh_depth_repair"
        for name in ("codec.py", "phase_codec.py", "postprocess.py"):
            path = repair / name
            fingerprints[str(path.relative_to(ROOT))] = file_sha(path)
    return fingerprints


def train_ids():
    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        ids = sorted(int(r["id"]) for r in csv.DictReader(stream) if r["split_use"] == "train")
    if len(ids) != TRAIN_SIZE or len(set(ids)) != TRAIN_SIZE:
        raise ValueError("Unexpected full training split")
    return ids


def point_path(building):
    stem = DATA / "pointcloud" / str(int(building))
    files = [p for p in (stem.with_suffix(".ply"), stem.with_suffix(".xyz")) if p.is_file()]
    if len(files) != 1:
        raise ValueError(f"Expected one observed point file for {building}, found {files}")
    return files[0]


def mesh_path(building):
    return DATA / "mesh" / f"{int(building)}.obj"


def epoch_order(train, epoch):
    # A version-independent per-epoch permutation with one visit per identity.
    return sorted(train, key=lambda ident: hashlib.sha256(f"mesh:{SEED}:{epoch}:{ident}".encode()).digest())


def update_batch(order, index):
    if index < 0 or index >= (len(order) + ACCUM - 1) // ACCUM:
        raise IndexError(index)
    return order[index * ACCUM:(index + 1) * ACCUM]


def cache_path(run, mode, building, codec="native"):
    if mode not in {"training_pair", "validation_observed"}:
        raise ValueError(mode)
    base = Path(run) / "latents"
    if codec != "native":
        base = base / checked_codec(codec)
    return base / mode / f"{int(building):05}.safetensors"


def read_latents(path, keys):
    import torch
    from safetensors.torch import load_file
    result = load_file(str(path), device="cpu")
    if set(result) != set(keys) or any(
        t.shape != (1, 16, 5, 64, 64) or t.dtype != torch.bfloat16 or not torch.isfinite(t).all()
        for t in result.values()
    ):
        raise ValueError(f"Invalid cached geometry latent in {path}")
    return result


def save_latents(path, tensors, metadata=None):
    from safetensors.torch import save_file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(tmp), metadata=metadata)
    tmp.replace(path)


def training_pair(run, building, vae, codec="native"):
    """The sole learning entry point that reads target geometry."""
    from . import geometry
    path = cache_path(run, "training_pair", building, codec)
    if path.exists():
        return read_latents(path, ["target", "active"])
    obs = geometry.prepare_observation(point_path(building))
    active = encode_metric(codec, vae, obs.depth, obs.cameras)
    vertices, faces = geometry.read_mesh(mesh_path(building))
    depth = geometry.render_mesh(vertices, faces, obs.cameras)
    target = encode_metric(codec, vae, depth, obs.cameras)
    tensors = {"target": target, "active": active}
    save_latents(path, tensors)
    return tensors


def observed_latent(run, building, vae, observation=None, codec="native"):
    """Validation and crossed conditions receive only the measured point file."""
    from . import geometry
    path = cache_path(run, "validation_observed", building, codec)
    if path.exists():
        return read_latents(path, ["active"])["active"]
    if observation is None:
        observation = geometry.prepare_observation(point_path(building))
    latent = encode_metric(codec, vae, observation.depth, observation.cameras)
    save_latents(path, {"active": latent})
    return latent


def write_world_ply(path, vertices, faces):
    """Binary mesh with survey coordinates preserved in float64."""
    import numpy as np
    path = Path(path)
    points = np.asarray(vertices, dtype="<f8")
    triangles = np.asarray(faces, dtype="<i4")
    if points.ndim != 2 or points.shape[1] != 3 or triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("Invalid mesh array")
    if not len(points) or not len(triangles) or not np.isfinite(points).all():
        raise ValueError("Empty or nonfinite mesh")
    if np.min(triangles) < 0 or np.max(triangles) >= len(points):
        raise ValueError("Invalid face indices")
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\nproperty double x\nproperty double y\nproperty double z\n"
              f"element face {len(triangles)}\nproperty list uchar int vertex_indices\nend_header\n")
    face_data = np.empty(len(triangles), dtype=[("count", "u1"), ("indices", "<i4", (3,))])
    face_data["count"] = 3
    face_data["indices"] = triangles
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        stream.write(header.encode("ascii"))
        points.tofile(stream)
        face_data.tofile(stream)
    tmp.replace(path)
