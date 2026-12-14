"""Storage shared by project launchers. No imports from the training stack."""
import hashlib
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def relocated_paths(value, project=PROJECT):
    """Translate paths *after* verifying a historical config. Never rewrite signed JSON."""
    if isinstance(value, dict):
        return {k: relocated_paths(v, project) for k, v in value.items()}
    if isinstance(value, list):
        return [relocated_paths(v, project) for v in value]
    if not isinstance(value, str):
        return value
    for prefix in (str(project) + "/", ""):
        old = prefix + "outputs/"
        if value.startswith(old):
            tail = value[len(old):]
            if tail.split("/")[0] in {
                "vace", "pointcloud_vace", "ComplexSingleOrbit_Rev1_Pilot_20261022",
                "validation", "buildingfiller_handoff",
            }:
                return prefix + "runs/" + tail
    return value


def verified_run_config(run, project=PROJECT):
    """Check a Complex12 configuration in its original form before resolving paths."""
    config = json.loads((run / "resolved_config.json").read_text(encoding="utf-8"))
    fingerprint = config.pop("config_id")
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False).encode()
    if hashlib.sha256(payload).hexdigest() != fingerprint:
        raise ValueError(f"Frozen configuration changed: {run}")
    config["config_id"] = fingerprint
    return relocated_paths(config, project)


def create_run(task, experiment, run_id, project=PROJECT):
    """Create a fresh run only. Use the original run directory when resuming."""
    for part in (task, experiment, run_id):
        if not part or part.startswith(".") or Path(part).name != part or "\\" in part:
            raise ValueError(f"Invalid directory name {part!r}")
    relative = Path(task, experiment, run_id)
    locations = {name: project / name / relative
                 for name in ("runs", "logs", "checkpoints", "cache")}
    for name, path in locations.items():
        if not path.resolve().is_relative_to(project.resolve() / name):
            raise ValueError(f"Run path escapes {name}")
        if os.path.lexists(path):
            raise FileExistsError(path)
    run = locations.pop("runs")
    run.mkdir(parents=True)
    for name, destination in locations.items():
        destination.mkdir(parents=True)
        (run / name).symlink_to(os.path.relpath(destination, run), target_is_directory=True)
    return run


def uploaded_file(filename, *, sha256=None, project=PROJECT):
    """Find a single incoming regular file, optionally pinned by full SHA-256."""
    if not filename or filename in {".", ".."} or "/" in filename or "\\" in filename:
        raise ValueError("Expected a filename, not a path")
    folder = project / "upload"
    if folder.is_symlink():
        raise ValueError("The upload directory must be local")
    candidates = []
    for base, _, files in os.walk(folder, followlinks=False):
        if filename not in files:
            continue
        path = Path(base) / filename
        if path.is_symlink() or not path.is_file():
            continue
        if sha256 is not None:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(2**20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != sha256.lower():
                continue
        candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"No matching upload for {filename}")
    if len(candidates) > 1 and sha256 is None:
        raise ValueError(f"Multiple uploads named {filename}. Specify SHA-256.")
    return sorted(candidates)[0]
