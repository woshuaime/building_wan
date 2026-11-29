"""Frozen building identities and the evaluation contract for natural mesh completion."""
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FROZEN = HERE / "frozen_protocol.json"
SOURCE = "data/pointcloud_vace/pointcloud_video_pairs_v2/manifest.csv"
SOURCE_SHA256 = "1832b979f640833c7007b65d68479a1fe46fd445a35fbbc66df8bb6d83b73405"
SEED = "natural-mesh-depth-20261130-v1"
EXCLUDED = [358, 1796, 3538]
EXPECTED_COUNTS = {
    "train": 10747, "validation": 905, "test": 661,
    "exclude_boundary": 3421, "diagnostic_only": 147, "unpaired_GT_only": 9,
}


def rank_ids(ids, purpose):
    def key(number):
        message = f"{SEED}|{purpose}|{number}".encode("ascii")
        return hashlib.sha256(message).digest(), number
    return sorted(ids, key=key)


def build_protocol(manifest=None):
    payload = Path(manifest or ROOT / SOURCE).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"source manifest digest changed: {digest}")
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
    partitions = {int(row["id"]): row["split_use"] for row in rows}
    if len(partitions) != len(rows) or Counter(partitions.values()) != EXPECTED_COUNTS:
        raise ValueError("source has duplicate IDs or different partition counts")
    if any(partitions[i] != "validation" for i in EXCLUDED):
        raise ValueError("development exclusions have changed")
    eligible = [i for i, split in partitions.items() if split == "validation" and i not in EXCLUDED]
    chosen = sorted(rank_ids(eligible, "validation96")[:96])
    probes = rank_ids(chosen, "mismatched8")[:8]
    donors = {str(i): probes[(j+1) % len(probes)] for j, i in enumerate(probes)}
    return {
        "protocol_version": SEED,
        "source_manifest": SOURCE, "source_sha256": digest,
        "split_counts": EXPECTED_COUNTS.copy(),
        "development_exclusions": EXCLUDED.copy(),
        "selection": "Sort eligible old validation IDs by SHA256(ASCII protocol_version|validation96|decimal_ID), take first 96, publish numerically. No test or train IDs.",
        "validation_ids": chosen, "probe_ids": probes, "donor_by_id": donors,
        "paired_probe": {
            "optimizer_update": 32, "formal_epoch_ends": [2687, 5374, 8061],
            "repeat_policy": "At update 32 run both arms on all 8 probes. At each authorized completed formal epoch, reuse the 8 correct-arm records from validation96 and generate the 8 mismatched-arm predictions. Epoch 3 occurs only if the predeclared gate opens.",
            "purposes": ["correct", "mismatched"],
            "selection": "Take first 8 validation96 IDs ordered by SHA256(ASCII protocol_version|mismatched8|decimal_ID); rotate this order by one for donor IDs.",
            "controls": "Freeze checkpoint, target ID, camera, inference seed, sampler, depth decoding, reconstruction and target GT. For the mismatched arm align donor raw geometry to target by observed-only center and uniform scale, then render with exactly the target intrinsics, extrinsics and metric near/far. Keep the target camera and depth convention identical for both arms. No GT enters this alignment or either condition. Report each arm and correct minus mismatched; this is a conditioning diagnostic.",
        },
        "metrics": {
            "surface_samples_per_direction": 16384, "sampling_seed": 20261130,
            "sampling": "Scrambled Sobol [face area CDF,u,v] per ID, fixed across systems; sqrt barycentric mapping. Monte Carlo integration of metric distance to the original triangle surface via Open3D CPU BVH and float64 closest point on the returned triangle. Include a 1e-8 m numerical tolerance at the 0.30 m boundary. Each sample has equal area weight.",
            "coordinates": "XYZ in metres, common aligned frame, Z up. Subtract raw-point centroid in float64 before conversion to local float32 for raycasting. Never refit, register or rescale a prediction using GT.",
            "match_distance_m": 0.30, "distance_comparison_epsilon_m": 1e-8, "raw_support_radius_m": 0.50,
            "max_abs_wall_normal_z": 0.20, "parallel_normal_tolerance_deg": 15.0,
            "false_wall_offset_alignment_deg": 30.0,
            "wall": "Surface is vertical when abs(unit_normal_z) <= 0.20. GT wall samples farther than 0.50 m from every raw XYZ are low support. Recall is their fraction within 0.30 m of prediction.",
            "precision": "Fraction of all sampled predicted surface area within 0.30 m of any original GT triangle.",
            "parallel_false_wall": "Predicted vertical area >0.30 m away from any GT surface whose nearest GT face is vertical, whose unoriented normals differ <=15 deg, and whose nearest-point displacement is within 30 deg of the GT normal axis. Report square metres, ratio to all predicted vertical area (zero if none), and ratio to all predicted surface. This diagnostic misses unrelated/diagonal hallucinations; also report all-surface precision.",
            "means": "Report both mean surface distances and their arithmetic half-sum in metres. Raw-point P95 uses NumPy linear percentile over all original XYZ. Publish whole-building area, point counts, success/failure and low-support target area alongside scores.",
            "aggregate": "Macro average by building in the fixed cohort. Keep failed predictions in the denominator. Also report restricted recall on IDs with low-support targets. If no eligible GT sample, successful prediction has vacuous wall recall 1 and separate eligibility=false; a failed prediction receives 0. No predicted vertical samples gives diagnostic ratio 0 for a successful mesh.",
            "failure": "Missing, empty, nonfinite, invalid-index or entirely degenerate predictions: no surface precision/recall credit, raw P95 and both distances penalized by max(1m,GT AABB diagonal); false-wall ratio penalized by 1. Report measured false area as null and a penalized area equal to total GT surface area. Missing evaluation rows block epoch decisions. Invalid GT or raw data is a protocol/data error.",
        },
        "development_counterexample": {
            "id": 3538, "probe_only_outside_validation96": True,
            "raw_source_sha256": "abb8eb10c88d3d9f81d66eed90ca7fac8445fe7a321fa115d5a0c1c458ef20fe",
            "gt_source_sha256": "5be8b32f53eea4df498d52251068cec9e0cc0c55a39887a66682dd731857d312",
            "zero_based_gt_faces": [3, 4], "outward_displacement_m": 0.75,
            "analytical_injected_area_m2": 39.356913, "measured_injected_area_m2": 39.349605,
            "injected_false_wall_ratio": 0.188615, "injected_precision_030": 0.916077,
            "injected_wall_recall_030": 1.0, "deleted_wall_recall_030": 0.741553,
            "largest_wall_faces": [5, 6, 7], "largest_wall_offset_m": 0.50,
            "largest_wall_exact_area_m2": 48.363889, "largest_wall_detected_m2": 48.330774,
            "largest_wall_offset_precision_030": 0.898804, "largest_wall_offset_false_ratio": 0.222058,
            "largest_wall_offset_recall_030": 1.0,
            "identity_raw_to_gt_p95_m": 0.744500, "empty_distance_penalty_m": 20.315214,
            "reproduce": "Run test_protocol_metrics.py --counterexample using the project CPU Open3D 0.19.0 environment.",
        },
        "third_epoch_gate": {
            "comparison": "epoch 2 minus epoch 1 on the identical 96 held-out buildings, one formal row per ID per epoch",
            "min_wall_recall_gain": 0.02, "max_raw_p95_increase_m": 0.05,
            "max_precision_drop": 0.01, "max_false_wall_ratio_increase": 0.005,
            "min_success_count_change": 0,
            "rule": "All five numeric tests and completeness must pass simultaneously. Ties at the stated bounds pass. No test-set access, model selection on the 3 inspected buildings, or dropping failed predictions.",
        },
    }


def load_protocol(manifest=None):
    saved = json.loads(FROZEN.read_text(encoding="utf-8"))
    regenerated = build_protocol(manifest)
    if saved != regenerated:
        raise ValueError("frozen protocol differs from its reproducible source and specification")
    return saved
