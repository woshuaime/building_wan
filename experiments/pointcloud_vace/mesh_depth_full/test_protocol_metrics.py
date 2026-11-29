"""Run with the project's CPU environment. --counterexample emits the real-3538 records."""
import hashlib
import json
import sys
import unittest

import numpy as np

if __package__:
    from . import metrics, protocol
else:
    import metrics
    import protocol


def real_3538_counterexample():
    base = protocol.ROOT / "data/pointcloud_vace/sample-data-organized"
    raw_path, obj_path = base/"pointcloud/3538.ply", base/"mesh/3538.obj"
    raw = metrics.read_raw_xyz_m(raw_path)
    v, f = metrics.read_obj_m(obj_path)
    tri = v[f]
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    magnitude = np.linalg.norm(cross, axis=1)
    normals = cross / magnitude[:, None]
    vertical = np.abs(normals[:, 2]) <= 0.20
    index = np.argmax(np.where(vertical, magnitude, 0))
    def wall(reference):
        normal = normals[reference]
        centroid = tri[reference].mean(axis=0)
        if np.dot(centroid - v.mean(axis=0), normal) < 0:
            normal = -normal
        same_plane = (np.abs(normals @ normal) > 0.99999) & (np.abs((tri.mean(axis=1)-centroid) @ normal) < 0.001)
        return normal, same_plane

    normal, same_plane = wall(index)
    largest = max((wall(i) for i in np.flatnonzero(vertical)), key=lambda group: magnitude[group[1]].sum())
    def parallel_copy(normal, selected, displacement):
        return np.concatenate([v, v + displacement*normal]), np.concatenate([f, f[selected] + len(v)])
    predictions = {"identity": (v, f), "inserted_wall": parallel_copy(normal, same_plane, .75),
                   "inserted_largest_wall_050": parallel_copy(*largest, .50),
                   "removed_wall": (v, f[~same_plane]), "empty": (None, None)}
    records = {k: metrics.evaluate_building(3538, raw, v, f, pv, pf) for k, (pv, pf) in predictions.items()}
    return {"building_id": 3538, "displacement_m": 0.75, "gt_face_indices_zero_based": np.flatnonzero(same_plane).tolist(),
            "injected_wall_area_exact_m2": float(magnitude[same_plane].sum()/2),
            "largest_wall_displacement_m": 0.50, "largest_wall_zero_based_faces": np.flatnonzero(largest[1]).tolist(),
            "largest_wall_area_exact_m2": float(magnitude[largest[1]].sum()/2),
            "obj_sha256": hashlib.sha256(obj_path.read_bytes()).hexdigest(),
            "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(), "records": records}


class FrozenProtocolTests(unittest.TestCase):
    def test_digest_cohort_and_single_cycle(self):
        cfg = protocol.load_protocol()
        ids, probes, donors = cfg["validation_ids"], cfg["probe_ids"], cfg["donor_by_id"]
        self.assertEqual(len(set(ids)), 96)
        self.assertFalse(set(ids) & set(protocol.EXCLUDED))
        self.assertTrue(set(probes) <= set(ids))
        seen, current = set(), probes[0]
        for _ in probes:
            self.assertNotIn(current, seen)
            seen.add(current)
            self.assertNotEqual(current, donors[str(current)])
            current = donors[str(current)]
        self.assertEqual(current, probes[0])
        self.assertEqual(seen, set(probes))
        self.assertEqual(cfg["paired_probe"]["optimizer_update"], 32)

    def test_gate_requires_all_96_and_all_conditions(self):
        cfg = protocol.load_protocol()
        base = dict.fromkeys(metrics.SCORES, 0.5)
        base.update(status="ok", gt_face_count=10, raw_point_count=20, gt_area_m2=100.,
                    low_support_wall_eligible=True, low_support_wall_samples=400, low_support_wall_area_m2=12.)
        first = [dict(base, building_id=i) for i in cfg["validation_ids"]]
        second = [dict(r, low_support_wall_recall_030=.52, raw_to_pred_p95_m=.55,
                       pred_precision_030=.49, parallel_false_wall_ratio=.505) for r in first]
        self.assertTrue(metrics.third_epoch_decision(first, second)["allow"])
        for key, val in {"low_support_wall_recall_030": .51, "raw_to_pred_p95_m": .56,
                         "pred_precision_030": .48, "parallel_false_wall_ratio": .51, "status": "failed"}.items():
            self.assertFalse(metrics.third_epoch_decision(first, [dict(r, **{key: val}) for r in second])["allow"], key)
        self.assertFalse(metrics.third_epoch_decision(first, second[1:])["allow"])
        self.assertFalse(metrics.third_epoch_decision(first, second[:-1]+[second[0]])["allow"])
        wrong_target = [dict(second[0], raw_point_count=7)] + second[1:]
        self.assertFalse(metrics.third_epoch_decision(first, wrong_target)["allow"])
        probes = [r for r in first if r["building_id"] in cfg["probe_ids"]]
        report = metrics.paired_probe_report(probes, [dict(r, pred_precision_030=.25) for r in probes])
        self.assertEqual(len(report["buildings"]), 8)
        self.assertEqual(report["correct_minus_mismatched"]["pred_precision_030"], .25)


class MetricTests(unittest.TestCase):
    def test_true_triangle_interiors_and_directionality(self):
        v = np.array([[0, 0, 0], [15, 0, 0], [0, 12, 0]], dtype=float)
        f = np.array([[0, 1, 2]])
        shift = np.array([0, 0, .75])
        raw = np.array([[4, 4, 0], [5, 3, 0]])
        off = np.array([430000., 6500000., 200.])
        row = metrics.evaluate_building(1, raw+off, v+off, f, v+off+shift, f)
        for k in ("gt_to_pred_mean_m", "pred_to_gt_mean_m", "raw_to_pred_p95_m"):
            self.assertAlmostEqual(row[k], .75, places=5)
        self.assertEqual(row["pred_precision_030"], 0)
        self.assertEqual(row["parallel_false_wall_ratio"], 0)
        self.assertFalse(row["low_support_wall_eligible"])
        at_boundary = metrics.evaluate_building(1, raw+off, v+off, f, v+off+[0, 0, .30], f)
        outside = metrics.evaluate_building(1, raw+off, v+off, f, v+off+[0, 0, .3001], f)
        self.assertEqual(at_boundary["pred_precision_030"], 1.)
        self.assertEqual(outside["pred_precision_030"], 0.)
        for invalid in (None, np.array([[0, 0, 0]]), np.array([[0, 1, 89]])):
            row = metrics.evaluate_building(1, raw, v, f, v, invalid)
            self.assertEqual(row["status"], "failed")
            self.assertEqual(row["low_support_wall_recall_030"], 0)
            self.assertEqual(row["parallel_false_wall_ratio"], 1)

    def test_real_3538_insert_remove_empty(self):
        case = real_3538_counterexample()
        rows = case["records"]
        identity, inserted, removed, empty = (rows[k] for k in ("identity","inserted_wall","removed_wall","empty"))
        frozen = protocol.load_protocol()["development_counterexample"]
        self.assertEqual(case["raw_sha256"], frozen["raw_source_sha256"])
        self.assertEqual(case["obj_sha256"], frozen["gt_source_sha256"])
        self.assertEqual(case["gt_face_indices_zero_based"], frozen["zero_based_gt_faces"])
        self.assertAlmostEqual(inserted["parallel_false_wall_area_m2"], frozen["measured_injected_area_m2"], places=3)
        self.assertAlmostEqual(inserted["parallel_false_wall_ratio"], frozen["injected_false_wall_ratio"], places=4)
        self.assertAlmostEqual(inserted["pred_precision_030"], frozen["injected_precision_030"], places=4)
        self.assertAlmostEqual(removed["low_support_wall_recall_030"], frozen["deleted_wall_recall_030"], places=4)
        self.assertAlmostEqual(empty["failure_penalty_distance_m"], frozen["empty_distance_penalty_m"], places=4)
        half_metre = rows["inserted_largest_wall_050"]
        self.assertEqual(case["largest_wall_zero_based_faces"], frozen["largest_wall_faces"])
        self.assertEqual(case["largest_wall_displacement_m"], 0.50)
        self.assertAlmostEqual(case["largest_wall_area_exact_m2"], frozen["largest_wall_exact_area_m2"], places=4)
        self.assertAlmostEqual(half_metre["parallel_false_wall_area_m2"], frozen["largest_wall_detected_m2"], places=3)
        self.assertAlmostEqual(half_metre["pred_precision_030"], frozen["largest_wall_offset_precision_030"], places=4)
        self.assertAlmostEqual(half_metre["parallel_false_wall_ratio"], frozen["largest_wall_offset_false_ratio"], places=4)
        self.assertEqual(half_metre["low_support_wall_recall_030"], 1.)
        self.assertEqual(identity["raw_point_count"], 1972)
        self.assertEqual(identity["gt_face_count"], 16)
        self.assertLess(identity["gt_to_pred_mean_m"], 1e-5)
        self.assertEqual(identity["low_support_wall_recall_030"], 1)
        self.assertEqual(identity["pred_precision_030"], 1)
        self.assertEqual(identity["parallel_false_wall_ratio"], 0)
        self.assertGreater(inserted["parallel_false_wall_ratio"], .05)
        self.assertGreater(inserted["parallel_false_wall_area_m2"], .90*case["injected_wall_area_exact_m2"])
        self.assertLess(abs(inserted["parallel_false_wall_area_m2"]-case["injected_wall_area_exact_m2"]),
                        .02*case["injected_wall_area_exact_m2"])
        self.assertLess(inserted["pred_precision_030"], .95)
        self.assertEqual(inserted["low_support_wall_recall_030"], 1)
        self.assertLess(removed["low_support_wall_recall_030"], .95)
        self.assertEqual(removed["pred_precision_030"], 1)
        self.assertEqual(empty["status"], "failed")
        self.assertIsNone(empty["measured_parallel_false_wall_area_m2"])
        summary = metrics.aggregate([empty], [3538])
        self.assertEqual(summary["n_buildings"], 1)
        self.assertEqual(summary["n_success"], 0)
        self.assertEqual(summary["pred_precision_030"], 0)


if __name__ == "__main__":
    if sys.argv[1:] == ["--counterexample"]:
        print(json.dumps(real_3538_counterexample(), indent=2))
    else:
        unittest.main()
