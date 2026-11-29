"""CPU-only tests for the launch, checkpoint and measured-condition boundaries."""
import contextlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.pointcloud_vace.mesh_depth_full import evaluate, metrics, protocol, supervisor, run_data, train

SPEC = protocol.load_protocol()


def mock_gate(run, passed, exit_code):
    b = {}
    out = run / "gate"
    for i in run_data.QA_IDS:
        b[str(i)] = {"passed": passed}
        for method in ("direct", "vae"):
            p = out / str(i) / f"gt_{method}.obj"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("v 0 0 0\n")
            b[str(i)][method] = {"passed": passed, "mesh_triangles": 1}
    run_data.write_json(out / "result.json", {"passed": passed, "ids": run_data.QA_IDS,
                        "status": "passed" if passed else "failed_threshold", "buildings": b})
    run_data.write_json(out / "first_vae.json", {"device": "cuda", "latent_shape": [1, 16, 5, 64, 64]})
    run_data.write_json(run / "exits/gate.json", {"exit": exit_code})


def fake_row(i):
    return dict({s: .4 for s in metrics.SCORES}, building_id=i, status="ok", raw_point_count=100,
                gt_face_count=12, gt_area_m2=10., low_support_wall_samples=10,
                low_support_wall_area_m2=3., low_support_wall_eligible=True)


class WorkflowTests(unittest.TestCase):
    def test_full_epoch_holds_10747_each_once_including_last_three(self):
        ids = run_data.train_ids()
        first, second = [run_data.epoch_order(ids, epoch) for epoch in (1, 2)]
        for order in (first, second):
            batches = [run_data.update_batch(order, j) for j in range(run_data.UPDATES)]
            self.assertEqual([x for group in batches for x in group], order)
            self.assertEqual(sorted(order), ids)
            self.assertEqual(len(batches[-1]), 3)
            self.assertEqual(len(batches), 2687)
        self.assertNotEqual(first[:32], second[:32])
        self.assertFalse(set(ids) & set(SPEC["validation_ids"] + run_data.QA_IDS))

    def test_threshold_stops_nan_lower_and_out_of_range_reviews(self):
        evidence = {"source_sha256": run_data.sources()}
        for score in (float("nan"), float("inf"), 101, 97.99, True, "98"):
            with self.assertRaises(ValueError):
                supervisor.verify_review(dict(evidence, score=score))
        supervisor.verify_review(dict(evidence, score=98))

    def test_evaluation_cannot_substitute_probe_for_96(self):
        with self.assertRaisesRegex(ValueError, "Wrong evaluation cohort"):
            evaluate.execute(None, run_data.UPDATES, "probe")

    def test_gate_failure_and_abnormal_exit_block_worker(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)
            run_data.write_json(run / "plan.json", {})
            for passed, exit_code in ((False, 1), (True, -6)):
                mock_gate(run, passed, exit_code)
                with patch.object(supervisor, "ensure_plan"), patch.object(supervisor, "exclusive", return_value=contextlib.nullcontext(None)), patch.object(supervisor, "worker") as worker:
                    if passed:
                        with self.assertRaisesRegex(ValueError, "exit cleanly"):
                            supervisor.execute(run)
                    else:
                        self.assertEqual(supervisor.execute(run), 2)
                    worker.assert_not_called()
                with patch.object(supervisor, "ensure_plan"), patch.object(train.network, "build_training") as builder:
                    with self.assertRaises(ValueError):
                        train.train_segment(run, 32)
                    builder.assert_not_called()

    def test_positive_gate_continues_automatically_and_honors_epoch_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            run_data.write_json(run / "plan.json", {})
            sig = run_data.file_sha(run / "plan.json")
            calls = []
            def worker(run, stage, module, args, lock):
                calls.append(stage)
                if stage == "gate":
                    mock_gate(run, True, 0)
                    return 0
                marker = {"plan_sha256": sig}
                if module == "evaluate":
                    s = int(stage.split("_")[1])
                    ids = SPEC["probe_ids"] if s == 32 else SPEC["validation_ids"]
                    d = run / "evaluation" / f"update_{s:05}"
                    ordered = [fake_row(i) for i in ids]
                    p = [fake_row(i) for i in SPEC["probe_ids"]]
                    paired = metrics.paired_probe_report(p, p, SPEC)
                    paired["optimizer_update"] = s
                    run_data.write_json(d / "paired_conditions.json", paired)
                    if s != 32:
                        run_data.write_json(d / "validation96.json",
                                            {"update": s, "rows": ordered, "aggregate": metrics.aggregate(ordered, ids)})
                    marker.update(update=s, correct=len(ids), mismatched=len(p))
                run_data.write_json(run / "stages" / f"{stage}.json", marker)
                run_data.write_json(run / "exits" / f"{stage}.json", {"exit": 0})
                return 0
            with patch.object(supervisor, "ensure_plan"), patch.object(supervisor, "exclusive", return_value=contextlib.nullcontext(None)), patch.object(supervisor, "worker", side_effect=worker):
                self.assertEqual(supervisor.execute(run), 0)
            self.assertEqual(calls, ["gate", "train_32", "eval_32", "train_2687", "eval_2687",
                                     "train_5374", "eval_5374", "comparisons"])
            self.assertFalse(run_data.load_json(run / "third_epoch_decision.json")["allow"])
            f = run / "evaluation/update_02687/validation96.json"
            record = run_data.load_json(f)
            record["rows"].pop()
            run_data.write_json(f, record)
            with self.assertRaises(ValueError):
                supervisor.verify_evaluation(run, 2687, SPEC)

    def test_scoring_retry_reuses_raw_and_crossed_conditions_use_target_camera(self):
        shape = (1, 16, 5, 64, 64)
        def encode(vae, clip):
            return torch.full(shape, float(np.mean(clip[..., 2])), dtype=torch.bfloat16)
        def sample(net, active, seed):
            return active
        # A model producing no foreground is a valid scientific failure.
        def empty(vae, latent):
            return np.zeros((17, 512, 512, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp, patch.object(evaluate.network, "encode_clip", side_effect=encode), patch.object(evaluate.network, "sample", side_effect=sample) as sampler, patch.object(evaluate.network, "decode_clip", side_effect=empty):
            run = Path(tmp)
            net = SimpleNamespace(vae=None)
            with patch.object(evaluate.geometry, "read_mesh", side_effect=OSError("offline GT")):
                with self.assertRaisesRegex(OSError, "offline GT"):
                    evaluate.prediction(run, run / "correct", net, 358, 358, "w", "p")
            correct = evaluate.prediction(run, run / "correct", net, 358, 358, "w", "p")
            mismatch = evaluate.prediction(run, run / "mismatched", net, 358, 3538, "w", "p")
            self.assertEqual(sampler.call_count, 2)
            self.assertEqual(correct["status"], "failed")
            self.assertEqual(mismatch["pred_precision_030"], 0)
            self.assertEqual(correct["seed"], mismatch["seed"])
            self.assertGreater(mismatch["condition_latent_mean_abs_delta"], 0)
            self.assertEqual(run_data.load_json(run / "correct/358/camera.json"),
                             run_data.load_json(run / "mismatched/358/camera.json"))


if __name__ == "__main__":
    unittest.main()
