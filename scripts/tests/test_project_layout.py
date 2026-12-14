"""Exercise uploads, run isolation and final delivery without a model or GPU."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import project_layout as layout
import publish_results as delivery


class ProjectLayoutTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.run = layout.create_run("pointcloud", "walls", "case", self.root)
        self.report = self.root / "docs/reports/墙面.md"
        self.report.parent.mkdir(parents=True)
        self.report.write_text("# 结果\n[视频](../../runs/pointcloud/walls/case/preview.mp4)\n"
                               "[日志](../../logs/private.log)\n[外链](https://example.com/)\n",
                               encoding="utf-8")
        (self.run / "preview.mp4").write_bytes(b"test media")
        self.spec = dict(category="三维补全", name="墙面", report="docs/reports/墙面.md",
                         files={"视频/原始.mp4": "runs/pointcloud/walls/case/preview.mp4"})

    def test_fresh_run_claims_no_existing_run(self):
        for name in ["logs", "cache", "checkpoints"]:
            self.assertEqual((self.run / name).resolve(), self.root / name / "pointcloud/walls/case")
        with self.assertRaises(FileExistsError):
            layout.create_run("pointcloud", "walls", "case", self.root)
        with self.assertRaises(ValueError):
            layout.create_run("pointcloud", "../bad", "case", self.root)
        self.assertFalse((self.root / "outputs").exists())

    def test_nested_inbox_requires_disambiguation_and_leaves_originals(self):
        files = [self.root / "upload" / name / "source.zip" for name in ["one", "two"]]
        for path in files:
            path.parent.mkdir(parents=True)
            path.write_bytes(path.parent.name.encode())
        with self.assertRaises(ValueError):
            layout.uploaded_file("source.zip", project=self.root)
        with self.assertRaises(FileNotFoundError):
            layout.uploaded_file("source.zip", sha256="0" * 64, project=self.root)
        self.assertEqual(layout.uploaded_file("source.zip", sha256=hashlib.sha256(b"two").hexdigest(),
                                              project=self.root), files[1])
        self.assertTrue(all(p.is_file() for p in files))

    def test_only_relocate_legacy_paths_in_memory(self):
        old = {"values": [str(self.root / "outputs/vace/test"), "outputs/三维补全/墙面", 7]}
        original = json.dumps(old)
        result = layout.relocated_paths(old, self.root)
        self.assertEqual(result["values"], [str(self.root / "runs/vace/test"), "outputs/三维补全/墙面", 7])
        self.assertEqual(json.dumps(old), original)

    def test_verify_original_fingerprint_before_rewriting_paths(self):
        config = {"path": "outputs/vace/复核", "steps": 300}
        raw = json.dumps(config, sort_keys=True, ensure_ascii=False).encode()
        config["config_id"] = hashlib.sha256(raw).hexdigest()
        file = self.run / "resolved_config.json"
        file.write_text(json.dumps(config))
        out = layout.verified_run_config(self.run, self.root)
        self.assertEqual(out["path"], "runs/vace/复核")
        self.assertEqual(out["config_id"], config["config_id"])
        self.assertEqual(json.loads(file.read_text()), config)
        file.write_text(json.dumps(out))
        with self.assertRaisesRegex(ValueError, "Frozen configuration changed"):
            layout.verified_run_config(self.run, self.root)

    def test_check_publish_repeat_and_conflict(self):
        target, msg = delivery.publish(self.spec, self.root)
        self.assertEqual(msg, "ready")
        self.assertFalse((self.root / "outputs").exists())
        self.assertEqual(delivery.publish(self.spec, self.root, apply=True), (target, "published"))
        self.assertEqual(delivery.publish(self.spec, self.root, apply=True), (target, "unchanged"))
        report = (target / delivery.REPORT).read_text(encoding="utf-8")
        self.assertNotIn("../../logs", report)
        self.assertIn("[视频](", report)
        self.assertIn("https://example.com/", report)
        self.assertFalse((target / "视频/原始.mp4").is_symlink())
        (self.run / "preview.mp4").write_bytes(b"other")
        with self.assertRaises(FileExistsError):
            delivery.publish(self.spec, self.root, apply=True)
        self.assertEqual((target / "视频/原始.mp4").read_bytes(), b"test media")

    def test_paths_artifact_types_and_symlinks(self):
        for item in ["debug.log", ".tmp/image.png", "a/../../other.mp4", "/other.mp4",
                     "test.pt", "test.zip", "a/b.jpg", "train.json", "a\\b.mp4"]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                delivery.publish(dict(self.spec, files={item: next(iter(self.spec["files"].values()))}),
                                 self.root, apply=True)
        (self.root / "outputs").symlink_to(self.run, target_is_directory=True)
        with self.assertRaises(ValueError):
            delivery.publish(self.spec, self.root, apply=True)

    def test_downloadable_names_and_report_links(self):
        src = next(iter(self.spec["files"].values()))
        for names in [["CON.mp4"], ["a.mp4", "A.mp4"], ["A/x.mp4", "a/y.mp4"],
                      ["实验报告.md/x.mp4"], ["a.mp4/b.mp4", "a.mp4"]]:
            with self.subTest(names=names), self.assertRaises(ValueError):
                delivery.publish(dict(self.spec, files=dict.fromkeys(names, src)), self.root)
        target, _ = delivery.publish(dict(self.spec, note="八栋留出验证"), self.root, apply=True)
        report = (target / delivery.REPORT).read_text(encoding="utf-8")
        self.assertIn("八栋留出验证", report)
        self.assertIn("视频/原始.mp4", report)
        (target / "tmp").mkdir()
        with self.assertRaises(FileExistsError):
            delivery.publish(dict(self.spec, note="八栋留出验证"), self.root, apply=True)

    def test_never_expose_partial_delivery(self):
        with patch.object(delivery.shutil, "copyfile", side_effect=OSError("simulated failure")):
            with self.assertRaises(OSError):
                delivery.publish(self.spec, self.root, apply=True)
        self.assertFalse((self.root / "outputs").exists())
        self.assertFalse(list((self.root / "runs").glob(".publish-*")))
