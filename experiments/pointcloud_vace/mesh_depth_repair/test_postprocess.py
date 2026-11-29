"""CPU regressions and the reproducible frozen three-building P2 diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.pointcloud_vace.mesh_depth_repair import postprocess


def _source_tree():
    return Path(__file__).resolve().parents[3]


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def run_p2_gate():
    from experiments.pointcloud_vace.mesh_depth_full import gate, geometry, run_data
    base = _source_tree() / "outputs/pointcloud_vace/mesh_depth_repair"
    config = {"representation": "P2 metric-depth round trip; one causal 17-frame clip",
              "input_source": str(base / "probe_phase_20261130_023354"),
              "postprocess_source_sha256": _digest(postprocess.__file__),
              "evaluator_source_sha256": _digest(gate.__file__),
              "geometry_source_sha256": _digest(geometry.__file__),
              "thresholds": gate.RULES, "buildings": {}}
    for i in gate.IDS:
        rig = geometry.make_cameras(geometry.read_points(run_data.point_path(i)))
        depth_path = base / "probe_phase_20261130_023354" / f"{i}_p2.npy"
        depth = np.load(depth_path)
        vertices, faces = geometry.fuse_tsdf(depth, rig)
        pv, pf = postprocess.regularize_mesh(vertices, faces, rig)
        # Only the evaluator opens reference geometry or reference depth.
        gt = geometry.read_mesh(run_data.mesh_path(i))
        gt_depth = np.load(base / "diagnosis_20261130_023223" / str(i) / "gt_depth.npy")
        config["buildings"][str(i)] = {
            "decoded_depth_sha256": _digest(depth_path),
            "voxel_m": rig.voxel_size, "original_mesh_vertices": len(vertices),
            "original_mesh_triangles": len(faces), **gate.assess_surface(gt, (pv, pf), rig, gt_depth),
        }
    config["passed"] = all(row["passed"] for row in config["buildings"].values())
    return config


class TestPlanarProjection(unittest.TestCase):
    def test_empty_and_bad_input(self):
        rig = SimpleNamespace(voxel_size=.1)
        empty = np.empty((0, 3))
        v, f = postprocess.regularize_mesh(empty, empty.astype(int), rig)
        self.assertEqual(v.shape, (0, 3))
        self.assertEqual(f.shape, (0, 3))
        with self.assertRaisesRegex(ValueError, "index"):
            postprocess.regularize_mesh(np.zeros((3, 3)), np.array([[0, 3, 1]]), rig)

    def test_disconnected_supported_patches_and_no_new_triangles(self):
        rig = SimpleNamespace(voxel_size=.09)
        h, z = np.meshgrid(np.linspace(0., 2., 25), np.linspace(0., 1.5, 19))
        small_noise = .035*np.cos(9*h)*np.sin(11*z)
        first = np.column_stack((h.ravel(), small_noise.ravel(), z.ravel()))
        other = first.copy()
        other[:, :2] = np.column_stack((first[:, 0]*.97, first[:, 1]+first[:, 0]*.24))
        other[:, 0] += 4.
        vertices = np.vstack((first, other))
        upper = np.arange(h.size).reshape(h.shape)[:-1, :-1].ravel()
        ncol = h.shape[1]
        tris = np.vstack((np.stack((upper, upper+1, upper+ncol), axis=1),
                          np.stack((upper+1, upper+1+ncol, upper+ncol), axis=1)))
        faces = np.vstack((tris, tris + len(first)))
        world_origin = np.array([472561., 6535071., -3.54])
        new_vertices, new_faces = postprocess.regularize_mesh(vertices+world_origin, faces, rig)
        loc = new_vertices-world_origin
        np.testing.assert_array_equal(new_faces, faces)
        self.assertEqual(len(vertices), len(new_vertices))
        self.assertLess(np.max(loc[:len(first), 0]), 3.)
        self.assertGreater(np.min(loc[len(first):, 0]), 3.)
        self.assertLess(np.std(loc[:len(first), 1]), np.std(first[:, 1]) / 2)
        present, face_again = postprocess.regularize_mesh(vertices+world_origin, faces, rig)
        np.testing.assert_array_equal(present, new_vertices)
        np.testing.assert_array_equal(face_again, new_faces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--p2-report", type=Path)
    args, rest = parser.parse_known_args()
    if args.p2_report:
        report = run_p2_gate()
        args.p2_report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        print("passed" if report["passed"] else "failed", args.p2_report)
    else:
        unittest.main(argv=["unittest", *rest])
