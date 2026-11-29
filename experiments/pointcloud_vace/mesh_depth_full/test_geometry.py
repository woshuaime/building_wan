"""CPU checks for calibration, observed-only construction and failure-sensitive meshing."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.pointcloud_vace.mesh_depth_full import gate, geometry as g


def house():
    v = np.array([[0, 0, 0], [6, 0, 0], [6, 4, 0], [0, 4, 0],
                  [0, 0, 3], [6, 0, 3], [6, 4, 3], [0, 4, 3]], dtype=float)
    f = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
                  [4, 5, 6], [4, 6, 7], [0, 2, 1], [0, 3, 2]])
    return v + [475000, 6500000, 2], f


class GeometryTests(unittest.TestCase):
    def test_floor_allowance_and_calibration(self):
        v, _ = house()
        roof_only = v[4:]
        rig = g.make_cameras(roof_only)
        lo, hi = roof_only.min(0), roof_only.max(0)
        lo[2] = hi[2] - 3.6
        radius = 1.12 * np.linalg.norm(hi - lo) / 2
        orbit = radius / np.sin(np.radians(22.5))
        np.testing.assert_allclose(rig.origin, (lo + hi) / 2)
        np.testing.assert_allclose([rig.near, rig.far], [orbit - radius, orbit + radius])
        self.assertAlmostEqual(rig.K[0, 0], 256 / np.tan(np.radians(22.5)))
        np.testing.assert_array_equal(rig.extrinsics[0], rig.extrinsics[-1])
        eye = -rig.local_extrinsics[0, :3, :3].T @ rig.local_extrinsics[0, :3, 3]
        self.assertAlmostEqual(eye[2] / np.linalg.norm(eye), np.sin(np.radians(25)))
        for local, world in zip(rig.local_extrinsics, rig.extrinsics):
            np.testing.assert_allclose((v - rig.origin) @ local[:3, :3].T + local[:3, 3],
                                       v @ world[:3, :3].T + world[:3, 3], atol=2e-9)

    def test_depth_precision_world_obj_and_loop(self):
        v, f = house()
        r = g.make_cameras(v)
        d = g.render_mesh(v, f, r)
        a = g.encode_depth(d, r)
        self.assertEqual(a.dtype, np.float32)
        self.assertGreater(len(np.unique(a[0, ..., 0])), 255)
        self.assertTrue(np.array_equal(d[0], d[-1]))
        self.assertTrue(np.array_equal(a[..., 0], a[..., 1]))
        np.testing.assert_allclose(g.decode_depth(a, r), d, atol=4e-6)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "world.obj"
            g.write_obj(p, v, f)
            w, faces = g.read_mesh(p)
            self.assertEqual(len(faces), len(f))
            np.testing.assert_array_equal(w, np.unique(v, axis=0))

    def test_local_mesh_preserves_gap_and_original_vertices(self):
        xx, yy = np.meshgrid(np.arange(7) / 5, np.arange(7) / 5)
        patch = np.stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)), axis=1)
        raw = np.vstack((patch, patch + [4, 0, 0]))
        v, f = g.conservative_mesh(raw)
        self.assertGreater(len(f), 0)
        self.assertLessEqual(np.ptp(v[f, 0], axis=1).max(), .5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "only.xyz"
            np.savetxt(path, raw)
            obs = g.prepare_observation(path)
            np.testing.assert_array_equal(raw, obs.points)
            self.assertTrue(all(len(a) > 0 for a in obs.visible_points))
            np.testing.assert_equal(obs.video[-1], obs.video[0])

    def test_donor_identity_and_target_camera(self):
        xx, yy = np.meshgrid(np.arange(7) / 5, np.arange(7) / 5)
        points = np.c_[xx.ravel(), yy.ravel(), .2 * xx.ravel()] + [475000, 6500000, 3]
        different = points.copy()
        different[:, 0] += (yy.ravel() > .7) * .3
        different = (different - different[0]) * 1.7 + [480000, 6550000, 15]
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.xyz", Path(tmp) / "b.xyz"
            np.savetxt(a, points)
            np.savetxt(b, different)
            target = g.prepare_observation(a)
            original = g.prepare_donor(a, target.cameras)
            mismatched = g.prepare_donor(b, target.cameras)
            np.testing.assert_array_equal(original.video, target.video)
            self.assertIs(mismatched.cameras, target.cameras)
            self.assertFalse(np.array_equal(mismatched.video, target.video))
            dv, df = g.conservative_mesh(different)
            donor = g.make_cameras(different)
            ratio = (target.cameras.far - target.cameras.near) / (donor.far - donor.near)
            np.testing.assert_allclose(mismatched.vertices, (dv - donor.origin) * ratio + target.cameras.origin)
            np.testing.assert_array_equal(df, mismatched.faces)

    def test_tsdf_ignores_duplicate_last_frame_and_preserves_world(self):
        v, f = house()
        r = g.make_cameras(v)
        d = g.render_mesh(v, f, r)
        mesh = g.fuse_tsdf(d, r)
        d[-1] = 0
        again = g.fuse_tsdf(d, r)
        # Open3D hash traversal can change vertex order; check the geometry and the face count.
        key = lambda a: a[np.lexsort(a.T[::-1])]
        np.testing.assert_allclose(key(mesh[0]), key(again[0]))
        self.assertEqual(len(mesh[1]), len(again[1]))
        self.assertLess(np.linalg.norm(np.median(mesh[0], axis=0) - r.origin), 3)
        result = gate.assess_surface((v, f), mesh, r, d)
        self.assertTrue(result["passed"], result)

    def test_offset_and_hidden_false_wall_are_rejected(self):
        v, f = house()
        r = g.make_cameras(v)
        d = g.render_mesh(v, f, r)
        # Shift just the +X wall outward. Shared observation and GT calibration are fixed.
        moved = v.copy()
        moved[[1, 2, 5, 6], 0] += .75
        failure = gate.assess_surface((v, f), (moved, f), r, d)
        self.assertFalse(failure["passed"])
        self.assertTrue(any(w["median_signed_offset_m"] is not None and
                            w["median_signed_offset_m"] > .70 for w in failure["majors"]))
        inside_wall = v[[0, 3, 7, 4]] + [3, 0, 0]
        extra = np.vstack((f, [[8, 9, 10], [8, 10, 11]]))
        hallucinated = gate.assess_surface((v, f), (np.vstack((v, inside_wall)), extra), r, d)
        self.assertGreater(hallucinated["false_wall_fraction"], gate.MAX_FALSE_WALL)
        self.assertFalse(hallucinated["passed"])


if __name__ == "__main__":
    unittest.main()
