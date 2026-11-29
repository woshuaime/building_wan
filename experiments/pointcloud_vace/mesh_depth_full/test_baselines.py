"""CPU regressions for withheld geometry, bounded offsets and double layers."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
from experiments.pointcloud_vace.mesh_depth_full import baselines as b, geometry as g


def grid(z):
    side = 9
    k = np.linspace(-1.5, 1.5, side)
    x,y = np.meshgrid(k,k)
    verts = np.column_stack((x.ravel(), y.ravel(), np.full(x.size,z)))
    i = (np.arange(side-1)[:, None]*side + np.arange(side-1)[None]).ravel()
    faces = np.concatenate((np.stack([i,i+1,i+side],1),np.stack([i+1,i+side+1,i+side],1)))
    return verts,faces


def observation():
    v,f = grid(0.)
    size = 96
    extrinsic = np.diag([1., -1., -1., 1.])
    extrinsic[2,3] = 5.
    rig = g.CameraRig(np.zeros(3), np.array([[110.,0,47.5],[0,110.,47.5],[0,0,1.]]),
                      np.tile(extrinsic,(17,1,1)), 2.,8.,.04,size)
    depth = g.render_mesh(v,f,rig)
    return SimpleNamespace(points=v, vertices=v, faces=f, cameras=rig, depth=depth)


class BaselinesTest(unittest.TestCase):
    def test_no_supported_plane_leaves_original_mesh(self):
        obs = observation()
        v,f = grid(.8)
        result = b.calibrated_mesh(obs, g.render_mesh(v,f,obs.cameras), (v,f))
        self.assertFalse(result[2]["accepted"])
        self.assertIs(result[0],v)
        self.assertIs(result[1],f)

    def test_parallel_layers_and_ambiguous_candidate(self):
        v,f = grid(.05)
        obs = observation()
        patches = b._planes(obs.vertices,obs.faces)
        self.assertEqual(len(patches),1)
        raw = b.Surface(v,f)
        labels, matches = b._assign(patches + [replace(patches[0])],raw)
        self.assertEqual(len(matches),2)
        self.assertTrue((labels == -2).all())
        single = b._double_hits(raw,patches,.04)
        double = b.Surface(np.concatenate((v, v + [0.,0.,.22])),
                           np.concatenate((f, f+len(v))))
        self.assertFalse(single.any())
        self.assertTrue(b._double_hits(double,patches,.04).any())

    def test_rigid_offset_reprojects_and_refuses_new_seam(self):
        obs = observation()
        v,f = grid(-.08)
        original = g.render_mesh(v,f,obs.cameras)
        shifted = b.Surface(v,f)
        labels,patches = b._assign(b._planes(obs.vertices,obs.faces),shifted)
        updated = b._shift_depth(original,obs.cameras,shifted,labels,patches)
        common = (updated[0] > 0) & (obs.depth[0] > 0)
        self.assertLess(np.median(abs(updated[0][common] - obs.depth[0][common])),.001)
        self.assertGreater(np.median(abs(original[0][common] - obs.depth[0][common])),.06)
        bad = updated.copy()
        bad[:,28:50,28:50] += .4
        self.assertGreater(b._new_seams(updated,bad,.04),0)

    def test_planar_offset_accepted_after_refusion(self):
        obs = observation()
        v,f = grid(-.08)
        original = g.render_mesh(v,f,obs.cameras)
        raw_mesh = g.fuse_tsdf(original,obs.cameras)
        _,out_faces,report = b.calibrated_mesh(obs,original,raw_mesh)
        self.assertTrue(report["accepted"], report)
        self.assertTrue(len(out_faces))
        self.assertLess(report["after"]["mean_m"],report["before"]["mean_m"])

    def test_half_metre_wall_and_observed_occlusion(self):
        # Rotate the fixture into a vertical world wall. Its camera-z axis is horizontal.
        rotation = np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
        for recess in (False, True):
            obs = observation()
            rig = obs.cameras
            cameras = rig.local_extrinsics.copy()
            cameras[:, :3, :3] = cameras[:, :3, :3] @ rotation.T
            obs.cameras = replace(rig, local_extrinsics=cameras, voxel_size=.04)
            v,f = grid(-.5 if recess else .5)
            if recess:
                # Measured rays through the opening see a farther wall. Moving a
                # continuous predicted plane toward the surrounding support would hide it.
                centres = obs.vertices[obs.faces].mean(1)
                obs.faces = obs.faces[np.max(abs(centres[:, :2]),axis=1) > .50]
                rear = v[np.max(abs(v[:, :2]),axis=1) < .50]
                obs.points = np.concatenate((obs.vertices[np.unique(obs.faces)], rear))
            obs.points, obs.vertices, v = (x @ rotation.T for x in (obs.points, obs.vertices, v))
            d = g.render_mesh(v,f,obs.cameras)
            front = g.render_mesh(obs.vertices,obs.faces,obs.cameras)
            obs.depth = np.where((front == 0) & (d > 0), d, front) if recess else front
            raw = g.fuse_tsdf(d,obs.cameras)
            _,_,report = b.calibrated_mesh(obs,d,raw)
            self.assertAlmostEqual(abs(report["offsets_m"][0]),.5,places=3)
            if recess:
                self.assertFalse(report["accepted"],report)
                self.assertIn("observed rays newly occluded",report["reason"])
            else:
                self.assertTrue(report["accepted"],report)
                self.assertLess(report["after"]["p95_m"],.05)

if __name__ == "__main__":
    unittest.main()
