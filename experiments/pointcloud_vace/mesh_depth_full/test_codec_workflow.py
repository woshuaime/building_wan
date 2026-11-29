"""CPU routing tests for the frozen replacement representation and the native fallback."""
import sys
import tempfile
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from experiments.pointcloud_vace import mesh_depth_repair
from experiments.pointcloud_vace.mesh_depth_full import comparisons, evaluate, gate, geometry, network, run_data, supervisor


class CodecWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.codec = types.ModuleType(mesh_depth_repair.__name__+".codec")
        self.codec.SUPPORTED = {"test-repaired"}
        self.codec.prompt = lambda name: ("metric test", "negative test")
        self.codec.encode = Mock(side_effect=lambda n,v,x,r: torch.full(network.LATENT_SHAPE, float(x.mean()), dtype=torch.bfloat16))
        self.codec.decode = Mock(return_value=np.ones((17,2,2), dtype=np.float32))
        self.codec.reconstruct = Mock(return_value=(np.zeros((3,3)),np.array([[0,1,2]])))
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(sys.modules, {self.codec.__name__: self.codec}))
        self.stack.enter_context(patch.object(mesh_depth_repair, "codec", self.codec, create=True))
        self.tmp = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.run = Path(self.tmp)
        self.name = "test-repaired"

    def test_prompt_source_binding_and_native_fallback(self):
        self.assertEqual(run_data.plan_codec({}),"native")
        self.assertEqual(run_data.codec_prompts("native"),(network.DEFAULT_PROMPT,network.DEFAULT_NEGATIVE_PROMPT))
        self.assertEqual(run_data.codec_prompts(self.name),("metric test","negative test"))
        with self.assertRaises(ValueError):
            run_data.plan_codec({"geometry_codec":"missing"})
        base, active = run_data.sources(), run_data.sources(self.name)
        self.assertTrue(set(base)<set(active))
        self.assertTrue(any("mesh_depth_repair" in k for k in set(active)-set(base)))
        review = dict(score=98, geometry_codec=self.name, source_sha256=active)
        supervisor.verify_review(review,self.name)
        with self.assertRaises(ValueError):
            supervisor.verify_review(review)

    def test_training_target_and_validation_observed_are_isolated(self):
        rig=object()
        obs=types.SimpleNamespace(cameras=rig, depth=np.ones((17,2,2),dtype=np.float32))
        gt_depth=np.ones_like(obs.depth)*2
        with patch.object(geometry,"prepare_observation",return_value=obs), patch.object(
                run_data,"point_path",return_value="measured"), patch.object(
                geometry,"render_mesh",return_value=gt_depth), patch.object(
                geometry,"read_mesh",return_value=(None,None)) as read_gt:
            pair=run_data.training_pair(self.run,358,None,self.name)
            self.assertEqual(read_gt.call_count,1)
            self.assertEqual(pair["active"].float().mean().item(),1.)
            self.assertEqual(pair["target"].float().mean().item(),2.)
            read_gt.side_effect=AssertionError("GT read during validation")
            run_data.observed_latent(self.run,358,None,obs,self.name)
            self.assertEqual(self.codec.encode.call_count,3)
            run_data.observed_latent(self.run,358,None,obs,self.name)
            self.assertEqual(self.codec.encode.call_count,3)
        self.assertFalse(run_data.cache_path(self.run,"training_pair",358).exists())

    def test_crossed_generation_reconstructs_before_gt_opens(self):
        rig=types.SimpleNamespace(K=np.eye(3),extrinsics=np.zeros((17,4,4)),origin=np.zeros(3),
                                  near=1.,far=3.,voxel_size=.05)
        one=types.SimpleNamespace(cameras=rig,depth=np.ones((17,2,2),np.float32),points=np.zeros((4,3)))
        other=types.SimpleNamespace(cameras=rig,depth=one.depth*2)
        with patch.object(evaluate.geometry,"prepare_observation",return_value=one), patch.object(
                evaluate.geometry,"prepare_donor",return_value=other) as donor, patch.object(
                evaluate.network,"sample",side_effect=lambda net,active,seed: active) as sample, patch.object(
                evaluate.geometry,"read_mesh",side_effect=RuntimeError("delayed GT")):
            with self.assertRaisesRegex(RuntimeError,"delayed GT"):
                evaluate.prediction(self.run,self.run/"eval",types.SimpleNamespace(vae=None),
                                    358,3538,"weights","plan",self.name)
            donor.assert_called_once_with(run_data.point_path(3538),rig)
            self.assertEqual(sample.call_args.args[1].mean().item(),2.)
            self.codec.decode.assert_called_once()
            self.codec.reconstruct.assert_called_once()
            self.assertTrue((self.run/"eval/358/prediction.safetensors").exists())
            self.assertTrue((self.run/"eval/358/mesh.ply").exists())

    def test_gate_rejects_native_or_foreign_gate_for_repaired_plan(self):
        from experiments.pointcloud_vace.mesh_depth_full.test_workflow import mock_gate
        run_data.write_json(self.run/"plan.json", {"geometry_codec":self.name})
        mock_gate(self.run, True, 0)
        with self.assertRaisesRegex(ValueError,"different representation"):
            supervisor.verify_gate(self.run)
        for key in ("result","first_vae"):
            path=self.run/f"gate/{key}.json"
            run_data.write_json(path,dict(run_data.load_json(path),geometry_codec=self.name,plan_sha256="wrong"))
        with self.assertRaisesRegex(ValueError,"frozen run plan"):
            supervisor.verify_gate(self.run)

    def test_calibration_uses_identical_reconstruction_in_both_arms(self):
        origin=self.run/"evaluation/update_00032/correct/358"
        run_data.write_json(origin/"metrics.json",{"status":"ok"})
        rig=types.SimpleNamespace(K=np.eye(3),extrinsics=np.zeros((17,4,4)),origin=np.zeros(3),
                                  near=1.,far=3.,voxel_size=.05)
        obs=types.SimpleNamespace(cameras=rig,points=np.zeros((4,3)))
        run_data.write_json(origin/"camera.json",evaluate.camera_record(rig))
        def calibrate(observation,d,mesh,reconstruct=None):
            v,f=reconstruct(d,observation.cameras)
            return v,f,{"accepted":True}
        depth=np.ones((17,2,2),np.float32)
        with patch.object(comparisons,"load_file",return_value={"prediction":torch.zeros(1)}), patch.object(
                geometry,"prepare_observation",return_value=obs), patch.object(
                comparisons.baselines,"poisson_depth",return_value=depth), patch.object(
                comparisons.baselines,"calibrated_mesh",side_effect=calibrate), patch.object(
                geometry,"read_mesh",side_effect=RuntimeError("after calibration")):
            with self.assertRaisesRegex(RuntimeError,"after calibration"):
                comparisons.one(self.run,32,358,None,"plan",self.name)
        self.assertEqual(self.codec.reconstruct.call_count,4)
        self.assertEqual(self.codec.decode.call_count,1)


if __name__=="__main__":
    unittest.main()
