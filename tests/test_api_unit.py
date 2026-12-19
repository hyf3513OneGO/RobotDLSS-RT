"""Fast CPU unit tests for RobotDLSS-RT public API & adapters (works with unittest or pytest; no GPU/weights required)."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from robotdlss_rt import GymWrapper, MuJoCoHook, MuJoCoRenderer, RobotDLSS, SPEEDS, TIERS
from robotdlss_rt.api import _load_safetensors_bundle, _prepare_refs_dir, _resolve_and_load, _to_opengl


class TestRobotDLSSRTUnit(unittest.TestCase):
    def test_public_exports_and_speeds(self):
        self.assertEqual(SPEEDS, ("balanced", "fast"))
        self.assertEqual(TIERS, ("30fps", "50fps", "100fps"))
        self.assertIs(MuJoCoHook, MuJoCoRenderer)
        for attr in ("from_pretrained", "attach_mujoco", "wrap_gym", "stream", "render", "render_clip"):
            self.assertTrue(hasattr(RobotDLSS, attr), f"Missing RobotDLSS.{attr}")

    def test_to_opengl_convention(self):
        c = np.eye(4, dtype=np.float64)
        gl = _to_opengl(c, T=3, convention="opengl")
        self.assertEqual(gl.shape, (3, 4, 4))
        self.assertTrue(np.allclose(gl[0], np.eye(4)))

        cv = _to_opengl(c, T=2, convention="opencv")
        expected = np.diag([1.0, -1.0, -1.0, 1.0])
        self.assertTrue(np.allclose(cv[0], expected))

        with self.assertRaises(ValueError):
            _to_opengl(c, T=1, convention="invalid")

    def test_prepare_refs_dir_no_double_flip(self):
        tmp = Path(tempfile.mkdtemp(prefix="robotdlss_rt_unit_"))
        try:
            ref_img = np.zeros((64, 64, 3), dtype=np.uint8)
            c2w_cv = np.eye(4, dtype=np.float64)
            c2w_cv[0, 3] = 1.25
            ref_dir, owned = _prepare_refs_dir(ref_img, tmp, ref_c2w=c2w_cv, ref_fovy=60.0, convention="opencv")
            doc = json.loads((Path(ref_dir) / "refs.json").read_text())
            stored = np.asarray(doc["refs"][0]["c2w"])
            # Must preserve raw OpenCV matrix so refcam.parse() flips it exactly once
            self.assertTrue(np.allclose(stored, c2w_cv))
            if owned is not None:
                shutil.rmtree(owned, ignore_errors=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_gym_wrapper_mock_reset_and_step(self):
        class _FakeSession:
            def __init__(self):
                self.resets = 0
                self.steps = 0

            def reset(self):
                self.resets += 1

            def step(self, rgb, depth=None, cam_to_world=None, ids=None):
                self.steps += 1
                return np.full((512, 512, 3), 77, dtype=np.uint8)

            def close(self):
                pass

        class _FakeModel:
            def stream(self, *args, **kwargs):
                return _FakeSession()

        class _FakeEnv:
            def reset(self):
                return {"rgb": np.zeros((64, 64, 3), dtype=np.uint8)}, {"ok": True}

            def step(self, action):
                return {"rgb": np.zeros((64, 64, 3), dtype=np.uint8)}, 1.0, False, False, {}

        w = GymWrapper(_FakeEnv(), _FakeModel(), np.zeros((64, 64, 3), dtype=np.uint8))
        obs, info = w.reset()
        self.assertEqual(obs["rgb"].shape, (512, 512, 3))
        self.assertEqual(int(obs["rgb"][0, 0, 0]), 77)
        self.assertTrue(info["ok"])
        obs2, rew, term, trunc, _ = w.step(0)
        self.assertEqual(obs2["rgb"].shape, (512, 512, 3))
        self.assertEqual(rew, 1.0)
        self.assertEqual(w.session.resets, 1)
        self.assertEqual(w.session.steps, 2)
        w.close()

    def test_safetensors_bundle_roundtrip_and_tier_validation(self):
        import torch
        from safetensors.torch import save_file

        with self.assertRaises(ValueError):
            _resolve_and_load("HUANGYIFEI/RobotDLSS-RT", tier="999fps")

        tmp = Path(tempfile.mkdtemp(prefix="robotdlss_rt_st_"))
        try:
            tdir = tmp / "50fps"
            tdir.mkdir()
            cfg = {
                "format": "robotdlss-rt-safetensors-v1",
                "tier": "50fps",
                "version": "test",
                "train_step": 1,
                "ss": 384,
                "n_txt": 16,
                "trunk_cfg": {"keep_dino": [0], "keep_blk": [0], "keep_sum": [1], "mlp_dim": 2048},
                "flux_cfg": {"n_tok": 576, "n_d": 4, "n_s": 4, "heads": 20, "mlp_dim": 2560},
                "refiner_cfg": {"ch": [16, 32, 48], "sch": [12, 24, 32]},
                "vae_type": "tiny",
                "vae_config": {"in_channels": 3},
                "default_mode": "quarter_prev",
                "default_use_tiny_vae": True,
                "always_use_refiner": True,
                "fp8_amax": {"double_blocks.0.to_qkv": 1.0},
            }
            (tdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            save_file(
                {
                    "trunk.w": torch.ones(2, 2, dtype=torch.bfloat16),
                    "flux.w": torch.zeros(2, 2, dtype=torch.bfloat16),
                    "tiny_enc.w": torch.ones(1, dtype=torch.float16),
                    "vae_dec.w": torch.ones(1, dtype=torch.float16),
                    "refiner_512.w": torch.ones(1, dtype=torch.float16),
                    "const.bn_mean": torch.zeros(1, 128, 1, 1),
                    "const.bn_std": torch.ones(1, 128, 1, 1),
                    "const.mod_img": torch.zeros(1, 18432, dtype=torch.bfloat16),
                    "const.mod_single": torch.zeros(1, 9216, dtype=torch.bfloat16),
                },
                str(tdir / "model.safetensors"),
            )
            b1, lbl1 = _resolve_and_load(tdir)
            b2, lbl2 = _resolve_and_load(tmp, tier="50fps")
            b3, _ = _resolve_and_load(tdir / "model.safetensors")
            self.assertEqual(b1["ss"], 384)
            self.assertIn("tiny_vae_config", b1)
            self.assertNotIn("half_vae_config", b1)
            self.assertEqual(b2["default_mode"], "quarter_prev")
            self.assertIn("w", b3["trunk_sd"])
            self.assertIn("50fps", lbl1)
            self.assertIn("50fps", lbl2)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
