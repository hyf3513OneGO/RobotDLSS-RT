"""Fast CPU unit tests for RobotDLSS-RT public API & adapters (works with unittest or pytest; no GPU/weights required)."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from robotdlss_rt import GymWrapper, MuJoCoHook, MuJoCoRenderer, RobotDLSS, SPEEDS
from robotdlss_rt.api import _prepare_refs_dir, _to_opengl


class TestRobotDLSSRTUnit(unittest.TestCase):
    def test_public_exports_and_speeds(self):
        self.assertEqual(SPEEDS, ("balanced", "fast"))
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


if __name__ == "__main__":
    unittest.main()
