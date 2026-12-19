"""End-to-end GPU verification for RobotDLSS-RT (runs when CUDA + ROBOTDLSS_RT_BUNDLE are available)."""
from __future__ import annotations

import os
import time
import unittest

import numpy as np
import torch

from robotdlss_rt import RobotDLSS, View


@unittest.skipIf(
    (not torch.cuda.is_available()) or (not os.environ.get("ROBOTDLSS_RT_BUNDLE")),
    "Requires CUDA GPU and ROBOTDLSS_RT_BUNDLE pointing to fast_robotdlss_512_bundle.pt",
)
class TestRobotDLSSRTGpuE2E(unittest.TestCase):
    def test_e2e_balanced_stream_render_and_wrappers(self):
        model = RobotDLSS.from_pretrained()  # default: "balanced"
        self.assertEqual(model.speed, "balanced")

        rng = np.random.default_rng(42)
        ref = rng.integers(0, 255, (384, 384, 3), dtype=np.uint8)
        rgbs = rng.integers(0, 255, (6, 384, 384, 3), dtype=np.uint8)
        deps = np.full((6, 384, 384), 1.5, dtype=np.float32)
        c2ws = np.repeat(np.eye(4, dtype=np.float64)[None], 6, axis=0)

        # 1. Batch render()
        out, info = model.render(
            [View(rgb=rgbs, depth=deps, focal=332.5, cam_to_world=c2ws, name="front")],
            ref,
            fps=10,
            convention="opengl",
            return_info=True,
        )
        self.assertEqual(out["front"].shape, (6, 512, 512, 3))
        self.assertEqual(out["front"].dtype, np.uint8)
        self.assertEqual(info["frames"], 6)

        # 2. Live T=1 stream()
        session = model.stream(ref, fovy=60.0, convention="opengl")
        for i in range(4):
            f = session.step(rgbs[i], depth=deps[i], cam_to_world=c2ws[i])
            self.assertEqual(f.shape, (512, 512, 3))
            self.assertEqual(f.dtype, np.uint8)
        session.reset()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(16):
            t_u8 = session.step_tensor(rgbs[i % 6], depth=deps[i % 6], cam_to_world=c2ws[i % 6])
            self.assertEqual(tuple(t_u8.shape), (3, 512, 512))
            self.assertEqual(t_u8.dtype, torch.uint8)
            self.assertTrue(t_u8.is_cuda)
        torch.cuda.synchronize()
        fps = 16.0 / (time.perf_counter() - t0)
        self.assertGreater(fps, 20.0, f"Unexpectedly slow live T=1 streaming: {fps:.1f} FPS")
        session.close()

        # 3. One-line wrap_gym()
        class _Env:
            def reset(self):
                return {"rgb": rgbs[0], "depth": deps[0], "cam_to_world": c2ws[0]}, {}

            def step(self, a):
                return {"rgb": rgbs[1], "depth": deps[1], "cam_to_world": c2ws[1]}, 0.0, False, False, {}

        wenv = model.wrap_gym(_Env(), references=ref, fovy=60.0)
        obs, _ = wenv.reset()
        obs2, *_ = wenv.step(None)
        self.assertEqual(obs["rgb"].shape, (512, 512, 3))
        self.assertEqual(obs2["rgb"].shape, (512, 512, 3))
        wenv.close()

        # 4. One-line attach_isaac() with GPU Isaac Lab camera tensor
        import types

        rgb_gpu = torch.from_numpy(rgbs[:2]).cuda()
        rgba_gpu = torch.cat([rgb_gpu, torch.full((2, 384, 384, 1), 255, dtype=torch.uint8, device="cuda")], dim=-1)
        dep_gpu = torch.from_numpy(deps[:2]).cuda().unsqueeze(-1)
        lab_cam = types.SimpleNamespace(
            data=types.SimpleNamespace(
                output={"rgb": rgba_gpu, "distance_to_image_plane": dep_gpu},
                pos_w=torch.zeros((2, 3), device="cuda"),
                quat_w_opengl=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2, device="cuda"),
                intrinsic_matrices=torch.tensor([[[332.5, 0.0, 192.0], [0.0, 332.5, 192.0], [0.0, 0.0, 1.0]]] * 2, device="cuda"),
            )
        )
        isaac_r = model.attach_isaac(lab_cam, references=ref, env_index=0)
        isaac_r.reset()
        real_np = isaac_r.render()
        real_t = isaac_r.render_tensor()
        self.assertEqual(real_np.shape, (512, 512, 3))
        self.assertEqual(tuple(real_t.shape), (3, 512, 512))
        self.assertTrue(real_t.is_cuda)
        isaac_r.close()
        model.release()


if __name__ == "__main__":
    unittest.main()
