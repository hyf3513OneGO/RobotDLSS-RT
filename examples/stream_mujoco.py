"""Example: mount RobotDLSS-RT directly onto any live MuJoCo simulation in 3 lines."""
import argparse
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
from robotdlss_rt import RobotDLSS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", required=True, help="Path to MuJoCo XML scene")
    parser.add_argument("--camera", required=True, help="Camera name defined in the XML")
    parser.add_argument("--ref", required=True, help="Reference photo (.png/.jpg) or refs/ directory")
    parser.add_argument("--model", default=None, help="Bundle path or HF Hub repo id (or set ROBOTDLSS_RT_BUNDLE)")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--out", default="mujoco_robotdlss_rt_out.png", help="Save last rendered frame here")
    args = parser.parse_args()

    mj_model = mujoco.MjModel.from_xml_path(args.xml)
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)

    dlss = RobotDLSS.from_pretrained(args.model)  # default: speed="balanced"
    renderer = dlss.attach_mujoco(mj_model, camera=args.camera, references=args.ref)

    renderer.reset()
    t0 = time.perf_counter()
    real_rgb = None
    for _ in range(args.steps):
        mujoco.mj_step(mj_model, mj_data)
        real_rgb = renderer.render(mj_data)  # (512, 512, 3) uint8

    fps = args.steps / (time.perf_counter() - t0)
    print(f"Rendered {args.steps} live MuJoCo frames at {fps:.1f} FPS (physics + EGL + RobotDLSS-RT)")
    if real_rgb is not None:
        cv2.imwrite(args.out, cv2.cvtColor(real_rgb, cv2.COLOR_RGB2BGR))
        print(f"Saved sample frame -> {args.out}")
    renderer.close()


if __name__ == "__main__":
    main()
