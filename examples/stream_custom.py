"""Example: universal frame-by-frame streaming loop for Isaac Lab, ManiSkill, Sapien, PyBullet, or custom sims."""
import time
import numpy as np
from robotdlss_rt import RobotDLSS


def main():
    model = RobotDLSS.from_pretrained()  # default: speed="balanced"
    ref_img = np.full((384, 384, 3), 140, dtype=np.uint8)  # replace with your reference photo or refs/ dir

    session = model.stream(references=ref_img, fovy=60.0, convention="opengl")
    sim_rgb = np.full((384, 384, 3), 128, dtype=np.uint8)
    sim_depth = np.full((384, 384), 1.5, dtype=np.float32)
    c2w = np.eye(4, dtype=np.float64)

    # Warmup first few frames so CUDAGraphs capture
    for _ in range(3):
        _ = session.step(sim_rgb, depth=sim_depth, cam_to_world=c2w)
    session.reset()

    t0 = time.perf_counter()
    for _ in range(50):
        real_rgb = session.step(sim_rgb, depth=sim_depth, cam_to_world=c2w)  # (512, 512, 3) uint8
        # For GPU-resident RL policies (zero CPU copy):
        # real_gpu = session.step_tensor(sim_rgb, depth=sim_depth, cam_to_world=c2w)
    fps = 50.0 / (time.perf_counter() - t0)
    print(f"Live T=1 streaming: {real_rgb.shape} {real_rgb.dtype} at {fps:.1f} FPS")
    session.close()


if __name__ == "__main__":
    main()
