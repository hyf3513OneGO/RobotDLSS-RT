"""Example: wrap any Gymnasium / Gym / RL environment with live photorealistic 512x512 RGB."""
import numpy as np
from robotdlss_rt import RobotDLSS


class DummySimEnv:
    """Minimal Gymnasium-like environment returning dict observations with rgb/depth/cam_to_world."""

    def reset(self):
        return self._obs(), {}

    def step(self, action):
        return self._obs(), 0.0, False, False, {}

    def _obs(self):
        return {
            "rgb": np.full((384, 384, 3), 128, dtype=np.uint8),
            "depth": np.full((384, 384), 1.5, dtype=np.float32),
            "cam_to_world": np.eye(4, dtype=np.float64),
        }


def main():
    model = RobotDLSS.from_pretrained()  # default: speed="balanced"
    ref_img = np.full((384, 384, 3), 140, dtype=np.uint8)  # replace with your reference photo or refs/ dir

    env = model.wrap_gym(DummySimEnv(), references=ref_img, fovy=60.0)
    obs, _ = env.reset()
    print("reset obs['rgb']:", obs["rgb"].shape, obs["rgb"].dtype)

    for step in range(10):
        obs, reward, terminated, truncated, info = env.step(None)
    print("final obs['rgb']:", obs["rgb"].shape, obs["rgb"].dtype)
    env.close()


if __name__ == "__main__":
    main()
