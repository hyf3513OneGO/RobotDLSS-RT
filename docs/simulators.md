# Simulator Integration

RobotDLSS-RT runs frame-by-frame (`T=1`) inside a single bit-exact CUDA graph for the trunk and compiled CUDA graphs for the FLUX core and 512 x 512 refiner. Depth normals, Plucker rays, exposure locking, and motion-adaptive texture locking all execute on GPU.

## MuJoCo

Use `model.attach_mujoco(...)` (`MuJoCoRenderer`). It wraps `mujoco.Renderer`, automatically extracts RGB, planar depth, and camera pose (`cam_xmat` / `cam_xpos`, OpenGL convention), and returns 512 x 512 photorealistic RGB:

```python
import mujoco
from robotdlss_rt import RobotDLSS

model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="50fps")
renderer = model.attach_mujoco(
    mj_model,
    camera="agentview",
    references="ref0.jpg",
    width=384,            # simulator capture resolution (output is always 512x512)
    height=384,
    use_depth=True,       # set False for pure RGB-only
    static=True,          # set False for moving head / wrist cameras
)

renderer.reset()          # call at the start of every episode (<0.01 ms)
for _ in range(500):
    mujoco.mj_step(mj_model, mj_data)
    real_rgb = renderer.render(mj_data)  # (512, 512, 3) uint8

    # Optional: capture both raw sim and photoreal side-by-side:
    # sim_rgb, real_rgb = renderer.render_raw_and_real(mj_data)

renderer.close()
```

Optional segmentation / instance ids can be enabled by passing `robot_bodies=[...]`, `object_bodies={name: id}`, or `unmodelled_geoms=[...]`.

## NVIDIA Isaac Sim & Isaac Lab

Use `model.attach_isaac(...)` (`IsaacCameraRenderer`). It requires no `isaacsim` / `isaaclab` import at package load time and automatically detects both APIs:

### Isaac Lab (`isaaclab.sensors.Camera` / `TiledCamera`)

Automatically reads:
- `camera.data.output["rgb"]` (slices `env_index` and drops alpha channel if RGBA)
- Optional depth from `distance_to_image_plane` or `depth` (sanitizes `inf` / `nan` / sky pixels)
- Optional world pose from `pos_w` + `quat_w_opengl` (preferred) or `quat_w_ros`
- Optional intrinsics from `intrinsic_matrices`

```python
from robotdlss_rt import RobotDLSS

model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="100fps")
renderer = model.attach_isaac(
    scene["camera"],
    references="ref0.jpg",
    env_index=0,          # which parallel environment to render
    use_depth=True,
    use_pose=True,
    static=False,         # True if camera is fixed in world frame
)

renderer.reset()
for _ in range(500):
    sim.step()
    scene.update(sim.get_physics_dt())

    # Zero-copy GPU tensor for RL / VLA policies (stays on CUDA):
    real_gpu_chw = renderer.render_tensor()  # (3, 512, 512) uint8 CUDA tensor

    # Or numpy array for logging / visualization:
    # real_rgb = renderer.render()           # (512, 512, 3) uint8 numpy

renderer.close()
```

### Isaac Sim (`omni.isaac.sensor.Camera` / `isaacsim.sensors.camera.Camera`)

Automatically reads `get_rgb()` / `get_rgba()`, optional `get_depth()`, `get_world_pose()`, and `get_vertical_fov()` / `get_intrinsics_matrix()`:

```python
from robotdlss_rt import RobotDLSS

model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="50fps")
renderer = model.attach_isaac(camera, references="ref0.jpg")

renderer.reset()
for _ in range(500):
    world.step(render=True)
    real_rgb = renderer.render()             # (512, 512, 3) uint8
renderer.close()
```

## Gymnasium / RL Environments

Use `model.wrap_gym(...)` (`GymWrapper`) for any Gymnasium (5-tuple `step`) or legacy Gym (4-tuple `step`) environment:

```python
from robotdlss_rt import RobotDLSS

model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="100fps")
env = model.wrap_gym(
    raw_env,
    references="ref0.jpg",
    rgb_key="rgb",                 # key in obs dict (or plain ndarray obs)
    depth_key="depth",             # optional; set None if unavailable
    pose_key="cam_to_world",       # optional; set None if unavailable
    fovy=50.0,
    convention="opengl",
)

obs, info = env.reset()            # automatically resets temporal anchor
obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

For custom observation layouts, pass `extract_fn=lambda obs, info: (rgb, depth, c2w, ids)`.

## Custom Simulators (SAPIEN, ManiSkill, PyBullet, Genesis)

Use `model.stream(...)` directly. Depth and camera pose are optional (pure RGB-only works out of the box):

```python
session = model.stream(
    references="ref0.jpg",
    fovy=50.0,
    convention="opengl",           # or "opencv"
    static=False,
)

session.reset()
for step in range(500):
    real_rgb = session.step(sim_rgb, depth=sim_depth, cam_to_world=c2w)
    # Or zero-copy GPU path (accepts CUDA tensor or numpy):
    # real_gpu_chw = session.step_tensor(sim_rgb_gpu, depth=sim_depth, cam_to_world=c2w)
session.close()
```

## Moving Cameras vs. Static Cameras

- **Static camera** (`static=True`): motion-adaptive `TextureLock` detects static background pixels directly from frame-to-frame simulator RGB stability.
- **Moving camera** (`static=False`): pass `depth` and `cam_to_world` so `TextureLock` performs GPU 3D depth reprojection from frame `t-1` to `t`, keeping static background surfaces consistent while moving without ghosting the robot arm.
- Always call `reset()` on episode boundaries so the temporal anchor refreshes for the new scene state.
