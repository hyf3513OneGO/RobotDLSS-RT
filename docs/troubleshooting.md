# Troubleshooting

## Offline environments / pre-downloaded weights

Download a tier once on a machine with internet access:

```bash
hf download HUANGYIFEI/RobotDLSS-RT --include "50fps/*" --local-dir ./weights
```

Then run completely offline:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export ROBOTDLSS_RT_BUNDLE=./weights/50fps
```

## First-run warm-up takes 45–75 seconds

On first launch, `torch.compile(..., mode="reduce-overhead")` compiles the FLUX core, TinyEnc-v2, and `SimGuidedRefiner512` and captures CUDA graphs. Set `ROBOTDLSS_RT_CACHE_DIR` to a persistent directory so subsequent runs reuse Inductor and Triton caches:

```bash
export ROBOTDLSS_RT_CACHE_DIR=/path/to/persistent_cache
```

## `transformers` version error

Upstream `robotdlss` requires `transformers < 5` (tested with `4.57.6`). If you see DINOv3 attribute or config errors, pin:

```bash
pip install "transformers>=4.57,<5"
```

## Misaligned camera or warped lighting on moving cameras

Check `convention`:
- MuJoCo and Isaac Sim USD / Isaac Lab `quat_w_opengl`: use `convention="opengl"`.
- ROS / OpenCV / Isaac Lab `quat_w_ros`: use `convention="opencv"`.

Also verify `depth` is **planar z-depth in metres** (e.g. Isaac Lab `distance_to_image_plane`, not Euclidean `distance_to_camera`).

## Background flicker or ghosting after episode reset

Call `session.reset()` (or `renderer.reset()`) whenever the environment resets to a new episode. Without `reset()`, the previous episode's temporal anchor and `TextureLock` buffer remain active.

## Running alongside Isaac Sim on a 24 GB GPU

Use the `100fps` (`~1.0 GB` VRAM) or `50fps` (`~1.6 GB` VRAM) tier so RobotDLSS-RT leaves >20 GB free for Isaac Sim / Isaac Lab scenes and RL policies.
