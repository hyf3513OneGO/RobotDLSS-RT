<p>
  <img align="right" src="assets/olab_logo_light.svg#gh-light-mode-only" alt="OLab" height="92">
  <img align="right" src="assets/olab_logo_dark.svg#gh-dark-mode-only" alt="OLab" height="92">
  <img src="assets/robotdlss_rt_logo_light.svg#gh-light-mode-only" alt="RobotDLSS-RT" height="92">
  <img src="assets/robotdlss_rt_logo_dark.svg#gh-dark-mode-only" alt="RobotDLSS-RT" height="92">
</p>

# Real-Time 512 x 512 Sim-to-Real Rendering

RobotDLSS-RT is a distilled real-time sim-to-real renderer built on [allenai/RobotDLSS](https://github.com/allenai/RobotDLSS) that turns simulated robot streams into pixel-aligned 512 x 512 photorealistic frames from 1 to 8 reference photos.
Three standalone `safetensors` tiers (`30fps` / `50fps` / `100fps`) stream live at **34–100 FPS** in **1.0–2.2 GB VRAM** on a single RTX 4090.
Provides native support for **MuJoCo** (`attach_mujoco`) and **NVIDIA Isaac Sim / Isaac Lab** (`attach_isaac`), as well as Gymnasium and custom streaming loops.

[![OLab](assets/badge_olab.svg)](https://github.com/hyf3513OneGO/RobotDLSS-RT) [![MuJoCo](https://img.shields.io/badge/MuJoCo-Native%20Support-1A73E8?style=flat-square)](#mujoco) [![NVIDIA Isaac Sim / Lab](https://img.shields.io/badge/NVIDIA%20Isaac%20Sim%20%2F%20Lab-Native%20Support-76B900?style=flat-square&logo=nvidia&logoColor=white)](#isaac-sim--isaac-lab)

![DLSS OFF vs DLSS ON across LIBERO, RoboTwin 2.0, RoboDojo and BiGym 2.0](assets/teaser_dlss_off_on.jpg)

[Weights (HuggingFace)](https://huggingface.co/HUANGYIFEI/RobotDLSS-RT) | [Docs](#documentation) | [Upstream RobotDLSS](https://github.com/allenai/RobotDLSS) | [Paper](https://arxiv.org/abs/2612.14021) | [Website](https://allenai.github.io/RobotDLSS)

## Use it with your coding agent

Clone this repository, open it in your coding agent and paste:

```text
Read docs/quickstart.md and docs/simulators.md in this repository and mount RobotDLSS-RT onto my MuJoCo / Isaac Sim environment.
```

The docs are plain Markdown, one task per page, with an index in [docs/llms.txt](docs/llms.txt) and the [Documentation](#documentation) table below.

## Install

RobotDLSS-RT imports the base trunk and input-packing primitives from upstream `robotdlss` (not vendored in this repository).

With `uv`:

```bash
git clone https://github.com/hyf3513OneGO/RobotDLSS-RT.git
cd RobotDLSS-RT
uv venv --python 3.12
source .venv/bin/activate
uv pip install "robotdlss @ git+https://github.com/allenai/RobotDLSS"
uv pip install -e ".[mujoco,dev]"
```

With `pip`:

```bash
git clone https://github.com/hyf3513OneGO/RobotDLSS-RT.git
cd RobotDLSS-RT
python3 -m venv .venv && source .venv/bin/activate
pip install "robotdlss @ git+https://github.com/allenai/RobotDLSS"
pip install -e ".[mujoco,dev]"
```

Weights are hosted on HuggingFace Hub as pickle-free `safetensors` + `config.json` ([`HUANGYIFEI/RobotDLSS-RT`](https://huggingface.co/HUANGYIFEI/RobotDLSS-RT)) and downloaded automatically on first use (1.14 to 2.18 GB per tier):

```python
from robotdlss_rt import RobotDLSS

model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="50fps")  # "30fps" | "50fps" | "100fps"
```

You can also pass a local tier directory (`30fps/`, `50fps/`, `100fps/`), a `model.safetensors` path, a legacy `.pt` bundle, or set `ROBOTDLSS_RT_BUNDLE`.

No separate teacher checkpoint or FLUX.2 [klein] 4B download is needed: each tier contains the pruned trunk, source latent encoder, static FP8 FLUX core, distilled VAE decoder and 512 x 512 sim-guided refiner.

## Render

Command line (any upstream RobotDLSS clip folder works, for example the `lab_clip` from `hf download allenai/RobotDLSS examples/lab_clip.tar`):

```bash
robotdlss-rt render examples/lab_clip -o out/lab_clip --model HUANGYIFEI/RobotDLSS-RT --tier 50fps
```

Python (drop-in compatible with `allenai/RobotDLSS`):

```python
from robotdlss_rt import RobotDLSS, View

model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="50fps")
out = model.render(
    views=[View(rgb=rgb, depth=depth, ids=ids, focal=fx, cam_to_world=c2w, static=True, name="front")],
    references="my_clip/refs",       # a folder with refs.json, or a single image path / ndarray
    fps=15,
    convention="opengl",             # or "opencv"
)
frames = out["front"]                # (T, 512, 512, 3) uint8
```

`rgb` is `(T, H, W, 3)` uint8, `depth` is optional `(T, H, W)` planar depth in metres, `ids` is optional `(T, H, W)` uint8 instance ids, and `cam_to_world` is optional `(4, 4)` or `(T, 4, 4)` camera pose. Pure RGB-only inputs (no depth and no camera pose) are supported directly. See [docs/inputs-and-references.md](docs/inputs-and-references.md) and [docs/cli.md](docs/cli.md) for full input and CLI options.

## Live simulator streaming

### MuJoCo

```python
import mujoco
from robotdlss_rt import RobotDLSS

model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="50fps")
renderer = model.attach_mujoco(mj_model, camera="agentview", references="ref0.jpg")

renderer.reset()                         # call on episode reset (<0.01 ms)
for _ in range(500):
    mujoco.mj_step(mj_model, mj_data)
    real_rgb = renderer.render(mj_data)  # (512, 512, 3) uint8
```

### Isaac Sim / Isaac Lab

Works with both Isaac Lab (`isaaclab.sensors.Camera` / `TiledCamera`) and Isaac Sim (`omni.isaac.sensor.Camera` / `isaacsim.sensors.camera.Camera`), automatically reading RGB, optional depth, camera pose and intrinsics:

```python
from robotdlss_rt import RobotDLSS

model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="100fps")
renderer = model.attach_isaac(camera, references="ref0.jpg", env_index=0)

renderer.reset()
for _ in range(500):
    real_rgb = renderer.render()              # (512, 512, 3) uint8 numpy
    # Or zero-copy GPU tensor for Isaac Lab RL / VLA policies:
    # real_chw_u8 = renderer.render_tensor()  # (3, 512, 512) uint8 CUDA tensor
```

### Gymnasium / RL environments

```python
from robotdlss_rt import RobotDLSS

model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="100fps")
env = model.wrap_gym(raw_env, references="ref0.jpg", fovy=50.0)

obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)
```

### Custom simulator loop (Isaac Sim, SAPIEN, ManiSkill, PyBullet)

```python
session = model.stream(references="ref0.jpg", fovy=50.0, convention="opengl")
session.reset()
for _ in range(500):
    real_rgb = session.step(sim_rgb, depth=sim_depth, cam_to_world=c2w)
    # For GPU-resident policies (zero CPU copy):
    # real_chw_u8 = session.step_tensor(sim_rgb, depth=sim_depth, cam_to_world=c2w)
```

During streaming, the pruned trunk runs inside a single bit-exact `torch.cuda.CUDAGraph`, depth normals and Plucker rays are computed on GPU, and a motion-adaptive exposure and texture lock suppresses static-background boiling without ghosting moving robot arms. See [docs/simulators.md](docs/simulators.md) and [docs/python-api.md](docs/python-api.md) for all simulator options.

## DLSS OFF vs DLSS ON

Live 512 x 512 streaming comparisons across all three speed tiers (`DLSS OFF` | `30fps` | `50fps` | `100fps`), with `SimGuidedRefiner512` and motion-adaptive `TextureLock` enabled. Click the MP4 link under each preview for the full 20 FPS H.264 clip.

**Isaac Sim 5.1 + Isaac Lab (Unitree G1 Dex3, live `attach_isaac` with 512 px RGB + depth + pose)** — [full MP4 (0.24 MB)](assets/demo_isaacsim_g1.mp4)

![Isaac Sim 5.1 Unitree G1 DLSS OFF vs 30fps, 50fps and 100fps](assets/demo_isaacsim_g1.webp)

**LIBERO Spatial (MuJoCo, 512 px RGB + metric depth + camera pose)** — [full MP4 (0.40 MB)](assets/demo_libero.mp4)

![LIBERO DLSS OFF vs 30fps, 50fps and 100fps](assets/demo_libero.webp)

**RoboTwin 2.0 (SAPIEN 3, dual AgileX, RGB + camera pose)** — [full MP4 (0.46 MB)](assets/demo_robotwin.mp4)

![RoboTwin 2.0 DLSS OFF vs 30fps, 50fps and 100fps](assets/demo_robotwin.webp)

**RoboDojo (Isaac Sim, pure RGB-only, zero depth / zero pose)** — [full MP4 (0.63 MB)](assets/demo_robodojo.mp4)

![RoboDojo DLSS OFF vs 30fps, 50fps and 100fps](assets/demo_robodojo.webp)

Zoomed crops of small manipulation-critical structures (Franka wrist buttons, cookies box, red-striped plate and RoboDojo 10 px yellow digits `6 5 2 0`), recovered by the paired `SimGuidedRefiner512` without checkerboard artifacts:

![Zoomed detail comparison across DLSS OFF and the three RobotDLSS-RT tiers](assets/tiers_detail_zoom.jpg)

## Speed and weights

Measured on one RTX 4090 through live frame-by-frame `session.step()` (`T=1`, 512 x 512 output, with `SimGuidedRefiner512` and `TextureLock` enabled), after warm-up. PSNR is measured at native 512 x 512 against the 5.15B upstream RobotDLSS teacher across 19 unseen validation clips covering 14 robotics benchmarks.

| tier (`HUANGYIFEI/RobotDLSS-RT`) | size (`safetensors`) | architecture | LIBERO live (512 RGB+Depth+Pose) | RoboTwin 2.0 (RGB+Pose) | RoboDojo (pure RGB) | peak VRAM | 14-bench 512 px PSNR | static `sTD` |
|---|---|---|---|---|---|---|---|---|
| upstream RobotDLSS (teacher, `balanced`, batch) | ~13 GB | 5.15B @ 512 | 2.76 FPS (362 ms) | 2.78 FPS (359 ms) | 2.78 FPS (359 ms) | 19.03–19.05 GB | reference (GT) | 0.70–1.30 |
| [`30fps`](https://huggingface.co/HUANGYIFEI/RobotDLSS-RT/tree/main/30fps) | 2.18 GB | 1.08B @ 384 (10D+8B, 5D+6S, AncPrev, HalfVAE + 0.91M Refiner) | 34.0 FPS (29.4 ms) | 36.1 FPS (27.7 ms) | 36.0 FPS (27.8 ms) | 2.09–2.23 GB | 27.23 dB | 0.31–0.41 |
| [`50fps`](https://huggingface.co/HUANGYIFEI/RobotDLSS-RT/tree/main/50fps) | 1.56 GB | 0.78B @ 384 (8D+6B, 4D+4S, QPrev, TinyVAE + 0.25M Refiner) | 49.5 FPS (20.2 ms) | 54.0 FPS (18.5 ms) | 53.9 FPS (18.6 ms) | 1.55–1.64 GB | 26.39 dB | 0.35–0.41 |
| [`100fps`](https://huggingface.co/HUANGYIFEI/RobotDLSS-RT/tree/main/100fps) | 1.14 GB | 0.57B @ 256 (6D+4B, 3D+4S, AncOnly, TinyVAE + 0.25M Refiner) | 89.1 FPS (11.2 ms) | 100.1 FPS (9.99 ms) | 99.8 FPS (10.0 ms) | 1.00–1.10 GB | 23.57 dB | 0.41–0.47 |

Loading a tier automatically configures the internal grid size (384 or 256), trunk and FLUX depth/width, decoder, refiner channels and default temporal KV mode. First-time warm-up (`torch.compile` + CUDA graph capture) takes 45 to 75 seconds on RTX 4090; subsequent steps run at the steady-state rates above. Run `robotdlss-rt bench --model HUANGYIFEI/RobotDLSS-RT --tier 50fps` to measure throughput on your GPU.

All three tiers are jointly distilled across 14 benchmarks spanning 5 simulation engines (BiGym 2.0, HumanoidBench/HMG, LocoManiLab, LIBERO, RoboTwin 2.0, RoboDojo, RoboCasa, SimplerEnv WidowX and Google, CALVIN, ManiSkill 3, RLBench, ALOHA Sim, Meta-World MT50 and MolmoSpaces) with depth and pose dropout during training.

<details>
<summary>Per-benchmark native 512 x 512 PSNR vs. 5.15B teacher</summary>

| benchmark | `30fps` (1.08B) | `50fps` (0.78B) | `100fps` (0.57B) |
|---|---|---|---|
| SimplerEnv WidowX | 37.65 dB | 36.48 dB | 35.12 dB |
| RoboTwin 2.0 | 35.51 dB | 35.01 dB | 32.88 dB |
| SimplerEnv Google | 34.33 dB | 33.55 dB | 34.87 dB |
| RoboDojo | 32.01 dB | 28.74 dB | 26.55 dB |
| RoboCasa | 31.41 dB | 30.31 dB | 29.00 dB |
| LIBERO (native 512 / eval) | 29.22 / 27.72 dB | 27.70 / 29.88 dB | 24.40 / 27.82 dB |
| MolmoSpaces | 28.55 dB | 29.68 dB | 27.32 dB |
| RLBench | 25.03 dB | 23.50 dB | 16.44 dB |
| Humanoid suite | 23.76 dB | 21.94 dB | 20.28 dB |
| ManiSkill 3 | 23.56 dB | 24.54 dB | 12.55 dB |
| CALVIN | 22.19 dB | 23.55 dB | 17.22 dB |
| Meta-World MT50 | 21.62 dB | 21.45 dB | 20.32 dB |
| ALOHA Sim | 20.53 dB | 19.50 dB | 17.48 dB |
| **mean (14 benchmarks)** | **27.23 dB** | **26.39 dB** | **23.57 dB** |

</details>

## Documentation

| page | what it covers |
|---|---|
| [docs/quickstart.md](docs/quickstart.md) | installation, tier selection, first render and GPU benchmark |
| [docs/simulators.md](docs/simulators.md) | native mounting for MuJoCo, NVIDIA Isaac Sim / Isaac Lab, Gymnasium and custom loops |
| [docs/inputs-and-references.md](docs/inputs-and-references.md) | `View` inputs, depth/pose conventions, pure RGB-only mode and `refs.json` |
| [docs/python-api.md](docs/python-api.md) | exact signatures and return values of all public classes and methods |
| [docs/cli.md](docs/cli.md) | `robotdlss-rt render` and `robotdlss-rt bench` flags and usage |
| [docs/troubleshooting.md](docs/troubleshooting.md) | offline mode, `torch.compile` cache, camera conventions and VRAM tips |
| [docs/llms.txt](docs/llms.txt) | concise documentation index for coding agents |

## Requirements

| item | requirement |
|---|---|
| GPU | one NVIDIA GPU with FP8 tensor core support (Ada Lovelace / Hopper / Blackwell recommended); 1.0 to 2.2 GB VRAM for one camera at 512 x 512 |
| GPUs tested | RTX 4090 (24 GB) |
| OS | Linux |
| Python | 3.10 or newer; 3.12 tested |
| PyTorch | 2.6 or newer with CUDA 12.x |
| Other libraries | `robotdlss` (upstream), `safetensors`, `huggingface_hub`, `diffusers`, `transformers < 5`, `opencv-python`, `numpy` |
| Disk | 1.14 to 2.18 GB per weight tier |

There is no CPU mode for practical use. CPU unit tests (`python -m unittest discover -s tests`) run without a GPU or weight files.

## Repository layout

| path | content |
|---|---|
| `robotdlss_rt/` | public package: `api.py` (`RobotDLSS`, `StreamSession`, GPU `TextureLock`), `_models.py` (multi-tier pruned trunk, single-graph `T=1`, static FP8 FLUX, `SimGuidedRefiner512`), `sim.py` (`MuJoCoRenderer`, `IsaacCameraRenderer`, `GymWrapper`), `cli.py` |
| `docs/` | plain-Markdown documentation (`quickstart`, `simulators`, `inputs-and-references`, `python-api`, `cli`, `troubleshooting`, `llms.txt`) |
| `examples/` | runnable examples for MuJoCo, Isaac Sim / Isaac Lab, Gymnasium, custom streaming loops and offline clip rendering |
| `tests/` | CPU unit tests and GPU end-to-end tests (`7/7` passing across all three weight tiers) |
| `assets/` | DLSS OFF vs ON teaser and three-tier visual comparisons |

## Citation

If you use RobotDLSS-RT in your research, please cite:

```bibtex
@misc{huang2026robotdlssrt,
  title        = {RobotDLSS-RT: Real-Time 512x512 Sim-to-Real Rendering},
  author       = {Huang, Yifei},
  year         = {2026},
  howpublished = {\url{https://github.com/hyf3513OneGO/RobotDLSS-RT}},
  note         = {GitHub repository}
}
```

RobotDLSS-RT is distilled from [RobotDLSS](https://github.com/allenai/RobotDLSS) ([paper](https://arxiv.org/abs/2612.14021)) and builds on its architecture, multi-view ray-attention trunk and teacher model; please also credit the original work.

## Licence and notices

The code in this repository is released under the Apache-2.0 licence; see `LICENSE`.

- Upstream `allenai/RobotDLSS` is required as an external dependency and is not redistributed in this repository. Please follow upstream license terms when using or distributing derived weights.
- The distilled weights derive from a fine-tuned DINOv3 ViT-L backbone (subject to the DINOv3 License) and [FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (Apache-2.0).

DLSS is a trademark of NVIDIA Corporation. This project is not affiliated with or endorsed by NVIDIA.
