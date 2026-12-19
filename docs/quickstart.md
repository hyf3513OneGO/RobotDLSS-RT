# Quickstart

## 1. Install

RobotDLSS-RT imports the base trunk and input-packing primitives from upstream [`allenai/RobotDLSS`](https://github.com/allenai/RobotDLSS).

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

Verify the installation (CPU-only, no weights needed):

```bash
python -m unittest discover -s tests -v
```

## 2. Choose a weight tier

All three tiers are hosted on HuggingFace Hub at [`HUANGYIFEI/RobotDLSS-RT`](https://huggingface.co/HUANGYIFEI/RobotDLSS-RT) as pickle-free `safetensors` + `config.json` and download automatically on first use:

| tier | download size | RTX 4090 live `T=1` FPS | peak VRAM | when to use |
|---|---|---|---|---|
| `30fps` | 2.18 GB | 34–36 FPS | 2.1–2.2 GB | highest visual fidelity and moving cameras |
| `50fps` | 1.56 GB | 50–54 FPS | 1.5–1.6 GB | balanced daily default (only −0.84 dB vs `30fps`) |
| `100fps` | 1.14 GB | 89–100 FPS | 1.0–1.1 GB | high-FPS teleop, Isaac Lab / RL rollouts, low VRAM |

```python
from robotdlss_rt import RobotDLSS

model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="50fps")
```

To use pre-downloaded local weights (or run offline), pass the local tier folder (`30fps/`, `50fps/`, `100fps/`), a `model.safetensors` file, or a legacy `.pt` bundle — or set `ROBOTDLSS_RT_BUNDLE`:

```bash
export ROBOTDLSS_RT_BUNDLE=/path/to/50fps
```

## 3. Benchmark your GPU

```bash
robotdlss-rt bench --model HUANGYIFEI/RobotDLSS-RT --tier 50fps
```

First-time warm-up (`torch.compile` + CUDA graph capture) takes ~45–75 seconds on RTX 4090; subsequent frames run at steady-state speed.

## 4. Render an offline clip

You can test with the upstream example clip (`lab_clip`):

```bash
hf download allenai/RobotDLSS examples/lab_clip.tar --local-dir .
tar xf examples/lab_clip.tar -C examples/
robotdlss-rt render examples/lab_clip -o out/lab_clip --model HUANGYIFEI/RobotDLSS-RT --tier 50fps
```

Or from Python:

```python
from robotdlss_rt import RobotDLSS, View

model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="50fps")
out = model.render(
    views=[View(rgb=rgb, depth=depth, focal=fx, cam_to_world=c2w, static=True, name="front")],
    references="ref0.jpg",    # single photo OR refs.json folder
    fps=15,
    convention="opengl",      # or "opencv"
)
frames = out["front"]         # (T, 512, 512, 3) uint8
```

## 5. Next steps

- Live mounting in MuJoCo, Isaac Sim / Isaac Lab, or Gymnasium: [simulators.md](simulators.md)
- Reference photos, depth, and camera pose conventions: [inputs-and-references.md](inputs-and-references.md)
- Full Python API reference: [python-api.md](python-api.md)
