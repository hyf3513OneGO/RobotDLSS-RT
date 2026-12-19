# Command Line

Installing `robotdlss-rt` registers the `robotdlss-rt` command (equivalent to `python -m robotdlss_rt.cli`).

## `robotdlss-rt render`

Render any standard `RobotDLSS` clip folder to MP4 (default) or PNG frames:

```bash
robotdlss-rt render examples/lab_clip -o out/lab_clip \
  --model HUANGYIFEI/RobotDLSS-RT \
  --tier 50fps
```

Flags:

| flag | default | description |
|---|---|---|
| `clip_dir` | *(required)* | Input clip directory containing views and `refs/`. |
| `-o`, `--out-dir` | *(required)* | Output directory for rendered MP4 / PNG files and metadata. |
| `--model` | `None` | Local `safetensors` directory, legacy `.pt` bundle, or HF Hub repo ID (defaults to `ROBOTDLSS_RT_BUNDLE` or `HUANGYIFEI/RobotDLSS-RT`). |
| `--tier` | `None` | Weight tier when loading from HF Hub or a root folder (`30fps`, `50fps`, `100fps`). |
| `--speed` | `balanced` | `balanced` (honors each tier's built-in defaults) or `fast`. |
| `--device` | `cuda` | PyTorch device string. |
| `--short-side` | `512` | Output short side in pixels. |
| `--max-frames` | `0` | Limit number of frames rendered (`0` = all frames). |
| `--png` | `False` | Write PNG frames instead of MP4 video. |

## `robotdlss-rt bench`

Measure steady-state live `T=1` streaming FPS (`step()` and zero-copy `step_tensor()`) and peak VRAM on your GPU:

```bash
robotdlss-rt bench --model HUANGYIFEI/RobotDLSS-RT --tier 100fps --frames 64
```

Flags:

| flag | default | description |
|---|---|---|
| `--model` | `None` | Local `safetensors` dir, `.pt` bundle, or HF Hub repo ID. |
| `--tier` | `None` | Weight tier (`30fps`, `50fps`, `100fps`). |
| `--speed` | `balanced` | Speed preset. |
| `--device` | `cuda` | PyTorch device string. |
| `--frames` | `64` | Number of steady-state frames timed after warm-up. |
