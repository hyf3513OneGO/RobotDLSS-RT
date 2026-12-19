# Python API

All public symbols are exported from `robotdlss_rt`:

```python
from robotdlss_rt import (
    RobotDLSS,
    View,
    StreamSession,
    MuJoCoRenderer,
    IsaacCameraRenderer,
    GymWrapper,
    SPEEDS,
    TIERS,
    load_clip,
    save_clip,
    save_outputs,
)
```

## `RobotDLSS`

### `RobotDLSS.from_pretrained`

```python
RobotDLSS.from_pretrained(
    model: str | Path | None = None,
    *,
    tier: str | None = None,        # "30fps" | "50fps" | "100fps"
    device: str = "cuda",
    speed: str = "balanced",        # "balanced" (honors tier defaults) | "fast"
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> RobotDLSS
```

Resolution order for `model`:
1. `None`: checks `ROBOTDLSS_RT_BUNDLE`, then local `<tier>/model.safetensors`, then downloads from `HUANGYIFEI/RobotDLSS-RT` (default tier `"50fps"`).
2. Local `.safetensors` file or directory containing `model.safetensors` + `config.json` (or `<tier>/` subdirectories).
3. Local legacy `.pt` bundle file.
4. HuggingFace Hub repo ID (e.g. `"HUANGYIFEI/RobotDLSS-RT"`), downloading `<tier>/config.json` and `<tier>/model.safetensors`.

### `model.render`

```python
model.render(
    views: View | Sequence[View],
    references: str | Path | np.ndarray,
    fps: float | None = None,
    times=None,
    short_side: int = 512,
    temporal: bool = True,
    convention: str = "opencv",
    max_refs: int = 8,
    aligned: bool = True,
    infill: bool = True,
    reanchor_every_s: float | None = None,
    return_info: bool = False,
    chunk_size: int = 16,
    ref_c2w: np.ndarray | None = None,
    ref_fovy: float | None = None,
    stabilize: bool = True,
) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict]
```

Returns `{view_name: (T, H, W, 3) uint8}` (or `(res, info)` when `return_info=True`).

### `model.render_clip`

```python
model.render_clip(
    clip_dir: str | Path,
    out_dir: str | Path | None = None,
    max_frames: int = 0,
    video: bool = True,
    **kw,
) -> tuple[dict[str, np.ndarray], dict]
```

Loads a standard upstream `RobotDLSS` clip folder, renders all views, and optionally writes MP4/PNGs to `out_dir`.

### `model.stream`

```python
model.stream(
    references: str | Path | np.ndarray,
    *,
    focal: float | None = None,
    fovy: float | None = None,
    cam_to_world: np.ndarray | None = None,
    convention: str = "opengl",
    static: bool = False,
    name: str = "main",
    max_refs: int = 8,
    short_side: int = 512,
    ref_c2w: np.ndarray | None = None,
    ref_fovy: float | None = None,
    temporal: bool = True,
    stabilize: bool = True,
) -> StreamSession
```

### `model.attach_mujoco` / `model.attach_isaac` / `model.wrap_gym`

- `model.attach_mujoco(mj_model, camera, references, **kwargs) -> MuJoCoRenderer`
- `model.attach_isaac(camera, references, **kwargs) -> IsaacCameraRenderer`
- `model.wrap_gym(env, references, **kwargs) -> GymWrapper`

### `model.release`

Frees cached GPU memory while keeping compiled CUDA graphs loaded.

## `StreamSession`

- `session.step(rgb, depth=None, cam_to_world=None, ids=None, normal=None) -> np.ndarray`: returns `(H_out, W_out, 3)` uint8 numpy array.
- `session.step_tensor(rgb, depth=None, cam_to_world=None, ids=None, normal=None) -> torch.Tensor`: returns `(3, H_out, W_out)` uint8 GPU tensor (zero CPU round-trip when `rgb` is already on CUDA).
- `session.reset()`: clears temporal Anchor/Prev KV and stabilizer state (`<0.01 ms`).
- `session.close()`: cleans up temporary reference directories.

## `MuJoCoRenderer` & `IsaacCameraRenderer`

- `renderer.reset()`
- `renderer.render(mj_data)` *(MuJoCo)* / `renderer.render()` *(Isaac)* -> `(512, 512, 3)` uint8 numpy array
- `renderer.render_tensor()` *(Isaac)* -> `(3, 512, 512)` uint8 CUDA tensor
- `renderer.render_raw_and_real(...)` -> `(sim_rgb, photoreal_rgb)`
- `renderer.close()`
