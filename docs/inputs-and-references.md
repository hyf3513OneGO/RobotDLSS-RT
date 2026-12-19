# Inputs and References

## Simulator Inputs

RobotDLSS-RT accepts the same input formats as upstream `allenai/RobotDLSS`, with both depth and camera poses optional:

| field | shape | dtype | notes |
|---|---|---|---|
| `rgb` | `(H, W, 3)` (streaming) or `(T, H, W, 3)` (`render`) | `uint8` (or CUDA tensor in `step_tensor`) | RGB order `[0, 255]`; resized internally to 384 (`30fps`/`50fps`) or 256 (`100fps`), while the native high-res RGB guides `SimGuidedRefiner512`. |
| `depth` *(optional)* | `(H, W)` or `(T, H, W)` | `float32` | Planar z-depth in **metres** (not Euclidean ray distance). `0`, `inf`, or `nan` are treated as no hit. |
| `cam_to_world` *(optional)* | `(4, 4)` or `(T, 4, 4)` | `float64` / `float32` | Camera-to-world rigid transform. |
| `ids` *(optional)* | `(H, W)` or `(T, H, W)` | `uint8` | Instance segmentation ids: `0` background, `1` robot, `10–254` objects, `255` unknown. |
| `focal` / `fovy` | `float` | — | Vertical focal length in pixels (`focal`) or vertical field of view in degrees (`fovy`). |

### Pure RGB-Only Mode

All three tiers were trained with 30% depth dropout and 20% pose dropout across 14 benchmarks. If your simulator does not provide depth or camera poses, simply pass `depth=None, cam_to_world=None` (as verified on Isaac Sim RoboDojo at 36 / 54 / 100 FPS).

## Camera Conventions

Declare `convention` matching how your `cam_to_world` matrix is defined:

- **`"opengl"`** — `+X` right, `+Y` up, `-Z` forward. Use this for **MuJoCo** (`cam_xmat`, `cam_xpos`) and **Isaac Sim USD / Isaac Lab `quat_w_opengl`**.
- **`"opencv"`** — `+X` right, `+Y` down, `+Z` forward. Use this for **ROS / Isaac Lab `quat_w_ros`**, OpenCV PnP, and standard CV datasets.

Note: `render()` defaults to `convention="opencv"` (matching upstream `allenai/RobotDLSS`), while `stream()` and `MuJoCoRenderer` default to `convention="opengl"`. Always set `convention` explicitly when passing camera poses.

## Reference Photos

`references` accepts any of three formats:

1. **A single image file path** (`"ref0.jpg"`, `"ref0.png"`): quickest way to style a scene.
2. **An `(H, W, 3)` uint8 numpy array**: useful when generating references on the fly.
3. **A folder containing `refs.json`** (full upstream `allenai/RobotDLSS` format, 1 to 8 reference photos with optional camera `K` and `c2w`):

```json
{
  "refs": [
    {
      "file": "ref0.png",
      "kind": "overview",
      "K": [[460.0, 0.0, 256.0], [0.0, 460.0, 256.0], [0.0, 0.0, 1.0]],
      "c2w": [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.2],
        [0.0, 0.0, 0.0, 1.0]
      ]
    }
  ]
}
```

When passing a single image path or numpy array, you can optionally supply `ref_c2w` and `ref_fovy` (or `ref_focal`) if the reference photo was captured from a known camera viewpoint.
