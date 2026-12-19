"""Public drop-in API and real-time simulator streaming session for RobotDLSS-RT.

Drop-in compatible with ``allenai/RobotDLSS``:

    from robotdlss_rt import RobotDLSS, View

    model = RobotDLSS.from_pretrained(speed="fast")       # or "balanced" / "ultra" / "quality"
    out = model.render(
        views=[View(rgb=rgb, depth=depth, focal=fx, cam_to_world=c2w, static=True, name="front")],
        references="my_clip/refs",
        fps=15,
    )
    frames = out["front"]                                 # (T, 512, 512, 3) uint8

Plus real-time frame-by-frame streaming for direct simulator mounting:

    session = model.stream(references="my_clip/refs", fovy=45.0, convention="opengl")
    for step in range(500):
        real_rgb = session.step(sim_rgb, depth=sim_depth, cam_to_world=c2w)
"""
from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_flux2 import Flux2PosEmbed

from robotdlss import View, load_clip, save_clip, save_outputs
from robotdlss._core import batching as R, inputs, packing as IO

from ._models import (
    CalibratedStaticFP8Linear,
    HalfRefinerDecoder512,
    NativeChCatFluxInfer,
    RazorDecoder512,
    SingleGraphT1Trunk,
    TinyEncV2,
    build_trunk_363m,
    install_fast_trunk,
)

# Two clean public speed modes (both 100% every-frame Stride-1 + GPU ExpLock + TextureLock):
#   - "balanced" (default): HalfVAE 12.5M + SimGuidedRefiner512 + every-frame Prev KV (~34-36 FPS, 2.1 GB VRAM)
#   - "fast":               TinyVAE 5.1M + quarter-rate Prev KV (fastest for batch / static cameras, ~44-50 FPS, 1.9 GB VRAM)
_PRESETS = {
    "balanced": ("anc_prev",     False, True,  True,  True),
    "fast":     ("quarter_prev", True,  True,  True,  True),
    # Internal fallback for debugging only (not promoted in SPEEDS)
    "exact":    ("anc_prev",     False, True,  False, False),
}
SPEEDS = ("balanced", "fast")
TIERS = ("30fps", "50fps", "100fps")

_INTERNAL_SIDE = 384
_DEFAULT_REPO_ID = "HUANGYIFEI/RobotDLSS-RT"
_DEFAULT_TIER = "50fps"
_SAFETENSORS_FILENAME = "model.safetensors"
_CONFIG_FILENAME = "config.json"
_BUNDLE_FILENAME = "fast_robotdlss_512_bundle.pt"
_DEFAULT_BUNDLE_REL = Path("nat512_384_cache") / _BUNDLE_FILENAME


def _load_safetensors_bundle(weights_path: Path, config_path: Path) -> dict:
    """Load a pickle-free safetensors + config.json tier bundle into the internal dict layout."""
    import json
    from safetensors.torch import load_file

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    raw_tensors = load_file(str(weights_path), device="cpu")

    trunk_sd: dict[str, torch.Tensor] = {}
    flux_sd: dict[str, torch.Tensor] = {}
    tiny_enc_sd: dict[str, torch.Tensor] = {}
    vae_dec_sd: dict[str, torch.Tensor] = {}
    refiner_sd: dict[str, torch.Tensor] = {}
    consts: dict[str, torch.Tensor] = {}

    for k, v in raw_tensors.items():
        if k.startswith("trunk."):
            trunk_sd[k[6:]] = v
        elif k.startswith("flux."):
            flux_sd[k[5:]] = v
        elif k.startswith("tiny_enc."):
            tiny_enc_sd[k[9:]] = v
        elif k.startswith("vae_dec."):
            vae_dec_sd[k[8:]] = v
        elif k.startswith("refiner_512."):
            refiner_sd[k[12:]] = v
        elif k.startswith("const."):
            consts[k[6:]] = v

    bundle: dict = {
        "ss": int(cfg["ss"]),
        "n_txt": int(cfg["n_txt"]),
        "trunk_cfg": cfg["trunk_cfg"],
        "flux_cfg": cfg["flux_cfg"],
        "refiner_cfg": cfg["refiner_cfg"],
        "default_mode": cfg["default_mode"],
        "default_use_tiny_vae": bool(cfg["default_use_tiny_vae"]),
        "always_use_refiner": bool(cfg.get("always_use_refiner", True)),
        "fp8_amax": cfg.get("fp8_amax", {}),
        "version": cfg.get("version", ""),
        "train_step": int(cfg.get("train_step", 0)),
        "tier": cfg.get("tier", ""),
        "trunk_sd": trunk_sd,
        "flux_sd": flux_sd,
        "tiny_enc_384_sd": tiny_enc_sd,
        "refiner_512_sd": refiner_sd,
        **consts,
    }
    if cfg.get("vae_type") == "tiny":
        bundle["tiny_vae_config"] = cfg["vae_config"]
        bundle["tiny_dec_sd"] = vae_dec_sd
    else:
        bundle["half_vae_config"] = cfg["vae_config"]
        bundle["half_dec_sd"] = vae_dec_sd
    return bundle


def _resolve_and_load(model: str | Path | None, tier: Optional[str] = None) -> tuple[dict, str]:
    """Resolve and load a RobotDLSS-RT tier from safetensors dir/file, HF Hub repo, or legacy .pt bundle."""
    if tier is not None and tier not in TIERS:
        raise ValueError(f"tier {tier!r}: expected one of {TIERS}")

    if model is None:
        env = os.environ.get("ROBOTDLSS_RT_BUNDLE")
        if env and Path(env).exists():
            model = env
        else:
            t_cand = tier or _DEFAULT_TIER
            for base in (Path.cwd(), Path(__file__).resolve().parent.parent):
                st_dir = base / t_cand
                if (st_dir / _SAFETENSORS_FILENAME).is_file() and (st_dir / _CONFIG_FILENAME).is_file():
                    return _load_safetensors_bundle(st_dir / _SAFETENSORS_FILENAME, st_dir / _CONFIG_FILENAME), f"{t_cand}/{_SAFETENSORS_FILENAME}"
                for rel in (Path(_BUNDLE_FILENAME), _DEFAULT_BUNDLE_REL):
                    cand = base / rel
                    if cand.is_file():
                        return torch.load(cand, map_location="cpu", weights_only=False), cand.name
            model = _DEFAULT_REPO_ID

    p = Path(model)
    if p.is_file():
        if p.suffix == ".safetensors":
            cfg_p = p.with_name(_CONFIG_FILENAME)
            if not cfg_p.is_file():
                raise FileNotFoundError(f"Missing {_CONFIG_FILENAME} next to {p}")
            return _load_safetensors_bundle(p, cfg_p), p.name
        return torch.load(p, map_location="cpu", weights_only=False), p.name

    if p.is_dir():
        if (p / _SAFETENSORS_FILENAME).is_file() and (p / _CONFIG_FILENAME).is_file():
            return _load_safetensors_bundle(p / _SAFETENSORS_FILENAME, p / _CONFIG_FILENAME), f"{p.name}/{_SAFETENSORS_FILENAME}"
        t_sub = p / (tier or _DEFAULT_TIER)
        if (t_sub / _SAFETENSORS_FILENAME).is_file() and (t_sub / _CONFIG_FILENAME).is_file():
            return _load_safetensors_bundle(t_sub / _SAFETENSORS_FILENAME, t_sub / _CONFIG_FILENAME), f"{t_sub.name}/{_SAFETENSORS_FILENAME}"
        cand = p / _BUNDLE_FILENAME
        if cand.is_file():
            return torch.load(cand, map_location="cpu", weights_only=False), cand.name
        raise FileNotFoundError(f"No {_SAFETENSORS_FILENAME} or {_BUNDLE_FILENAME} found in {p}")

    # HuggingFace Hub repo ID (e.g. "HUANGYIFEI/RobotDLSS-RT")
    s = str(model)
    if "/" in s and not s.startswith(("/", ".", "~")) and ":" not in s:
        from huggingface_hub import hf_hub_download

        t_name = tier or _DEFAULT_TIER
        cfg_file = Path(hf_hub_download(repo_id=s, filename=f"{t_name}/{_CONFIG_FILENAME}"))
        wt_file = Path(hf_hub_download(repo_id=s, filename=f"{t_name}/{_SAFETENSORS_FILENAME}"))
        return _load_safetensors_bundle(wt_file, cfg_file), f"{s}:{t_name}"

    raise FileNotFoundError(f"RobotDLSS-RT weights not found at {model!r}")


def _to_opengl(c2w: np.ndarray, T: int, convention: str) -> np.ndarray:
    c = np.asarray(c2w, np.float64)
    if c.shape == (4, 4):
        c = np.repeat(c[None], T, 0)
    if c.shape != (T, 4, 4):
        raise ValueError(f"cam_to_world must be (4, 4) or ({T}, 4, 4), got {c.shape}")
    if convention == "opencv":
        c = c.copy()
        c[:, :3, 1] *= -1.0
        c[:, :3, 2] *= -1.0
    elif convention != "opengl":
        raise ValueError(f"convention {convention!r}: expected 'opencv' or 'opengl'")
    return c


def _single_to_opengl(c2w: np.ndarray, convention: str) -> np.ndarray:
    c = np.asarray(c2w, np.float64)
    if c.shape == (1, 4, 4):
        c = c[0]
    if c.shape != (4, 4):
        raise ValueError(f"cam_to_world must be (4, 4), got {c.shape}")
    if convention == "opencv":
        c = c.copy()
        c[:3, 1] *= -1.0
        c[:3, 2] *= -1.0
    elif convention != "opengl":
        raise ValueError(f"convention {convention!r}: expected 'opencv' or 'opengl'")
    return c


def _focal_from_fovy(height: int, fovy_deg: float) -> float:
    return float((height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0))


def _prepare_refs_dir(
    references: Union[str, Path, np.ndarray],
    tmp_root: Path,
    ref_c2w: Optional[np.ndarray] = None,
    ref_fovy: Optional[float] = None,
    ref_focal: Optional[float] = None,
    convention: str = "opengl",
) -> tuple[str, Optional[Path]]:
    """Accept either a folder containing refs.json, a single image file, or an (H, W, 3) uint8 array."""
    import json

    if isinstance(references, (str, Path)):
        p = Path(references)
        if p.is_dir() and (p / "refs.json").is_file():
            return str(p), None
        if p.is_file():
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Failed to read reference image: {p}")
            ref_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            raise FileNotFoundError(f"references {references!r} must be a refs.json directory or an image file")
    elif isinstance(references, np.ndarray):
        ref_rgb = np.asarray(references, dtype=np.uint8)
        if ref_rgb.ndim != 3 or ref_rgb.shape[2] != 3:
            raise ValueError(f"Reference image array must be (H, W, 3) uint8, got {ref_rgb.shape}")
    else:
        raise TypeError(f"Unsupported references type: {type(references).__name__}")

    ref_dir = Path(tempfile.mkdtemp(prefix="robotdlss_rt_ref_", dir=str(tmp_root)))
    cv2.imwrite(str(ref_dir / "ref0.png"), cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2BGR))
    rH, rW = ref_rgb.shape[:2]
    entry: dict = {"file": "ref0.png", "kind": "overview"}
    if ref_c2w is not None:
        # refcam.parse() handles convention -> opengl conversion itself, so store raw c2w here (no double-flip!)
        c2w_arr = np.asarray(ref_c2w, dtype=np.float64)
        if c2w_arr.shape == (1, 4, 4):
            c2w_arr = c2w_arr[0]
        if ref_focal is not None:
            rfx = float(ref_focal)
        elif ref_fovy is not None:
            rfx = _focal_from_fovy(rH, ref_fovy)
        else:
            rfx = _focal_from_fovy(rH, 60.0)
        entry["K"] = [[rfx, 0.0, rW / 2.0], [0.0, rfx, rH / 2.0], [0.0, 0.0, 1.0]]
        entry["c2w"] = c2w_arr.tolist()
    (ref_dir / "refs.json").write_text(json.dumps({"refs": [entry]}))
    return str(ref_dir), ref_dir


def _gpu_normals_from_depth(
    depth: torch.Tensor,
    valid: torch.Tensor,
    xx: torch.Tensor,
    yy: torch.Tensor,
    focal: float,
    silhouette_m: float,
) -> torch.Tensor:
    """Bit-exact GPU equivalent of robotdlss._core.packing.normals_from_depth (~0.04 ms on RTX 4090)."""
    H, W = depth.shape
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    dz = torch.where(valid, depth, torch.zeros_like(depth))
    px = (xx - cx) / focal * dz
    py = (cy - yy) / focal * dz
    pz = -dz
    pts = torch.stack((px, py, pz), dim=-1)  # (H, W, 3)

    right = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:] & ((depth[:, 2:] - depth[:, :-2]).abs() < silhouette_m)
    down = valid[:-2, :] & valid[1:-1, :] & valid[2:, :] & ((depth[2:, :] - depth[:-2, :]).abs() < silhouette_m)

    cu = torch.zeros_like(pts)
    cv = torch.zeros_like(pts)
    cu[:, 1:-1] = torch.where(right.unsqueeze(-1), pts[:, 2:] - pts[:, :-2], cu[:, 1:-1])
    cv[1:-1, :] = torch.where(down.unsqueeze(-1), pts[2:, :] - pts[:-2, :], cv[1:-1, :])

    nrm = torch.linalg.cross(cu, cv, dim=-1)
    length = nrm.norm(dim=-1, keepdim=True)
    good = (length[..., 0] > 1e-12) & valid
    nrm = nrm / length.clamp_min(1e-12)
    flip = nrm[..., 2:3] < 0.0
    nrm = torch.where(flip, -nrm, nrm)
    nrm = torch.where(good.unsqueeze(-1), nrm, torch.zeros_like(nrm))
    return nrm.permute(2, 0, 1).contiguous()  # (3, H, W)


def _gpu_plucker(
    d_cam: torch.Tensor,
    p_rel: torch.Tensor,
    R_rel: torch.Tensor,
) -> torch.Tensor:
    """Compute (6, H, W) Plucker ray map on GPU matching batching.plucker_grid (~0.03 ms)."""
    # d_cam: (H, W, 3) unit ray directions in camera frame (+x right, +y up, -z forward)
    d_w = torch.einsum("ij,hwj->hwi", R_rel, d_cam)
    m_w = torch.linalg.cross(p_rel.view(1, 1, 3).expand_as(d_w), d_w, dim=-1)
    return torch.cat((d_w, m_w), dim=-1).permute(2, 0, 1).contiguous()


class _TemporalState:
    """Per-camera Anchor + Previous KV + GPU Stabilizer state for one temporal stream."""

    def __init__(self, device: torch.device, n_tok: int = 576, n_blks: int = 11, heads: int = 20):
        self.device = device
        self.has_anchor = False
        self.frame_idx = 0
        self.prev_z0: Optional[torch.Tensor] = None
        self.ema_ratio: Optional[torch.Tensor] = None
        self.prev_raw_01: Optional[torch.Tensor] = None
        self.prev_gen_01: Optional[torch.Tensor] = None
        self.prev_depth: Optional[torch.Tensor] = None
        self.prev_c2w: Optional[np.ndarray] = None
        self.ak = [torch.zeros(1, n_tok, heads, 128, device=device, dtype=torch.bfloat16) for _ in range(n_blks)]
        self.av = [torch.zeros(1, n_tok, heads, 128, device=device, dtype=torch.bfloat16) for _ in range(n_blks)]
        self.pk = [torch.zeros(1, n_tok, heads, 128, device=device, dtype=torch.bfloat16) for _ in range(n_blks)]
        self.pv = [torch.zeros(1, n_tok, heads, 128, device=device, dtype=torch.bfloat16) for _ in range(n_blks)]

    def reset(self):
        self.has_anchor = False
        self.frame_idx = 0
        self.prev_z0 = None
        self.ema_ratio = None
        self.prev_raw_01 = None
        self.prev_gen_01 = None
        self.prev_depth = None
        self.prev_c2w = None


def _reproject_prev_gpu(
    prev_gen_01: torch.Tensor,
    prev_raw_01: torch.Tensor,
    prev_depth: torch.Tensor,
    cur_depth: torch.Tensor,
    prev_c2w: np.ndarray,
    cur_c2w: np.ndarray,
    focal384: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU 3D depth-guided reprojection from t-1 to t (OpenGL camera convention, ~0.08 ms)."""
    device = cur_depth.device
    S = cur_depth.shape[-1]
    H_g, W_g = prev_gen_01.shape[-2], prev_gen_01.shape[-1]

    # Relative transform: points in current cam -> previous cam
    T_rel = np.linalg.inv(prev_c2w) @ cur_c2w
    R_rel = torch.from_numpy(T_rel[:3, :3].astype(np.float32)).to(device)
    t_rel = torch.from_numpy(T_rel[:3, 3].astype(np.float32)).to(device)

    yy, xx = torch.meshgrid(
        torch.arange(S, device=device, dtype=torch.float32),
        torch.arange(S, device=device, dtype=torch.float32),
        indexing="ij",
    )
    cx, cy = (S - 1) * 0.5, (S - 1) * 0.5
    z = cur_depth.float()
    valid_cur = torch.isfinite(z) & (z > 0.05) & (z < 50.0)
    z_safe = torch.where(valid_cur, z, torch.ones_like(z))

    px = (xx - cx) / focal384 * z_safe
    py = (cy - yy) / focal384 * z_safe
    pz = -z_safe
    pts_cur = torch.stack((px, py, pz), dim=-1)  # (S, S, 3)
    pts_prev = torch.einsum("ij,hwj->hwi", R_rel, pts_cur) + t_rel.view(1, 1, 3)

    z_prev = -pts_prev[..., 2]
    z_prev_safe = z_prev.clamp_min(1e-4)
    u_prev = cx + focal384 * (pts_prev[..., 0] / z_prev_safe)
    v_prev = cy - focal384 * (pts_prev[..., 1] / z_prev_safe)

    gx = (u_prev / max(S - 1, 1)) * 2.0 - 1.0
    gy = (v_prev / max(S - 1, 1)) * 2.0 - 1.0
    grid_384 = torch.stack((gx, gy), dim=-1).unsqueeze(0)  # (1, S, S, 2)

    in_bounds = valid_cur & (z_prev > 0.05) & (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)
    prev_raw_w = F.grid_sample(prev_raw_01.unsqueeze(0), grid_384, mode="bilinear", padding_mode="border", align_corners=True)[0]
    prev_dep_w = F.grid_sample(prev_depth.unsqueeze(0).unsqueeze(0), grid_384, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0]
    depth_ok = (prev_dep_w > 0.05) & ((z_prev - prev_dep_w).abs() < (0.03 * z_prev + 0.025))
    valid_384 = (in_bounds & depth_ok).float().unsqueeze(0)  # (1, S, S)

    if (H_g, W_g) != (S, S):
        grid_g = F.interpolate(grid_384.permute(0, 3, 1, 2), size=(H_g, W_g), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
    else:
        grid_g = grid_384
    prev_gen_w = F.grid_sample(prev_gen_01.unsqueeze(0), grid_g, mode="bilinear", padding_mode="border", align_corners=True)[0]
    return prev_gen_w, prev_raw_w, valid_384


def _apply_gpu_exposure_lock(
    raw_01: torch.Tensor,
    gen_01: torch.Tensor,
    state: _TemporalState,
    alpha: float = 0.88,
    *,
    depth_t: Optional[torch.Tensor] = None,
    c2w_gl: Optional[np.ndarray] = None,
    focal384: Optional[float] = None,
    texture_lock: bool = True,
) -> torch.Tensor:
    """Zero-ghosting GPU temporal stabilizer: Exposure Lock + Sim-Guided Texture Lock (~0.06 ms).

    1. Global Exposure/White-Balance Lock: tracks per-channel transfer ratio mean(gen)/mean(raw)
       so global lighting flicker is damped while real brightness changes pass through.
    2. Sim-Guided Motion-Adaptive Texture Lock (DLSS/TAA-style): uses the noise-free simulator
       RGB frame difference (plus optional 3D depth reprojection for moving cameras) to lock
       stationary background textures rock-solid while setting blend weight to 0.0 on moving
       robots/objects/cast shadows for zero ghosting.
    """
    r_m = raw_01.float().mean(dim=(-2, -1)) + (15.0 / 255.0)  # (3,)
    g_m = gen_01.float().mean(dim=(-2, -1)) + (15.0 / 255.0)  # (3,)
    cur_ratio = g_m / r_m
    if state.ema_ratio is None:
        state.ema_ratio = cur_ratio.detach().clone()
    else:
        state.ema_ratio.mul_(alpha).add_(cur_ratio, alpha=1.0 - alpha)
    scale = ((state.ema_ratio * r_m) / g_m).clamp(0.88, 1.14)
    gen_01 = (gen_01 * scale.view(3, 1, 1)).clamp(0.0, 1.0)

    if not texture_lock:
        return gen_01

    if state.prev_gen_01 is None or state.prev_raw_01 is None or state.prev_gen_01.shape != gen_01.shape:
        state.prev_raw_01 = raw_01.detach().clone()
        state.prev_gen_01 = gen_01.detach().clone()
        state.prev_depth = None if depth_t is None else depth_t.detach().clone()
        state.prev_c2w = None if c2w_gl is None else c2w_gl.copy()
        return gen_01

    cam_moved = (
        c2w_gl is not None
        and state.prev_c2w is not None
        and not np.allclose(c2w_gl, state.prev_c2w, atol=1e-5)
    )

    if cam_moved and depth_t is not None and state.prev_depth is not None and focal384 is not None:
        prev_gen_w, prev_raw_w, valid_384 = _reproject_prev_gpu(
            state.prev_gen_01, state.prev_raw_01, state.prev_depth, depth_t, state.prev_c2w, c2w_gl, float(focal384)
        )
        max_keep = 0.65  # slightly softer cap under bilinear reprojection -> zero blur accumulation
    else:
        prev_gen_w = state.prev_gen_01
        prev_raw_w = state.prev_raw_01
        valid_384 = torch.ones((1, raw_01.shape[-2], raw_01.shape[-1]), device=gen_01.device, dtype=torch.float32)
        max_keep = 0.86 if not cam_moved else 0.55

    # Gate 1: Noise-free simulator RGB motion rejection (channel-max L-inf + 9x9 safety dilation + smooth feather)
    raw_diff = (raw_01.float() - prev_raw_w.float()).abs().max(dim=0, keepdim=True)[0].unsqueeze(0)  # (1, 1, S, S)
    raw_diff_dil = F.max_pool2d(raw_diff, kernel_size=9, stride=1, padding=4)
    motion_raw = ((raw_diff_dil - 0.014) / 0.028).clamp(0.0, 1.0)
    motion_raw = F.avg_pool2d(motion_raw, kernel_size=5, stride=1, padding=2)

    # Gate 2: Coherent low-frequency shadow/lighting change rejection (lets real cast shadows pass through, locks HF boil!)
    gen_diff = (gen_01 - prev_gen_w).abs().mean(dim=0, keepdim=True).unsqueeze(0)  # (1, 1, H_g, W_g)
    gen_lp_diff = F.avg_pool2d(gen_diff, kernel_size=11, stride=1, padding=5)
    motion_shadow = ((gen_lp_diff - 0.028) / 0.045).clamp(0.0, 1.0)

    static_384 = (1.0 - motion_raw) * valid_384.unsqueeze(0)
    if static_384.shape[-2:] != gen_01.shape[-2:]:
        static_g = F.interpolate(static_384, size=gen_01.shape[-2:], mode="bilinear", align_corners=False)
    else:
        static_g = static_384

    keep = (max_keep * static_g * (1.0 - 0.78 * motion_shadow))[0]  # (1, H_g, W_g)
    out_01 = (keep * prev_gen_w + (1.0 - keep) * gen_01).clamp(0.0, 1.0)

    state.prev_raw_01.copy_(raw_01)
    state.prev_gen_01.copy_(out_01)
    if depth_t is not None:
        if state.prev_depth is None:
            state.prev_depth = depth_t.detach().clone()
        else:
            state.prev_depth.copy_(depth_t)
    state.prev_c2w = None if c2w_gl is None else c2w_gl.copy()
    return out_01


class StreamSession:
    """Real-time T=1 streaming session for direct simulator mounting.

    Builds references ONCE in GPU memory and updates only the single-frame view tensors
    in-place on GPU on every ``step()`` call -> zero disk I/O, 100% RefCache/ContextCache
    hit rate, and full CUDAGraph execution for both the 363M Trunk and the 0.70B FLUX core.
    """

    def __init__(
        self,
        engine: "RobotDLSS",
        references: Union[str, Path, np.ndarray],
        *,
        focal: Optional[float] = None,
        fovy: Optional[float] = None,
        cam_to_world: Optional[np.ndarray] = None,
        convention: str = "opengl",
        static: bool = False,
        name: str = "main",
        max_refs: int = 8,
        aligned: bool = False,
        infill: bool = False,
        short_side: int = 512,
        ref_c2w: Optional[np.ndarray] = None,
        ref_fovy: Optional[float] = None,
        ref_focal: Optional[float] = None,
        temporal: bool = True,
        stabilize: bool = True,
    ):
        self._engine = engine
        self.device = engine.device
        self.convention = convention
        self.static = bool(static)
        self.name = name
        self.max_refs = int(max_refs)
        self.aligned = bool(aligned)
        self.infill = bool(infill)
        self.short_side = int(short_side)
        self.temporal = bool(temporal)
        self.stabilize = bool(stabilize)
        self._focal_arg = focal
        self._fovy_arg = fovy
        self._default_c2w = None if cam_to_world is None else _single_to_opengl(cam_to_world, convention)

        self._ref_dir, self._owned_tmp = _prepare_refs_dir(
            references,
            engine._tmp_root,
            ref_c2w=ref_c2w,
            ref_fovy=ref_fovy if ref_fovy is not None else fovy,
            ref_focal=ref_focal,
            convention=convention,
        )
        self._state = _TemporalState(self.device, engine._n_tok, engine._n_blks, engine._heads)
        self._batch_gpu: Optional[dict] = None
        self._vw: Optional[dict] = None
        self._canon: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._focal384: float = 0.0
        self._last_c2w: Optional[np.ndarray] = None
        self._has_depth = False
        self._has_ids = False
        self._has_camera = False

        # Precomputed internal-side GPU coordinate grids for ultra-fast GPU normals & Plucker rays
        S = engine._ss
        yy, xx = torch.meshgrid(
            torch.arange(S, device=self.device, dtype=torch.float32),
            torch.arange(S, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        self._xx = xx
        self._yy = yy
        self._d_cam: Optional[torch.Tensor] = None
        self._sil_m: float = IO.SILHOUETTE_M * max(1.0, 192.0 / S)
        self._frame_count = 0
        self._t1_graph: Optional[SingleGraphT1Trunk] = None
        self._rgb_pin: Optional[torch.Tensor] = None
        self._dep_pin: Optional[torch.Tensor] = None
        self._out_pin: Optional[torch.Tensor] = None

    def close(self) -> None:
        if self._owned_tmp is not None and self._owned_tmp.exists():
            shutil.rmtree(self._owned_tmp, ignore_errors=True)
            self._owned_tmp = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def reset(self) -> None:
        """Reset episode temporal state (Anchor/Prev) in <0.01 ms while keeping caches & graphs hot."""
        self._state.reset()
        self._frame_count = 0

    def reanchor(self) -> None:
        """Force the next frame to become a fresh temporal anchor."""
        self._state.reset()

    def _resolve_focal384(self, src_h: int, src_w: int) -> float:
        S = self._engine._ss
        if self._focal_arg is not None:
            return float(self._focal_arg) * (S / float(src_h))
        if self._fovy_arg is not None:
            return _focal_from_fovy(S, self._fovy_arg)
        return _focal_from_fovy(S, 60.0)

    def _init_batch(
        self,
        rgb_np: np.ndarray,
        depth_np: Optional[np.ndarray],
        c2w_gl: Optional[np.ndarray],
        ids_np: Optional[np.ndarray],
        normal_np: Optional[np.ndarray],
    ) -> None:
        H, W = rgb_np.shape[:2]
        S = self._engine._ss
        fx384 = self._resolve_focal384(H, W)
        self._focal384 = fx384

        rgb384 = cv2.resize(rgb_np, (S, S), interpolation=cv2.INTER_AREA) if (H, W) != (S, S) else rgb_np
        dep384 = None
        if depth_np is not None:
            d32 = np.asarray(depth_np, np.float32)
            dep384 = cv2.resize(d32, (S, S), interpolation=cv2.INTER_NEAREST) if d32.shape != (S, S) else d32
        nrm384 = None
        if normal_np is not None:
            n32 = np.asarray(normal_np, np.float32)
            if self.convention == "opencv":
                n32 = n32 * np.array([1.0, -1.0, -1.0], np.float32)
            nrm384 = cv2.resize(n32, (S, S), interpolation=cv2.INTER_NEAREST) if n32.shape[:2] != (S, S) else n32
        ids384 = None
        if ids_np is not None:
            i8 = np.asarray(ids_np, np.uint8)
            ids384 = cv2.resize(i8, (S, S), interpolation=cv2.INTER_NEAREST) if i8.shape != (S, S) else i8

        self._has_depth = dep384 is not None
        self._has_ids = ids384 is not None
        self._has_camera = c2w_gl is not None

        if c2w_gl is not None:
            self._canon = (c2w_gl[:3, 3].copy(), c2w_gl[:3, :3].copy())
            self._last_c2w = c2w_gl.copy()
        else:
            self._canon = (np.zeros(3, np.float64), np.eye(3, dtype=np.float64))
            self._last_c2w = None

        d_view = inputs.view(
            rgb384[None],
            depth=None if dep384 is None else dep384[None],
            normal=None if nrm384 is None else nrm384[None],
            iid=None if ids384 is None else ids384[None],
            focal=fx384,
            c2w=None if c2w_gl is None else c2w_gl[None],
            times=np.array([0.0], np.float64),
            static=self.static,
            camera=c2w_gl is not None,
        )
        d_view["name"] = self.name

        # Note: refs.json c2w uses self.convention, while d_view["c2w"] is already OpenGL.
        # inputs.build_batch expects d_view["c2w"] in OpenGL and refs.json c2w in `convention`.
        batch_cpu, _, _ = inputs.build_batch(
            [d_view],
            self._ref_dir,
            short_side=S,
            max_refs=self.max_refs,
            aligned=self.aligned,
            infill=self.infill,
            convention=self.convention,
        )
        self._batch_gpu = R.to_float(batch_cpu, self.device)
        self._vw = next(iter(self._batch_gpu["views"].values()))

        # Precompute unit camera ray directions for GPU Plucker updates
        cx, cy = (S - 1) / 2.0, (S - 1) / 2.0
        dx = (self._xx - cx) / fx384
        dy = (cy - self._yy) / fx384
        dz = -torch.ones_like(dx)
        d_cam = torch.stack((dx, dy, dz), dim=-1)
        self._d_cam = d_cam / d_cam.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        # Reset engine trunk caches so new reference tensors are cleanly registered
        self._engine._reset_trunk_caches()
        self._t1_graph = None
        if self._engine._use_t1_graph and (not self._has_ids) and self.device.type == "cuda":
            self._t1_graph = SingleGraphT1Trunk(
                self._engine._trunk, self._engine._trunk_fast["ctx_cache"], self._batch_gpu
            )

    def _update_batch_gpu(
        self,
        rgb_t_01: torch.Tensor,
        depth_np: Optional[np.ndarray],
        c2w_gl: Optional[np.ndarray],
        ids_np: Optional[np.ndarray],
        normal_np: Optional[np.ndarray],
    ) -> None:
        """Pure GPU in-place update of T=1 view tensors (preserves all refs data_ptr!)."""
        S = self._engine._ss
        vw = self._vw
        vw["src_rgb"][0, 0].copy_(rgb_t_01)
        if "tgt_rgb" in vw:
            vw["tgt_rgb"][0, 0].copy_(rgb_t_01)

        if self._has_depth and depth_np is not None:
            if self.device.type == "cuda":
                dh, dw = depth_np.shape[:2]
                if self._dep_pin is None or tuple(self._dep_pin.shape) != (dh, dw):
                    self._dep_pin = torch.empty((dh, dw), dtype=torch.float32, pin_memory=True)
                self._dep_pin.numpy()[:] = depth_np
                d_t = self._dep_pin.to(self.device, non_blocking=True)
            else:
                d_t = torch.from_numpy(np.ascontiguousarray(depth_np, dtype=np.float32)).to(self.device)
            if d_t.shape != (S, S):
                d_t = F.interpolate(d_t[None, None], size=(S, S), mode="nearest")[0, 0]
            ok = torch.isfinite(d_t) & (d_t > 0.0)
            d_clean = torch.where(ok, d_t, torch.zeros_like(d_t))
            vw["src_depth"][0, 0, 0].copy_(d_clean)
            vw["src_depth_valid"][0, 0, 0].copy_(ok)
            if normal_np is not None:
                n_t = torch.from_numpy(np.ascontiguousarray(normal_np, dtype=np.float32)).to(self.device, non_blocking=True)
                if self.convention == "opencv":
                    n_t = n_t * torch.tensor([1.0, -1.0, -1.0], device=self.device, dtype=torch.float32)
                if n_t.shape[:2] != (S, S):
                    n_t = F.interpolate(n_t.permute(2, 0, 1)[None], size=(S, S), mode="nearest")[0]
                else:
                    n_t = n_t.permute(2, 0, 1)
                vw["src_normal"][0, 0].copy_(torch.where(ok.unsqueeze(0), n_t, torch.zeros_like(n_t)))
            else:
                nrm = _gpu_normals_from_depth(d_clean, ok, self._xx, self._yy, self._focal384, self._sil_m)
                vw["src_normal"][0, 0].copy_(nrm)
            vw["src_normal_valid"][0, 0, 0].copy_(ok)

        if ids_np is not None:
            i_t = torch.from_numpy(np.ascontiguousarray(ids_np, dtype=np.uint8)).to(self.device, non_blocking=True)
            if i_t.shape != (S, S):
                i_t = F.interpolate(i_t[None, None].float(), size=(S, S), mode="nearest")[0, 0].to(torch.uint8)
            if self.infill and self._has_depth:
                hole = (~vw["src_depth_valid"][0, 0, 0]) & (i_t == R.IID_INVALID)
                i_t = torch.where(hole, torch.full_like(i_t, R.IID_INFILL), i_t)
            vw["src_iid"][0, 0].copy_(i_t)
        elif self.infill and self._has_depth:
            ok = vw["src_depth_valid"][0, 0, 0]
            vw["src_iid"][0, 0].copy_(
                torch.where(~ok, torch.full((S, S), R.IID_INFILL, device=self.device, dtype=torch.uint8),
                            torch.full((S, S), R.IID_INVALID, device=self.device, dtype=torch.uint8))
            )

        if self._has_camera and c2w_gl is not None:
            if self._last_c2w is None or not np.array_equal(c2w_gl, self._last_c2w):
                pa, Ra = self._canon
                p_rel = (Ra.T @ (c2w_gl[:3, 3] - pa)).astype(np.float32)
                R_rel = (Ra.T @ c2w_gl[:3, :3]).astype(np.float32)
                c2w_rel = np.eye(4, dtype=np.float32)
                c2w_rel[:3, :3] = R_rel
                c2w_rel[:3, 3] = p_rel
                vw["cam_c2w"][0, 0].copy_(torch.from_numpy(c2w_rel).to(self.device, non_blocking=True))
                p_t = torch.from_numpy(p_rel).to(self.device, non_blocking=True)
                R_t = torch.from_numpy(R_rel).to(self.device, non_blocking=True)
                vw["src_plucker"][0, 0].copy_(_gpu_plucker(self._d_cam, p_t, R_t))
                self._last_c2w = c2w_gl.copy()

    @torch.no_grad()
    def step_tensor(
        self,
        rgb: Union[np.ndarray, torch.Tensor],
        depth: Optional[np.ndarray] = None,
        cam_to_world: Optional[np.ndarray] = None,
        ids: Optional[np.ndarray] = None,
        normal: Optional[np.ndarray] = None,
        time_s: Optional[float] = None,
    ) -> torch.Tensor:
        """Render one live simulator frame -> GPU tensor (3, H_out, W_out) uint8 (zero D2H copy!)."""
        S = self._engine._ss
        c2w_gl = (
            self._default_c2w
            if cam_to_world is None
            else _single_to_opengl(cam_to_world, self.convention)
        )

        # Convert RGB to GPU float32 [0, 1] at 384x384 ONCE (reused by both Trunk & TinyEnc!)
        if torch.is_tensor(rgb):
            rgb_gpu = rgb.to(self.device, non_blocking=True)
            if rgb_gpu.ndim == 3 and rgb_gpu.shape[-1] == 3:
                rgb_chw = rgb_gpu.permute(2, 0, 1)
            else:
                rgb_chw = rgb_gpu
            rgb_01 = rgb_chw.float() / 255.0 if rgb_chw.dtype == torch.uint8 else rgb_chw.float()
            rgb_np = None
        else:
            if self.device.type == "cuda":
                rh, rw = rgb.shape[:2]
                if self._rgb_pin is None or tuple(self._rgb_pin.shape) != (rh, rw, 3):
                    self._rgb_pin = torch.empty((rh, rw, 3), dtype=torch.uint8, pin_memory=True)
                self._rgb_pin.numpy()[:] = rgb
                rgb_chw = self._rgb_pin.to(self.device, non_blocking=True).permute(2, 0, 1)
                rgb_np = rgb if self._batch_gpu is None else None
            else:
                rgb_np = np.ascontiguousarray(rgb, dtype=np.uint8)
                rgb_chw = torch.from_numpy(rgb_np).to(self.device).permute(2, 0, 1)
            rgb_01 = rgb_chw.float().mul_(1.0 / 255.0)

        src_h, src_w = rgb_01.shape[1], rgb_01.shape[2]
        if (src_h, src_w) != (S, S):
            rgb384_01 = F.interpolate(rgb_01.unsqueeze(0), size=(S, S), mode="area")[0]
        else:
            rgb384_01 = rgb_01

        first_init = self._batch_gpu is None
        if first_init:
            if rgb_np is None:
                rgb_np = (rgb_01.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            self._init_batch(rgb_np, depth, c2w_gl, ids, normal)
            # Align initial src_rgb with exact GPU area resize and re-run graph on frame 0
            self._vw["src_rgb"][0, 0].copy_(rgb384_01)
        else:
            self._update_batch_gpu(rgb384_01, depth, c2w_gl, ids, normal)

        x384_m11 = (rgb384_01.unsqueeze(0) * 2.0 - 1.0).to(torch.float16).to(memory_format=torch.channels_last)
        if self._engine._use_refiner:
            if (src_h, src_w) == (512, 512):
                rgb512_01 = rgb_01
            else:
                rgb512_01 = F.interpolate(rgb_01.unsqueeze(0), size=(512, 512), mode="bilinear", align_corners=False)[0]
            x512_m11 = (rgb512_01.unsqueeze(0) * 2.0 - 1.0).to(torch.float16).to(memory_format=torch.channels_last)
        else:
            x512_m11 = None

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if self._t1_graph is not None:
                ft_t = self._t1_graph.run()
            else:
                out_tr = self._engine._trunk.run_trunk(self._batch_gpu)
                pl = out_tr["per_layer"][-1]
                ft_t = (next(iter(pl.values())) if isinstance(pl, dict) else pl)[0].to(torch.bfloat16)
            img512_m11 = self._engine._core_step(
                ft_t, x384_m11, self._state, temporal=self.temporal, raw512_m11=x512_m11
            )

        gen_01 = ((img512_m11[0].float() + 1.0) * 0.5).clamp(0.0, 1.0)
        if self.temporal and self.stabilize:
            dep_gpu = self._vw["src_depth"][0, 0, 0] if self._has_depth else None
            gen_01 = _apply_gpu_exposure_lock(
                rgb384_01,
                gen_01,
                self._state,
                depth_t=dep_gpu,
                c2w_gl=c2w_gl,
                focal384=self._focal384 if self._focal384 > 0 else None,
            )
        out_u8 = (gen_01 * 255.0 + 0.5).clamp(0.0, 255.0).to(torch.uint8)
        if self.short_side != 512:
            out_u8 = F.interpolate(
                out_u8.unsqueeze(0).float(), size=(self.short_side, self.short_side), mode="bilinear", align_corners=False
            )[0].clamp(0.0, 255.0).to(torch.uint8)
        self._frame_count += 1
        return out_u8

    @torch.no_grad()
    def step(
        self,
        rgb: Union[np.ndarray, torch.Tensor],
        depth: Optional[np.ndarray] = None,
        cam_to_world: Optional[np.ndarray] = None,
        ids: Optional[np.ndarray] = None,
        normal: Optional[np.ndarray] = None,
        time_s: Optional[float] = None,
    ) -> np.ndarray:
        """Render one live simulator frame -> (H_out, W_out, 3) uint8 RGB numpy array."""
        t_u8 = self.step_tensor(rgb, depth=depth, cam_to_world=cam_to_world, ids=ids, normal=normal, time_s=time_s)
        hwc = t_u8.permute(1, 2, 0).contiguous()
        if self.device.type == "cuda":
            if self._out_pin is None or tuple(self._out_pin.shape) != tuple(hwc.shape):
                self._out_pin = torch.empty(hwc.shape, dtype=torch.uint8, pin_memory=True)
            self._out_pin.copy_(hwc, non_blocking=False)
            return self._out_pin.numpy().copy()
        return np.ascontiguousarray(hwc.numpy())


class RobotDLSS:
    """Real-time 34-100 FPS zero-teacher 512x512 sim-to-real renderer (drop-in RobotDLSS API + live simulator streaming).

    Usage::

        from robotdlss_rt import RobotDLSS, View

        model = RobotDLSS.from_pretrained(speed="fast")
        out = model.render(
            views=[View(rgb=rgb, depth=depth, focal=fx, cam_to_world=c2w, static=True, name="front")],
            references="my_clip/refs",
            fps=15,
        )

    Live simulator mounting::

        session = model.stream(references="my_clip/refs", fovy=45.0, convention="opengl")
        real_rgb = session.step(sim_rgb, depth=sim_depth, cam_to_world=c2w)
    """

    def __init__(
        self,
        bundle: dict,
        device: str = "cuda",
        speed: str = "balanced",
        seed: int = 0,
        log: Callable[[str], None] = print,
    ):
        if speed not in _PRESETS:
            raise ValueError(f"speed {speed!r}: expected one of {SPEEDS}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        self.speed = speed
        self.device = torch.device(device)
        self._log = log
        self.meta = dict(bundle_keys=sorted(bundle.keys()), speed=speed)

        mode, use_tiny_vae, use_fp8, compile_core, t1_graph = _PRESETS[speed]
        # Honor tier bundle defaults when speed=="balanced" (so 30fps / 50fps / 100fps bundles auto-configure!)
        if speed == "balanced":
            if bundle.get("default_mode"):
                mode = str(bundle["default_mode"])
            if "default_use_tiny_vae" in bundle:
                use_tiny_vae = bool(bundle["default_use_tiny_vae"])
        self._mode = mode
        self._use_tiny_vae = use_tiny_vae
        self._use_fp8 = use_fp8
        self._compile_core = compile_core
        self._use_t1_graph = t1_graph
        self._active_state_id: Optional[int] = None

        self._ss = int(bundle.get("ss", _INTERNAL_SIDE))
        self._grid = self._ss // 16
        self._n_tok = self._grid * self._grid
        self._n_txt = int(bundle["n_txt"])
        self._bn_mean = bundle["bn_mean"].to(self.device).float()
        self._bn_std = bundle["bn_std"].to(self.device).float()
        self._mod_img = bundle["mod_img"].to(self.device, dtype=torch.bfloat16)
        self._mod_single = bundle["mod_single"].to(self.device, dtype=torch.bfloat16)

        # 1. Standalone Surgical Trunk (supports 364M / 285M / 217M tiers, ZERO Teacher files!)
        t_cfg = bundle.get("trunk_cfg", {})
        self._trunk = build_trunk_363m(
            bundle["trunk_sd"],
            keep_dino=t_cfg.get("keep_dino"),
            keep_blk=t_cfg.get("keep_blk"),
            keep_sum=t_cfg.get("keep_sum"),
            mlp_dim=int(t_cfg.get("mlp_dim", 2048)),
        )
        self._trunk = self._trunk.to(self.device).eval().to(dtype=torch.bfloat16)
        for m in self._trunk.modules():
            if hasattr(m, "frequencies") and torch.is_tensor(m.frequencies):
                m.frequencies = m.frequencies.float()
        self._trunk_fast = install_fast_trunk(self._trunk)

        # 2. 6.45M TinyEnc-v2 (convolutional stride-16 -> works natively at 384 or 256!)
        self._tiny_enc = TinyEncV2().to(self.device)
        self._tiny_enc.load_state_dict({k: v.float() for k, v in bundle["tiny_enc_384_sd"].items()}, strict=True)
        self._tiny_enc = self._tiny_enc.to(dtype=torch.float16).to(memory_format=torch.channels_last).eval()

        # 3. ChCat FLUX Core (auto-sized for 30fps / 50fps / 100fps tiers, Fused QKV + Static FP8)
        f_cfg = bundle.get("flux_cfg", dict(n_tok=self._n_tok, n_d=5, n_s=6, heads=20, mlp_dim=3072))
        self._n_blks = int(f_cfg["n_d"]) + int(f_cfg["n_s"])
        self._heads = int(f_cfg["heads"])
        self._flux = NativeChCatFluxInfer(
            self._n_tok, int(f_cfg["n_d"]), int(f_cfg["n_s"]), self._heads, int(f_cfg["mlp_dim"]), self._n_txt
        ).to(self.device)
        flux_sd_key = "flux_sd" if "flux_sd" in bundle else "flux_384_sd"
        self._flux.load_state_dict({k: v.float() for k, v in bundle[flux_sd_key].items()}, strict=True)
        self._flux = self._flux.to(torch.bfloat16).eval()
        for blk in self._flux.double_blocks:
            blk.fuse_qkv()
        if use_fp8 and bundle.get("fp8_amax"):
            for nm, amax in bundle["fp8_amax"].items():
                pts = nm.split(".")
                par = self._flux
                for p in pts[:-1]:
                    par = getattr(par, p)
                setattr(
                    par,
                    pts[-1],
                    CalibratedStaticFP8Linear.from_linear(getattr(par, pts[-1]), float(amax)).to(self.device),
                )

        # 4. Decoder + Optional SimGuidedRefiner512 (auto-selects HalfVAE or TinyVAE + refiner channels!)
        self._use_refiner = False
        r_cfg = bundle.get("refiner_cfg", {})
        r_ch = tuple(r_cfg.get("ch", (32, 64, 96)))
        r_sch = tuple(r_cfg.get("sch", (24, 48, 64)))
        want_refiner = ("refiner_512_sd" in bundle) and (speed == "balanced" or bundle.get("always_use_refiner", False))
        use_tiny = (use_tiny_vae and "tiny_vae_config" in bundle) or ("half_vae_config" not in bundle)
        vae_cfg = bundle["tiny_vae_config"] if use_tiny else bundle["half_vae_config"]
        vae_sd = bundle["tiny_dec_sd"] if use_tiny else bundle["half_dec_sd"]
        if want_refiner:
            self._razor_dec = HalfRefinerDecoder512(
                vae_cfg, vae_sd, bundle["refiner_512_sd"],
                refiner_ch=r_ch, refiner_sch=r_sch,
            )
            self._use_refiner = True
        else:
            self._razor_dec = RazorDecoder512(vae_cfg, vae_sd)
        self._razor_dec = self._razor_dec.to(self.device, dtype=torch.float16).to(memory_format=torch.channels_last).eval()

        # Precompute internal-grid RoPE tables (24x24=576 for 384; 16x16=256 for 256)
        pos = Flux2PosEmbed(theta=2000, axes_dim=(32, 32, 32, 32)).to(self.device)
        y, x = torch.meshgrid(torch.arange(self._grid, device=self.device), torch.arange(self._grid, device=self.device), indexing="ij")

        def _r(t0: int):
            ids = torch.stack([torch.full_like(y, t0), y, x, torch.zeros_like(y)], -1).reshape(self._n_tok, 4)
            c, s = pos(ids)
            return (c.to(torch.bfloat16), s.to(torch.bfloat16))

        tc, ts = pos(
            torch.stack(
                [torch.zeros(self._n_txt, dtype=torch.long, device=self.device)] * 3
                + [torch.arange(self._n_txt, device=self.device)],
                -1,
            )
        )
        self._rope_img = _r(0)
        self._rope_full = (
            torch.cat([tc.to(torch.bfloat16), self._rope_img[0]], 0),
            torch.cat([ts.to(torch.bfloat16), self._rope_img[1]], 0),
        )
        self._rope_anc = _r(20)
        self._rope_prv = _r(30)

        gen = torch.Generator(device=self.device).manual_seed(seed)
        self._fixed_noise = torch.randn(1, self._n_tok, 128, generator=gen, device=self.device, dtype=torch.bfloat16)

        # Static IO buffers for CUDAGraph-compiled core functions
        d = self.device
        self._hcc_buf = torch.zeros(1, self._n_tok, 256, device=d, dtype=torch.bfloat16)
        self._ft_buf = torch.zeros(1, self._n_tok, 1024, device=d, dtype=torch.bfloat16)
        self._pz_buf = torch.zeros(1, self._n_tok, 128, device=d, dtype=torch.bfloat16)
        self._ak_bufs = [torch.zeros(1, self._n_tok, self._heads, 128, device=d, dtype=torch.bfloat16) for _ in range(self._n_blks)]
        self._av_bufs = [torch.zeros(1, self._n_tok, self._heads, 128, device=d, dtype=torch.bfloat16) for _ in range(self._n_blks)]
        self._pk_bufs = [torch.zeros(1, self._n_tok, self._heads, 128, device=d, dtype=torch.bfloat16) for _ in range(self._n_blks)]
        self._pv_bufs = [torch.zeros(1, self._n_tok, self._heads, 128, device=d, dtype=torch.bfloat16) for _ in range(self._n_blks)]

        def _upd_pure(hcc, ft, pz, ak_l, av_l):
            ex, cn = self._flux.feat_to_ex_cond(ft)
            pkvs = self._flux.encode_group_kv(pz, self._rope_prv, True)
            ck = [(torch.cat([ak, pk], 1), torch.cat([av, pv], 1)) for ak, av, (pk, pv) in zip(ak_l, av_l, pkvs)]
            vp = self._flux.forward_single(hcc, ex, cn, self._mod_img, self._mod_single, self._rope_img, self._rope_full, ctx_kvs=ck)
            z0 = hcc[:, :, :128] - vp
            return (z0, *[pk for pk, _ in pkvs], *[pv for _, pv in pkvs])

        def _reu_pure(hcc, ft, ak_l, av_l, pk_l, pv_l):
            ex, cn = self._flux.feat_to_ex_cond(ft)
            ck = [(torch.cat([ak, pk], 1), torch.cat([av, pv], 1)) for ak, av, pk, pv in zip(ak_l, av_l, pk_l, pv_l)]
            vp = self._flux.forward_single(hcc, ex, cn, self._mod_img, self._mod_single, self._rope_img, self._rope_full, ctx_kvs=ck)
            return hcc[:, :, :128] - vp

        def _ao_pure(hcc, ft, ak_l, av_l):
            ex, cn = self._flux.feat_to_ex_cond(ft)
            ck = list(zip(ak_l, av_l))
            vp = self._flux.forward_single(hcc, ex, cn, self._mod_img, self._mod_single, self._rope_img, self._rope_full, ctx_kvs=ck)
            return hcc[:, :, :128] - vp

        if compile_core:
            self._enc_fn = torch.compile(self._tiny_enc, mode="reduce-overhead")
            self._dec_fn = torch.compile(self._razor_dec, mode="reduce-overhead")
            self._upd_fn = torch.compile(_upd_pure, mode="reduce-overhead")
            self._reu_fn = torch.compile(_reu_pure, mode="reduce-overhead")
            self._ao_fn = torch.compile(_ao_pure, mode="reduce-overhead")
        else:
            self._enc_fn, self._dec_fn = self._tiny_enc, self._razor_dec
            self._upd_fn, self._reu_fn, self._ao_fn = _upd_pure, _reu_pure, _ao_pure

        self._tmp_root = Path(tempfile.mkdtemp(prefix="robotdlss_rt_"))
        self._warmup()

    def __del__(self):
        try:
            if hasattr(self, "_tmp_root") and self._tmp_root.exists():
                shutil.rmtree(self._tmp_root, ignore_errors=True)
        except Exception:
            pass

    @classmethod
    def from_pretrained(
        cls,
        model: str | Path | None = None,
        *,
        tier: Optional[str] = None,
        device: str = "cuda",
        speed: str = "balanced",
        seed: int = 0,
        log: Callable[[str], None] = print,
        **_unused,
    ) -> "RobotDLSS":
        """Load RobotDLSS-RT from HuggingFace Hub, a safetensors tier directory, or a legacy ``.pt`` bundle.

        Examples::

            RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="50fps")
            RobotDLSS.from_pretrained(tier="100fps")
            RobotDLSS.from_pretrained("/path/to/50fps")
            RobotDLSS.from_pretrained("/path/to/robotdlss_rt_50fps.pt")
        """
        t0 = time.time()
        bundle, label = _resolve_and_load(model, tier=tier)
        inst = cls(bundle, device=device, speed=speed, seed=seed, log=log)
        dev_name = torch.cuda.get_device_name(inst.device) if inst.device.type == "cuda" else "cpu"
        log(f"[robotdlss-rt] loaded {label} in {time.time() - t0:.1f}s ({dev_name}, speed={speed})")
        return inst

    def _reset_trunk_caches(self) -> None:
        self._trunk_fast["ref_cache"].reset()
        self._trunk_fast["ctx_cache"].reset()
        self._trunk_fast["layouts"].clear()

    def _unpatch384(self, z0_tok: torch.Tensor) -> torch.Tensor:
        g = self._grid
        z128 = z0_tok.float().transpose(1, 2).reshape(1, 128, g, g)
        z = (z128 * self._bn_std + self._bn_mean).view(1, 32, 2, 2, g, g).permute(0, 1, 4, 2, 5, 3).reshape(1, 32, g * 2, g * 2)
        return z.to(torch.float16).to(memory_format=torch.channels_last)

    @torch.no_grad()
    def _warmup(self) -> None:
        if not self._compile_core:
            return
        d = self.device
        S, g2 = self._ss, self._grid * 2
        x3 = torch.zeros(1, 3, S, S, device=d, dtype=torch.float16).to(memory_format=torch.channels_last)
        z4 = torch.zeros(1, 32, g2, g2, device=d, dtype=torch.float16).to(memory_format=torch.channels_last)
        r5 = torch.zeros(1, 3, 512, 512, device=d, dtype=torch.float16).to(memory_format=torch.channels_last) if self._use_refiner else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(5):
                torch.compiler.cudagraph_mark_step_begin()
                _ = self._enc_fn(x3)
                _ = self._dec_fn(z4, r5) if self._use_refiner else self._dec_fn(z4)
                if self._mode == "anc_only":
                    _ = self._ao_fn(self._hcc_buf, self._ft_buf, self._ak_bufs, self._av_bufs)
                else:
                    _ = self._upd_fn(self._hcc_buf, self._ft_buf, self._pz_buf, self._ak_bufs, self._av_bufs)
                    if self._mode in ("half_prev", "quarter_prev"):
                        _ = self._reu_fn(self._hcc_buf, self._ft_buf, self._ak_bufs, self._av_bufs, self._pk_bufs, self._pv_bufs)
        if d.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def _core_step(
        self,
        ft_t: torch.Tensor,
        x384_m11: torch.Tensor,
        state: _TemporalState,
        *,
        temporal: bool = True,
        noise_bf16: Optional[torch.Tensor] = None,
        raw512_m11: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run TinyEnc-v2 -> 0.70B FP8 FLUX -> RazorDec512 for one frame. Returns (1, 3, 512, 512) in [-1, 1]."""
        noise = self._fixed_noise if noise_bf16 is None else noise_bf16
        if self._compile_core:
            torch.compiler.cudagraph_mark_step_begin()
        src_lat = self._enc_fn(x384_m11).to(torch.bfloat16)
        hcc = torch.cat([noise, src_lat], dim=-1)

        if (not temporal) or (not state.has_anchor):
            ex, cn = self._flux.feat_to_ex_cond(ft_t)
            vp = self._flux.forward_single(hcc, ex, cn, self._mod_img, self._mod_single, self._rope_img, self._rope_full, ctx_kvs=None)
            z0 = (noise.float() - vp.float()).to(torch.bfloat16)
            if temporal:
                for i, (ak, av) in enumerate(self._flux.encode_group_kv(z0, self._rope_anc, False)):
                    state.ak[i].copy_(ak)
                    state.av[i].copy_(av)
                    self._ak_bufs[i].copy_(ak)
                    self._av_bufs[i].copy_(av)
                state.prev_z0 = z0.clone()
                state.has_anchor = True
                state.frame_idx = 1
                self._active_state_id = id(state)
        else:
            self._hcc_buf.copy_(hcc)
            self._ft_buf.copy_(ft_t)
            self._pz_buf.copy_(state.prev_z0)
            sid = id(state)
            switched = (self._active_state_id != sid)
            if switched:
                for i in range(self._n_blks):
                    self._ak_bufs[i].copy_(state.ak[i])
                    self._av_bufs[i].copy_(state.av[i])
                self._active_state_id = sid

            mode = self._mode
            need_upd = (
                mode == "anc_prev"
                or (mode == "half_prev" and (state.frame_idx == 1 or state.frame_idx % 2 == 1))
                or (mode == "quarter_prev" and (state.frame_idx == 1 or state.frame_idx % 4 == 1))
            )
            if mode == "anc_only":
                z0 = self._ao_fn(self._hcc_buf, self._ft_buf, self._ak_bufs, self._av_bufs).clone()
            elif need_upd:
                out_u = self._upd_fn(self._hcc_buf, self._ft_buf, self._pz_buf, self._ak_bufs, self._av_bufs)
                z0 = out_u[0].clone()
                nb = self._n_blks
                for i in range(nb):
                    self._pk_bufs[i].copy_(out_u[1 + i])
                    self._pv_bufs[i].copy_(out_u[1 + nb + i])
                    state.pk[i].copy_(out_u[1 + i])
                    state.pv[i].copy_(out_u[1 + nb + i])
            else:
                if switched:
                    for i in range(self._n_blks):
                        self._pk_bufs[i].copy_(state.pk[i])
                        self._pv_bufs[i].copy_(state.pv[i])
                z0 = self._reu_fn(self._hcc_buf, self._ft_buf, self._ak_bufs, self._av_bufs, self._pk_bufs, self._pv_bufs).clone()
            state.prev_z0.copy_(z0)
            state.frame_idx += 1

        z4 = self._unpatch384(z0)
        if self._use_refiner:
            if raw512_m11 is None:
                raw512_m11 = F.interpolate(x384_m11, size=(512, 512), mode="bilinear", align_corners=False).to(memory_format=torch.channels_last)
            return self._dec_fn(z4, raw512_m11)
        return self._dec_fn(z4)

    def stream(
        self,
        references: Union[str, Path, np.ndarray],
        *,
        focal: Optional[float] = None,
        fovy: Optional[float] = None,
        cam_to_world: Optional[np.ndarray] = None,
        convention: str = "opengl",
        static: bool = False,
        name: str = "main",
        max_refs: int = 8,
        aligned: bool = False,
        infill: bool = False,
        short_side: int = 512,
        ref_c2w: Optional[np.ndarray] = None,
        ref_fovy: Optional[float] = None,
        ref_focal: Optional[float] = None,
        temporal: bool = True,
        stabilize: bool = True,
    ) -> StreamSession:
        """Create a real-time frame-by-frame streaming session for any simulator."""
        return StreamSession(
            self,
            references,
            focal=focal,
            fovy=fovy,
            cam_to_world=cam_to_world,
            convention=convention,
            static=static,
            name=name,
            max_refs=max_refs,
            aligned=aligned,
            infill=infill,
            short_side=short_side,
            ref_c2w=ref_c2w,
            ref_fovy=ref_fovy,
            ref_focal=ref_focal,
            temporal=temporal,
            stabilize=stabilize,
        )

    def attach_mujoco(
        self,
        mj_model,
        camera: Union[str, int],
        references: Union[str, Path, np.ndarray],
        **kwargs,
    ):
        """One-line helper to mount this model directly onto a MuJoCo simulator."""
        from .sim import MuJoCoRenderer

        return MuJoCoRenderer(self, mj_model, camera=camera, references=references, **kwargs)

    def attach_isaac(
        self,
        camera,
        references: Union[str, Path, np.ndarray],
        **kwargs,
    ):
        """One-line helper to mount this model directly onto an Isaac Sim or Isaac Lab camera."""
        from .sim import IsaacCameraRenderer

        return IsaacCameraRenderer(self, camera, references=references, **kwargs)

    def wrap_gym(
        self,
        env,
        references: Union[str, Path, np.ndarray],
        **kwargs,
    ):
        """One-line helper to wrap any Gymnasium / Gym / RL environment with live photorealistic RGB."""
        from .sim import GymWrapper

        return GymWrapper(env, self, references=references, **kwargs)

    @torch.no_grad()
    def render(
        self,
        views: Union[View, Sequence[View]],
        references: Union[str, Path, np.ndarray],
        fps: Optional[float] = None,
        times=None,
        short_side: int = 512,
        temporal: bool = True,
        convention: str = "opencv",
        max_refs: int = 8,
        aligned: bool = True,
        infill: bool = True,
        reanchor_every_s: Optional[float] = None,
        pad_to: Optional[int] = None,
        on_frame: Optional[Callable[[int], None]] = None,
        return_info: bool = False,
        memory: bool = True,
        chunk_size: int = 16,
        ref_c2w: Optional[np.ndarray] = None,
        ref_fovy: Optional[float] = None,
        noise_seq: Optional[torch.Tensor] = None,
        stabilize: bool = True,
    ):
        """Drop-in compatible clip renderer -> {view_name: (T, H, W, 3) uint8} (or (res, info) if return_info=True)."""
        if isinstance(views, View):
            views = [views]
        views = list(views)
        if not views:
            raise ValueError("views must be a non-empty list of View objects")

        T = len(views[0].rgb)
        if any(len(v.rgb) != T for v in views):
            raise ValueError("all views of one render call must have the same number of frames")
        if times is None:
            times = np.arange(T, dtype=np.float64) / float(fps or 10.0)
        times = np.asarray(times, np.float64)
        names = [v.name or f"camera{i}" for i, v in enumerate(views)]
        if len(set(names)) != len(names):
            raise ValueError(f"view names must be unique: {names}")

        t0 = time.time()
        ref_dir, owned_tmp = _prepare_refs_dir(
            references, self._tmp_root, ref_c2w=ref_c2w, ref_fovy=ref_fovy, convention=convention
        )

        S = self._ss
        # Pre-resize all views to internal side S cleanly (preserving focal scaling)
        views_384 = []
        out_sizes = []
        for v, name in zip(views, names):
            rgb_arr = np.asarray(v.rgb, dtype=np.uint8)
            H0, W0 = rgb_arr.shape[1], rgb_arr.shape[2]
            if H0 == W0:
                out_hw = (int(short_side), int(short_side))
            elif H0 < W0:
                out_hw = (int(short_side), int(round(short_side * W0 / H0 / 16.0) * 16))
            else:
                out_hw = (int(round(short_side * H0 / W0 / 16.0) * 16), int(short_side))
            out_sizes.append(out_hw)

            rgb3 = (
                np.stack([cv2.resize(rgb_arr[t], (S, S), interpolation=cv2.INTER_AREA) for t in range(T)], 0)
                if (H0, W0) != (S, S)
                else rgb_arr
            )
            dep3 = None
            if v.depth is not None:
                d_arr = np.asarray(v.depth, np.float32)
                dep3 = (
                    np.stack([cv2.resize(d_arr[t], (S, S), interpolation=cv2.INTER_NEAREST) for t in range(T)], 0)
                    if d_arr.shape[1:] != (S, S)
                    else d_arr
                )
            nrm3 = None
            if v.normal is not None:
                n_arr = np.asarray(v.normal, np.float32)
                if convention == "opencv":
                    n_arr = n_arr * np.array([1.0, -1.0, -1.0], np.float32)
                nrm3 = (
                    np.stack([cv2.resize(n_arr[t], (S, S), interpolation=cv2.INTER_NEAREST) for t in range(T)], 0)
                    if n_arr.shape[1:3] != (S, S)
                    else n_arr
                )
            ids3 = None
            if v.ids is not None:
                i_arr = np.asarray(v.ids, np.uint8)
                ids3 = (
                    np.stack([cv2.resize(i_arr[t], (S, S), interpolation=cv2.INTER_NEAREST) for t in range(T)], 0)
                    if i_arr.shape[1:] != (S, S)
                    else i_arr
                )
            focal3 = None if v.focal is None else float(v.focal) * (S / float(H0))
            c2w_gl = None if v.cam_to_world is None else _to_opengl(v.cam_to_world, T, convention)
            views_384.append(dict(name=name, rgb=rgb3, depth=dep3, normal=nrm3, ids=ids3, focal=focal3, c2w=c2w_gl, static=v.static))

        # Build full clip batch ONCE (avoids re-reading refs.json & normals per chunk!)
        V = len(views_384)
        all_feats = [[] for _ in range(V)]
        last_info: dict = {}
        try:
            packed_full = []
            for vd in views_384:
                dv = inputs.view(
                    vd["rgb"],
                    depth=vd["depth"],
                    normal=vd["normal"],
                    iid=vd["ids"],
                    focal=vd["focal"],
                    c2w=vd["c2w"],
                    times=times,
                    static=vd["static"],
                    camera=vd["c2w"] is not None,
                )
                dv["name"] = vd["name"]
                packed_full.append(dv)
            full_batch_cpu, _, last_info = inputs.build_batch(
                packed_full,
                ref_dir,
                short_side=S,
                max_refs=max_refs,
                aligned=aligned,
                infill=infill,
                convention=convention,
            )
            full_batch_gpu = R.to_float(full_batch_cpu, self.device)
            self._reset_trunk_caches()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t_prep_done = time.time()

            # Slice views along time dimension in chunks of chunk_size while keeping refs GPU tensors identical!
            c_step = max(1, int(chunk_size))
            for start in range(0, T, c_step):
                end = min(T, start + c_step)
                if start == 0 and end == T:
                    chunk_batch = full_batch_gpu
                else:
                    sliced_views = {}
                    for k, g in full_batch_gpu["views"].items():
                        sg = {}
                        for fk, fv in g.items():
                            if torch.is_tensor(fv) and fv.ndim >= 2 and fv.shape[1] == T:
                                sg[fk] = fv[:, start:end].contiguous()
                            else:
                                sg[fk] = fv
                        sliced_views[k] = sg
                    chunk_batch = dict(full_batch_gpu, views=sliced_views)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_tr = self._trunk.run_trunk(chunk_batch)
                    pl = out_tr["per_layer"][-1]
                    ft_chunk = (next(iter(pl.values())) if isinstance(pl, dict) else pl).to(torch.bfloat16)
                    for vi in range(V):
                        all_feats[vi].append(ft_chunk[vi])

            feats_per_view = [torch.cat(chunks, dim=0) for chunks in all_feats]  # each: (T, 576, 1024)
            states = [_TemporalState(self.device, self._n_tok, self._n_blks, self._heads) for _ in range(V)]
            res_lists = [[] for _ in range(V)]
            last_anchor_t = float(times[0])
            rgb3_gpu_views = [
                (
                    torch.from_numpy(vd["rgb"]).to(self.device, non_blocking=True)
                    .permute(0, 3, 1, 2).to(torch.float16) / 127.5 - 1.0
                ).to(memory_format=torch.channels_last)
                for vd in views_384
            ]
            rgb512_gpu_views = None
            if self._use_refiner:
                rgb512_gpu_views = []
                for v in views:
                    ra = np.asarray(v.rgb, dtype=np.uint8)
                    if ra.shape[1:3] != (512, 512):
                        ra = np.stack(
                            [cv2.resize(ra[k], (512, 512), interpolation=cv2.INTER_AREA if ra.shape[1] > 512 else cv2.INTER_CUBIC) for k in range(T)],
                            0,
                        )
                    rgb512_gpu_views.append(
                        (
                            torch.from_numpy(ra).to(self.device, non_blocking=True)
                            .permute(0, 3, 1, 2).to(torch.float16) / 127.5 - 1.0
                        ).to(memory_format=torch.channels_last)
                    )

            for t in range(T):
                if reanchor_every_s is not None and (float(times[t]) - last_anchor_t) >= float(reanchor_every_s):
                    for st in states:
                        st.reset()
                    last_anchor_t = float(times[t])
                noise_t = None if noise_seq is None else noise_seq[t : t + 1].to(self.device, dtype=torch.bfloat16)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for vi in range(V):
                        img512 = self._core_step(
                            feats_per_view[vi][t : t + 1],
                            rgb3_gpu_views[vi][t : t + 1],
                            states[vi],
                            temporal=temporal,
                            noise_bf16=noise_t,
                            raw512_m11=None if rgb512_gpu_views is None else rgb512_gpu_views[vi][t : t + 1],
                        )
                        gen_01 = ((img512[0].float() + 1.0) * 0.5).clamp(0.0, 1.0)
                        if temporal and stabilize:
                            raw_01_t = (rgb3_gpu_views[vi][t].float() + 1.0) * 0.5
                            vd_i = views_384[vi]
                            dep_t_gpu = (
                                None
                                if vd_i["depth"] is None
                                else torch.from_numpy(vd_i["depth"][t]).to(self.device, non_blocking=True)
                            )
                            c2w_t = None if vd_i["c2w"] is None else vd_i["c2w"][t]
                            gen_01 = _apply_gpu_exposure_lock(
                                raw_01_t,
                                gen_01,
                                states[vi],
                                depth_t=dep_t_gpu,
                                c2w_gl=c2w_t,
                                focal384=vd_i["focal"],
                            )
                        u8 = (
                            (gen_01 * 255.0 + 0.5)
                            .clamp(0.0, 255.0)
                            .to(torch.uint8)
                            .permute(1, 2, 0)
                            .cpu()
                            .numpy()
                        )
                        oh, ow = out_sizes[vi]
                        if (oh, ow) != (512, 512):
                            u8 = cv2.resize(u8, (ow, oh), interpolation=cv2.INTER_AREA if oh < 512 else cv2.INTER_CUBIC)
                        res_lists[vi].append(u8)
                if on_frame is not None:
                    on_frame(t)
        finally:
            if owned_tmp is not None and owned_tmp.exists():
                shutil.rmtree(owned_tmp, ignore_errors=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - t_prep_done
        res = {name: np.stack(frames, axis=0) for name, frames in zip(names, res_lists)}
        last_info.update(
            frames=T,
            speed=self.speed,
            prepare_s=round(t_prep_done - t0, 3),
            render_s=round(elapsed, 3),
            ms_per_camera_frame=round(1000.0 * elapsed / max(T * V, 1), 2),
            fps=round((T * V) / max(elapsed, 1e-6), 1),
        )
        return (res, last_info) if return_info else res

    def render_clip(
        self,
        clip_dir: str | Path,
        out_dir: str | Path | None = None,
        max_frames: int = 0,
        video: bool = True,
        **kw,
    ):
        """Render a standard RobotDLSS clip folder -> ({camera: frames}, info)."""
        fixed = {"times", "convention", "return_info"} & set(kw)
        if fixed:
            raise TypeError(f"render_clip reads {sorted(fixed)} from clip_dir; do not pass them")
        c = load_clip(str(clip_dir), max_frames=max_frames)
        res, info = self.render(c.views, c.references, times=c.times, convention=c.convention, return_info=True, **kw)
        if out_dir is not None:
            save_outputs(res, str(out_dir), fps=c.fps, video=video, info=info)
        return res, info

    def release(self) -> None:
        """Free cached GPU memory back to the driver while keeping compiled graphs loaded."""
        self._reset_trunk_caches()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
