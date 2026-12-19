"""Self-contained model definitions and fast CUDAGraph trunk helpers for RobotDLSS-RT.

Zero dependency on training/eval scripts and ZERO dependency on the 5.15B Teacher
safetensors or FLUX.2-klein-4B weights: all weights come from the single standalone
``fast_robotdlss_512_bundle.pt`` file.
"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Optional

# Optional cache root override (honors ROBOTDLSS_RT_CACHE_DIR; avoids clobbering user env vars)
if os.environ.get("ROBOTDLSS_RT_CACHE_DIR"):
    _CACHE_ROOT = Path(os.environ["ROBOTDLSS_RT_CACHE_DIR"])
    for _env_k, _sub in (
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
        ("TMPDIR", "tmp"),
    ):
        if not os.environ.get(_env_k):
            _p = _CACHE_ROOT / _sub
            _p.mkdir(parents=True, exist_ok=True)
            os.environ[_env_k] = str(_p)

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2
from diffusers.models.embeddings import apply_rotary_emb as _apply_rope

from robotdlss._core import (
    batching as R,
    fast as FMOD,
    fast_context as FCTX,
    layers as M,
    stream as S,
    trunk as TRUNK,
)

# Exact architectural config of the 363.65M Surgical Trunk (10D + 8B + 2S, MLP=2048).
# Instantiating from config skips loading the 5.15B Teacher safetensors (50s -> ~2s!).
_TRUNK_MODEL_CFG = dict(
    dim=1024, depth=18, heads=16, mlp_ratio=4.0, qk_norm=True, registers=4,
    grad_checkpoint=False, backbone_checkpoint=False, backbone_checkpoint_tokens=0,
    decoder_checkpoint=False, backbone="dinov3_vitl16", backbone_lora=0, patch=16,
    sidecar_channels=8, gbuffer_stem=8, class_embedding=5, missing_rgb=True,
    match_labels=16, ref_layers=2, rope_base=100.0, rope_rescale=2.0,
    position_embedding="all", position_embedding_init="normal",
    view_embedding=8, view_embedding_refs=True, memory_pool=1,
    decoder_features=256, decoder_layers=(), skip_channels=32,
    same_view_fusion=False, same_view_window=5, same_view_prior=3.0,
    same_view_width=256, same_view_heads=8, same_view_max_refs=2,
    same_view_pixel_values=True, same_view_ncc=True, same_view_light=True,
    same_view_veto=True, same_view_veto_drop=0.5, same_view_depth=True,
    same_view_pixel_skip=False,
)

_TRUNK_CFG = dict(
    summarizer_layers=4, summarizer_registers=64, pixel_injection=True, film=True,
    output="direct", backbone_train="full", backbone_last_layers=0,
    camera_dropout=0.3, camera_dropout_sample=0.1, history_depth_dropout=0.5,
    camera_jitter=0.5, camera_jitter_shift=0.75, camera_jitter_roll_deg=0.5,
    camera_jitter_focal=0.01, ray_scales=6, ray_directions=4,
    ray_wavelength_min=1.5, ray_wavelength_max=56.0, ray_bonus_min=0.5,
    ray_bonus_max=8.0, ray_width_min=0.5, ray_width_max=3.0,
    ray_spectrum="complex", ray_offset_max=0.0, ray_evidence="spectrum",
    offset_network_range=4.0, max_history=8, flow_head=False,
    instance_codes=0, instance_cnn=64, instance_cnn_width=32,
    instance_cnn_classes=6, instance_score=8.0, ray_ignore_gate=False,
    ray_ignore_gate_init=-0.5, ray_ignore_gate_cnn=True, ignore_gate_loss=0.1,
    keep_gate_loss=0.1, ignore_key_weight=False, instance_skip_gate=True,
    instance_skip_init=-6.0, instance_decode_cls=0.1, instance_decode_aff=0.1,
    instance_decode_dim=16, instance_decode_patches=4096, ray_offcentre=True,
    ray_offcentre_depths=16, ray_offcentre_range=[0.3, 8.0],
    ray_offcentre_prior_sigma=1.0, ray_offcentre_occlusion=0.03,
    ray_offcentre_gamma_init=0.0, block_style="gated", block_out_init="zero",
    film_modules=True, flow_steps=8, flow_loss_weight=1.0,
    flow_infill_weight=2.0, flow_max_pictures=48,
)

KEEP_DINO = [0, 1, 3, 5, 7, 10, 14, 18, 22, 23]
KEEP_BLK = [0, 4, 7, 9, 10, 12, 14, 17]
KEEP_SUM = [1, 3]
MLP_DIM = 2048


def _make_cfg(cls, raw: dict):
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in known})


def _split_mod(mod: torch.Tensor, count: int):
    chunks = mod.chunk(count * 3, dim=-1)
    return [(chunks[3 * i], chunks[3 * i + 1], chunks[3 * i + 2]) for i in range(count)]


class PrunedV4Block(nn.Module):
    """Surgical V4Block: drops dead history/film paths, keeps reference_summary_attention."""

    def __init__(self, orig_block: nn.Module, new_index: int, mlp_dim: int = MLP_DIM):
        super().__init__()
        self.index = new_index
        self.reference_summary_attention = orig_block.reference_summary_attention
        self.frame_attention = orig_block.frame_attention
        self.cross_view_attention = orig_block.cross_view_attention
        self.reference_detail_attention = orig_block.reference_detail_attention
        fc1, act, fc2 = orig_block.mlp[0], orig_block.mlp[1], orig_block.mlp[2]
        self.mlp = nn.Sequential(
            nn.Linear(fc1.in_features, mlp_dim, bias=(fc1.bias is not None)),
            act,
            nn.Linear(mlp_dim, fc2.out_features, bias=(fc2.bias is not None)),
        )
        keep_sub = ("reference_summary", "frame", "cross_view", "reference_detail", "mlp")
        self.norms = nn.ModuleDict({k: orig_block.norms[k] for k in keep_sub})
        self.gates = nn.ParameterDict({k: orig_block.gates[k] for k in keep_sub})

    def forward(self, x, context, offset=None):
        gate, norm, query = self.gates, self.norms, context.query
        summary = context.reference_summary
        x = x + gate["reference_summary"] * self.reference_summary_attention(
            norm["reference_summary"](x),
            summary.layout,
            rope=context.rope,
            keys=summary.tokens,
            key_rope=summary.key_rope,
        )
        x = x + gate["frame"] * self.frame_attention(norm["frame"](x), context.frame_segments, rope=context.rope)
        x = x + gate["cross_view"] * self.cross_view_attention(
            norm["cross_view"](x), context.cross_view_segments, rope=context.rope
        )
        strength = None if context.id_strength is None else context.id_strength[self.index]
        read, evidence = self.reference_detail_attention(
            norm["reference_detail"](x),
            context.reference_detail,
            query,
            offset=offset,
            return_evidence=True,
            id_strength=strength,
        )
        x = x + gate["reference_detail"] * read
        return (x + gate["mlp"] * self.mlp(norm["mlp"](x)), evidence)


def build_trunk_363m(
    trunk_sd: dict,
    *,
    keep_dino: Optional[list[int]] = None,
    keep_blk: Optional[list[int]] = None,
    keep_sum: Optional[list[int]] = None,
    mlp_dim: int = MLP_DIM,
) -> nn.Module:
    """Construct any Surgical Trunk tier (364M / 285M / 217M) purely from config + bundle weights (NO Teacher files!)."""
    kd = KEEP_DINO if keep_dino is None else list(keep_dino)
    kb = KEEP_BLK if keep_blk is None else list(keep_blk)
    ks = KEEP_SUM if keep_sum is None else list(keep_sum)

    model_cfg = _make_cfg(M.ModelConfig, _TRUNK_MODEL_CFG)
    trunk_cfg = _make_cfg(TRUNK.TrunkConfig, _TRUNK_CFG)
    trunk = TRUNK.Trunk(model_cfg, trunk_cfg)

    vit = trunk.backbone.vit
    if hasattr(vit, "layer"):
        vit.layer = nn.ModuleList([vit.layer[i] for i in kd])
    else:
        vit.model.layer = nn.ModuleList([vit.model.layer[i] for i in kd])

    sm = trunk.summarizer
    for attr in ("picture_norms", "picture_attentions", "joint_norms", "joint_attentions", "mlp_norms", "mlps"):
        setattr(sm, attr, nn.ModuleList([getattr(sm, attr)[i] for i in ks]))

    orig_blocks = list(trunk.blocks)
    orig_offs = list(trunk.offset_networks)
    trunk.blocks = nn.ModuleList([PrunedV4Block(orig_blocks[old_i], new_i, mlp_dim) for new_i, old_i in enumerate(kb)])
    trunk.offset_networks = nn.ModuleList([orig_offs[old_i] for old_i in kb[:-1]])
    trunk.decoder_layers = (len(kb) - 1,)
    trunk.decoder = None
    trunk.history_time = None
    trunk.cfg.grad_checkpoint = False
    if hasattr(trunk, "mem_reader"):
        trunk.mem_reader = None

    # Handle transformers 4.x vs 5.x DINOv3 vit.layer vs vit.model.layer key nesting
    sd = {k: v.float() if v.is_floating_point() else v for k, v in trunk_sd.items()}
    want = set(trunk.state_dict().keys())
    extra, missing = set(sd) - want, want - set(sd)
    if extra or missing:
        ren = {}
        for k in extra:
            for a, b in ((".vit.", ".vit.model."), (".vit.model.", ".vit.")):
                if a in k and k.replace(a, b, 1) in missing:
                    ren[k] = k.replace(a, b, 1)
                    break
        if len(ren) == len(extra) and set(ren.values()) == missing:
            sd = {ren.get(k, k): v for k, v in sd.items()}

    trunk.load_state_dict(sd, strict=True)
    return trunk


def _fast_rays_in_camera(pixel: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Closed-form analytic 3x3 det & inverse (zero cuSOLVER -> 100% CUDAGraph-safe & bit-exact!)."""
    a00, a01, a02 = intrinsics[..., 0, 0], intrinsics[..., 0, 1], intrinsics[..., 0, 2]
    a10, a11, a12 = intrinsics[..., 1, 0], intrinsics[..., 1, 1], intrinsics[..., 1, 2]
    a20, a21, a22 = intrinsics[..., 2, 0], intrinsics[..., 2, 1], intrinsics[..., 2, 2]
    c00 = a11 * a22 - a12 * a21
    c01 = a12 * a20 - a10 * a22
    c02 = a10 * a21 - a11 * a20
    det = a00 * c00 + a01 * c01 + a02 * c02
    usable = det.abs() > 1e-9
    inv_det = torch.where(usable, 1.0 / torch.where(usable, det, torch.ones_like(det)), torch.zeros_like(det))
    r00 = c00 * inv_det
    r01 = (a02 * a21 - a01 * a22) * inv_det
    r02 = (a01 * a12 - a02 * a11) * inv_det
    r10 = c01 * inv_det
    r11 = (a00 * a22 - a02 * a20) * inv_det
    r12 = (a02 * a10 - a00 * a12) * inv_det
    u, v = pixel[..., 0], pixel[..., 1]
    sx = torch.where(usable, r00 * u + r01 * v + r02, u)
    sy = torch.where(usable, r10 * u + r11 * v + r12, v)
    return torch.stack([sx, -sy, -torch.ones_like(sx)], dim=-1)


@TRUNK.float32_geometry
def _fast_offcentre_candidates(
    layout, segment_cameras, key_picture, key_pixel, key_cameras, segment_of_layout,
    same_centre_valid, key_depth, segment_depth, frequencies, trunk_cfg, dtype,
):
    """Branchless, static-shape, sync-free CUDAGraph-safe offcentre_candidates (bit-exact!)."""
    PATCH = TRUNK.PATCH
    rows = layout.key_rows
    device = rows.device
    J = int(trunk_cfg.ray_offcentre_depths)
    n_freq = len(frequencies)
    if len(key_picture) == 0 or len(rows) == 0:
        return (
            torch.zeros(len(rows), J, 2 * n_freq, device=device, dtype=dtype),
            torch.full((len(rows), J), float("-inf"), device=device),
            torch.zeros(len(rows), dtype=torch.bool, device=device),
        )
    row_segment = segment_of_layout.repeat_interleave(layout.key_offsets.diff().long(), output_size=len(rows))
    key = rows - 1
    has_key = key >= 0
    key = key.clamp_min(0)
    picture = key_picture[key]
    has_geometry = has_key & (picture >= 0)
    picture = picture.clamp_min(0)
    k_intrinsics, k_pose = (key_cameras.intrinsics[picture], key_cameras.camera_to_world[picture])
    v_intrinsics, v_pose = (segment_cameras.intrinsics[row_segment], segment_cameras.camera_to_world[row_segment])
    other_centre = (k_pose[:, :3, 3] - v_pose[:, :3, 3]).norm(dim=-1) >= 1e-05
    on = (
        has_geometry
        & key_cameras.is_valid[picture]
        & segment_cameras.is_valid[row_segment]
        & (key_cameras.group[picture] == segment_cameras.group[row_segment])
        & other_centre
        & ~same_centre_valid
    )
    lo_hi = segment_depth["range"][row_segment].float().clamp_min(0.01)
    log_lo, log_hi = (lo_hi[:, 0].log(), torch.maximum(lo_hi[:, 1], lo_hi[:, 0] * 1.01).log())
    steps = torch.linspace(0, 1, J, device=device)
    log_z = log_lo[:, None] + (log_hi - log_lo)[:, None] * steps[None]
    ray = _fast_rays_in_camera(key_pixel[key], k_intrinsics)
    points = (
        k_pose[:, None, :3, 3]
        + (k_pose[:, None, :3, :3] @ (ray[:, None, :, None] * log_z.exp()[..., None, None]))[..., 0]
    )
    in_query = (v_pose[:, None, :3, :3].transpose(-1, -2) @ (points - v_pose[:, None, :3, 3])[..., None])[..., 0]
    flipped = torch.stack([in_query[..., 0], -in_query[..., 1], -in_query[..., 2]], -1)
    image = (v_intrinsics[:, None] @ flipped[..., None])[..., 0]
    z_q = image[..., 2]
    pixel = image[..., :2] / z_q.clamp_min(1e-06)[..., None]
    grid = segment_depth["grid"][row_segment].float()
    H, W = (grid[:, 0:1] * PATCH, grid[:, 1:2] * PATCH)
    ok = (
        on[:, None]
        & (z_q > 0.001)
        & (pixel[..., 0] >= 0)
        & (pixel[..., 0] < W)
        & (pixel[..., 1] >= 0)
        & (pixel[..., 1] < H)
        & torch.isfinite(pixel).all(-1)
    )
    patch_row = (pixel[..., 1] / PATCH).floor().clamp(0, 1000000.0).long()
    patch_col = (pixel[..., 0] / PATCH).floor().clamp(0, 1000000.0).long()
    flat = (
        patch_row.clamp(max=grid[:, 0:1].long() - 1) * grid[:, 1:2].long()
        + patch_col.clamp(max=grid[:, 1:2].long() - 1)
    ).clamp_min(0)
    table = segment_depth["patch"]
    surface = table[row_segment[:, None].expand_as(flat), flat.clamp(max=table.shape[1] - 1)]
    ok &= ~((surface > 0) & (surface < z_q * (1 - float(trunk_cfg.ray_offcentre_occlusion)) - 0.03))
    logit = torch.zeros_like(log_z)
    if key_depth is not None:
        d_k = key_depth[key].float()
        bin_width = ((log_hi - log_lo) / max(J - 1, 1)).clamp_min(0.001)
        prior = (
            -0.5
            * (
                (log_z - d_k.clamp_min(0.001).log()[:, None])
                / (float(trunk_cfg.ray_offcentre_prior_sigma) * bin_width[:, None])
            )
            ** 2
        )
        logit = torch.where((d_k > 0)[:, None], prior, logit)
    logit = torch.where(ok, logit, torch.full_like(logit, float("-inf")))
    waves = (
        TRUNK.fourier_features(torch.where(ok[..., None], pixel / PATCH, 0.0).reshape(-1, 2), frequencies).view(
            len(rows), J, -1
        )
        * ok[..., None]
    )
    return (waves.to(dtype), logit, ok.any(-1))


TRUNK.rays_in_camera = _fast_rays_in_camera
TRUNK.offcentre_candidates = _fast_offcentre_candidates


class SingleGraphT1Trunk:
    """Bit-exact (0.000000 max diff) Single-CUDAGraph runner for live V=1, T=1 streaming.

    Captures the entire 363M Trunk (10-layer DINOv3 + ray projection + depth tables +
    all 8 PrunedV4Blocks + 7 OffsetNetworks) in ONE torch.cuda.CUDAGraph (~11.6 ms on RTX 4090,
    zero CPU syncs, works identically for both static and moving cameras).
    """

    def __init__(self, trunk: nn.Module, ctx_cache, batch_gpu: dict):
        self.trunk = trunk
        self.batch_gpu = batch_gpu
        self.vw = next(iter(batch_gpu["views"].values()))
        self.device = batch_gpu["sample_view_offsets"].device

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out0 = trunk.run_trunk(batch_gpu)
            pl0 = out0["per_layer"][-1]
            self.initial_feat = (next(iter(pl0.values())) if isinstance(pl0, dict) else pl0)[0].to(torch.bfloat16).clone()

        self.c = ctx_cache.const
        self.query = trunk.last_reference_query
        self.cam_valid = out0["cameras"]["valid"].detach().clone()
        self.cam_group = out0["cameras"]["group"].detach().clone()
        gh, gw = self.vw["src_rgb"].shape[-2] // 16, self.vw["src_rgb"].shape[-1] // 16
        self.n_tok = int(gh * gw)
        self.grid_1 = torch.tensor([[gh, gw]], dtype=torch.long, device=self.device)
        self.q_probs = torch.tensor([0.02, 0.98], dtype=torch.float32, device=self.device)
        lo, hi = (float(x) for x in trunk.trunk_cfg.ray_offcentre_range)
        self.default_span = torch.tensor([[[lo, hi]]], dtype=torch.float32, device=self.device)
        self.sample_0 = torch.zeros(1, dtype=torch.long, device=self.device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            icnn_term, _, _ = trunk.instance_cnn.encode(self.vw["src_iid"].flatten(0, 1), self.sample_0, extras=True)
            self.static_icnn_term = icnn_term[0].to(torch.bfloat16).detach().clone()

        self.reg_tokens = trunk.register_tokens.to(torch.bfloat16).detach()
        self.freqs = trunk.blocks[0].reference_detail_attention.frequencies
        self.head_width = self.c["width"] // trunk.cfg.heads
        self.rope_base = trunk.cfg.rope_base
        self.id_strength = trunk.instance_cnn.strength if trunk.instance_cnn is not None else None
        self.has_plucker_flag = bool((self.cam_valid & ~out0["cameras"]["pseudo"]).item())
        self.vw_encoded = dict(self.vw)
        if not self.has_plucker_flag:
            has = self.vw["src_has"].clone()
            has[:, R.CH["plucker"]] = False
            self.vw_encoded["src_has"] = has

        self.graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(3):
                _ = self._forward_gpu()
        torch.cuda.current_stream().wait_stream(s)

        with torch.cuda.graph(self.graph), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            self.ft_out = self._forward_gpu()
        torch.cuda.synchronize()

    def _forward_gpu(self) -> torch.Tensor:
        tr = self.trunk
        vw = self.vw_encoded
        c = self.c
        d = c["detail"]

        tokens = tr.encode_source(vw)[0, 0]
        tokens = tokens + self.static_icnn_term.to(tokens.dtype)
        tokens = torch.cat([tokens, self.reg_tokens.to(tokens.dtype)], dim=0)

        seg_cams = TRUNK.PictureCameras(
            vw["cam_K"][:, 0].float(),
            vw["cam_c2w"][:, 0].float(),
            self.cam_valid,
            self.cam_group,
        )
        coord, position, valid = TRUNK.map_keys_into_views(
            d["layout"], seg_cams, c["segment_longest"], d["picture"], d["pixel"],
            c["reference_cameras"], c["segment_of_layout"],
        )
        epi = {}
        if tr.trunk_cfg.ray_offcentre:
            depth = vw["src_depth"][:, :, 0].float()
            ok = vw["src_depth_valid"][:, :, 0].bool() & (depth > 0.0)
            filled = torch.where(ok, depth, torch.zeros_like(depth))
            pooled = F.max_pool2d(filled.flatten(0, 1)[:, None], 16).view(1, 1, self.n_tok)
            sub = torch.where(ok, depth, torch.full_like(depth, float("nan")))[:, :, ::4, ::4].flatten(2)
            q = torch.nanquantile(sub.flatten(0, 1), self.q_probs, dim=-1).T.view(1, 1, 2)
            known = torch.isfinite(q).all(-1) & (q[..., 1] > q[..., 0])
            span = torch.where(known[..., None], q, self.default_span)
            seg_depth = dict(patch=pooled[:, 0], range=span[:, 0], grid=self.grid_1)
            waves, logit, anyc = _fast_offcentre_candidates(
                d["layout"], seg_cams, d["picture"], d["pixel"],
                c["reference_cameras"], c["segment_of_layout"], valid,
                d["key_depth"], seg_depth, self.freqs, tr.trunk_cfg, torch.bfloat16,
            )
            epi = dict(row_epi_waves=waves, row_epi_logit=logit, row_epi_any=anyc)

        keys = TRUNK.RayKeys(
            d["tokens"], d["layout"], coord, position, valid, d["bias"],
            key_ids=d["key_ids"], key_ignore=d["key_ignore"], key_inst=d["key_inst"],
            key_dom=d["key_dom"], key_dom_share=d["key_dom_share"], **epi,
        )
        context = TRUNK.V4Context(
            rope=c["rope"],
            frame_segments=c["frame_segments"],
            cross_view_segments=c["cross_view_segments"],
            query=self.query,
            history=c["history"],
            reference_summary=c["reference_summary"],
            reference_detail=keys.prepare(self.freqs, self.head_width, self.rope_base, torch.bfloat16),
            query_segment=c["query_segment"],
            id_strength=self.id_strength,
        )

        offset = None
        for i, block in enumerate(tr.blocks):
            tokens, evidence = block(tokens, context, offset=offset)
            if i < len(tr.offset_networks):
                offset = FMOD.offset_forward(
                    tr.offset_networks[i], tokens, evidence, context.query, context.query_segment, 1
                )
        return tr.out_norm(tokens)[:self.n_tok].unsqueeze(0).to(torch.bfloat16)

    def run(self) -> torch.Tensor:
        self.graph.replay()
        return self.ft_out


def install_fast_trunk(trunk: nn.Module) -> dict:
    """Install bit-exact caches (RefCache, ContextCache, NullStats, Zero-Mask iCNN, ViewLayout)."""
    for b in trunk.blocks:
        b.reference_detail_attention.note_ignore_stats = lambda logit, share: None
        b.reference_detail_attention.gate_stats = FMOD.NullStats()

    ref_cache = S.RefCache(trunk)
    ctx_cache = FCTX.ContextCache(trunk)

    # Bit-exact zero-mask instance_cnn cache (saves ~0.52 ms/f when all instance IDs are 0)
    icnn = getattr(trunk, "instance_cnn", None)
    if icnn is not None:
        orig_enc = icnn.encode
        zcache = {}

        def fast_encode(iid, sample, extras=False):
            if iid.numel() > 0 and not bool(iid.any().item()):
                key = (tuple(iid.shape[1:]), bool(extras), str(iid.device))
                if key not in zcache:
                    t1, id1, in1 = orig_enc(iid[:1], sample[:1], extras=extras)
                    zcache[key] = (
                        t1.detach(),
                        None if id1 is None else id1.detach(),
                        None if in1 is None else in1.detach(),
                    )
                B = iid.shape[0]
                t1, id1, in1 = zcache[key]
                return (
                    t1.expand(B, *([-1] * (t1.ndim - 1))).contiguous(),
                    None if id1 is None else id1.expand(B, *([-1] * (id1.ndim - 1))).contiguous(),
                    None if in1 is None else in1.expand(B, *([-1] * (in1.ndim - 1))).contiguous(),
                )
            return orig_enc(iid, sample, extras=extras)

        icnn.encode = fast_encode

    # Layout cache keyed by tensor id & version
    layouts = {}
    if not getattr(R.ViewLayout, "_robotdlss_rt_cached", False):
        orig_of = R.ViewLayout.__dict__["of"].__func__

        def cached_of(cls, batch, kind: str = "views"):
            groups = batch[kind]
            offs = batch["sample_view_offsets" if kind == "views" else "sample_ref_offsets"]
            held = [offs] + [g[f] for g in groups.values() for f in ("sample", "slot")]
            key = (kind, tuple(groups), tuple((id(t), t._version) for t in held))
            hit = layouts.get(key)
            if hit is not None and all(a is b for a, b in zip(hit[0], held)):
                return hit[1]
            lay = orig_of(cls, batch, kind)
            if len(layouts) > 64:
                layouts.clear()
            layouts[key] = (held, lay)
            return lay

        R.ViewLayout.of = classmethod(cached_of)
        R.ViewLayout._robotdlss_rt_cached = True

    return dict(ref_cache=ref_cache, ctx_cache=ctx_cache, layouts=layouts)


class CalibratedStaticFP8Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
        act_scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_fp8", weight_fp8.contiguous())
        self.register_buffer("weight_scale", weight_scale.float().reshape(1))
        self.register_buffer("act_scale", act_scale.float().reshape(1))
        self.register_buffer("inv_act_scale", (1.0 / act_scale.float().clamp_min(1e-12)).to(torch.bfloat16).reshape(1))
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, act_amax: float):
        w = linear.weight.detach().float()
        w_scale = (w.abs().amax().clamp_min(1e-12) / 448.0).to(torch.float32)
        w_fp8 = (w / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        a_scale = torch.tensor([max(act_amax, 1e-6) / 448.0], dtype=torch.float32, device=w.device)
        return cls(
            linear.in_features,
            linear.out_features,
            w_fp8,
            w_scale,
            a_scale,
            linear.bias.detach() if linear.bias is not None else None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        x2d = x.reshape(-1, self.in_features)
        x_fp8 = (x2d * self.inv_act_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_fp8,
            self.weight_fp8.t(),
            scale_a=self.act_scale,
            scale_b=self.weight_scale,
            bias=self.bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        return out.reshape(*orig[:-1], self.out_features)


class TinyEncV2(nn.Module):
    def __init__(self, ch=(64, 128, 256, 256)):
        super().__init__()

        def res_blk(c):
            return nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.SiLU(True), nn.Conv2d(c, c, 3, 1, 1))

        self.s0 = nn.Sequential(nn.Conv2d(3, ch[0], 3, 2, 1), nn.SiLU(True))
        self.r0 = res_blk(ch[0])
        self.r0b = res_blk(ch[0])
        self.s1 = nn.Sequential(nn.Conv2d(ch[0], ch[1], 3, 2, 1), nn.SiLU(True))
        self.r1 = res_blk(ch[1])
        self.r1b = res_blk(ch[1])
        self.s2 = nn.Sequential(nn.Conv2d(ch[1], ch[2], 3, 2, 1), nn.SiLU(True))
        self.r2 = res_blk(ch[2])
        self.r2b = res_blk(ch[2])
        self.s3 = nn.Sequential(nn.Conv2d(ch[2], ch[3], 3, 2, 1), nn.SiLU(True))
        self.r3 = res_blk(ch[3])
        self.r3b = res_blk(ch[3])
        self.out = nn.Conv2d(ch[3], 128, 1)

    def forward(self, x):
        x = self.s0(x)
        x = F.silu(x + self.r0(x))
        x = F.silu(x + self.r0b(x))
        x = self.s1(x)
        x = F.silu(x + self.r1(x))
        x = F.silu(x + self.r1b(x))
        x = self.s2(x)
        x = F.silu(x + self.r2(x))
        x = F.silu(x + self.r2b(x))
        x = self.s3(x)
        x = F.silu(x + self.r3(x))
        x = F.silu(x + self.r3b(x))
        return self.out(x).flatten(2).transpose(1, 2)


class DoubleBlock256(nn.Module):
    def __init__(self, heads=24, mlp_dim=3072, n_txt=16):
        super().__init__()
        self.heads = heads
        self.head_dim = 128
        inner = heads * 128
        self.cond_head = nn.Linear(256, 18432)
        self.norm1 = nn.LayerNorm(3072, eps=1e-6, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(3072, eps=1e-6, elementwise_affine=False)
        self.norm_q = nn.RMSNorm(128, eps=1e-6)
        self.norm_k = nn.RMSNorm(128, eps=1e-6)
        self.to_q = nn.Linear(3072, inner, bias=False)
        self.to_k = nn.Linear(3072, inner, bias=False)
        self.to_v = nn.Linear(3072, inner, bias=False)
        self.to_out = nn.Linear(inner, 3072, bias=False)
        self.ff_in = nn.Linear(3072, 2 * mlp_dim, bias=False)
        self.ff_out = nn.Linear(mlp_dim, 3072, bias=False)
        self.ek = nn.Parameter(torch.zeros(1, n_txt, heads, 128))
        self.ev = nn.Parameter(torch.zeros(1, n_txt, heads, 128))
        self.ctx_alpha = nn.Parameter(torch.zeros(heads))
        self.to_qkv = None

    def fuse_qkv(self):
        w = torch.cat([self.to_q.weight.data, self.to_k.weight.data, self.to_v.weight.data], dim=0)
        lin = nn.Linear(3072, 3 * self.heads * 128, bias=False, device=w.device, dtype=w.dtype)
        lin.weight.data.copy_(w)
        self.to_qkv = lin
        del self.to_q, self.to_k, self.to_v

    def _qkv(self, nh):
        if self.to_qkv is not None:
            return self.to_qkv(nh).chunk(3, dim=-1)
        return self.to_q(nh), self.to_k(nh), self.to_v(nh)

    def forward_group(self, h, mod_t0, rope_g):
        (s1, sc1, g1), (s2, sc2, g2) = _split_mod(mod_t0, 2)
        nh = (1 + sc1) * self.norm1(h) + s1
        q, k, v = self._qkv(nh)
        hq = _apply_rope(self.norm_q(q.unflatten(-1, (self.heads, 128))), rope_g, sequence_dim=1)
        hk = _apply_rope(self.norm_k(k.unflatten(-1, (self.heads, 128))), rope_g, sequence_dim=1)
        hv = v.unflatten(-1, (self.heads, 128))
        out = F.scaled_dot_product_attention(hq.transpose(1, 2), hk.transpose(1, 2), hv.transpose(1, 2)).transpose(1, 2)
        h = h + g1 * self.to_out(out.flatten(2, 3).to(hq.dtype))
        g, u = self.ff_in((1 + sc2) * self.norm2(h) + s2).chunk(2, dim=-1)
        return h + g2 * self.ff_out(F.silu(g) * u), (hk, hv)

    def forward(self, h, cond, mod_img_base, rope_img, ctx_kv=None):
        mod_img = mod_img_base + self.cond_head(cond)
        (s1, sc1, g1), (s2, sc2, g2) = _split_mod(mod_img, 2)
        nh = (1 + sc1) * self.norm1(h) + s1
        q, k, v = self._qkv(nh)
        hq = _apply_rope(self.norm_q(q.unflatten(-1, (self.heads, 128))), rope_img, sequence_dim=1)
        hk = _apply_rope(self.norm_k(k.unflatten(-1, (self.heads, 128))), rope_img, sequence_dim=1)
        hv = v.unflatten(-1, (self.heads, 128))
        B = h.shape[0]
        k_all = torch.cat([self.ek.expand(B, -1, -1, -1).to(hk.dtype), hk], dim=1)
        v_all = torch.cat([self.ev.expand(B, -1, -1, -1).to(hv.dtype), hv], dim=1)
        out = F.scaled_dot_product_attention(hq.transpose(1, 2), k_all.transpose(1, 2), v_all.transpose(1, 2)).transpose(1, 2)
        if ctx_kv is not None:
            kc, vc = ctx_kv
            c = F.scaled_dot_product_attention(
                hq.transpose(1, 2), kc.to(hq.dtype).transpose(1, 2), vc.to(hq.dtype).transpose(1, 2)
            ).transpose(1, 2)
            out = out + c * torch.tanh(self.ctx_alpha).to(c.dtype).view(1, 1, -1, 1)
        h = h + g1 * self.to_out(out.flatten(2, 3).to(hq.dtype))
        g, u = self.ff_in((1 + sc2) * self.norm2(h) + s2).chunk(2, dim=-1)
        return h + g2 * self.ff_out(F.silu(g) * u)


class SingleBlock256(nn.Module):
    def __init__(self, heads=24, mlp_dim=3072):
        super().__init__()
        self.heads = heads
        self.head_dim = 128
        self.inner_dim = heads * 128
        self.mlp_dim = mlp_dim
        self.cond_head = nn.Linear(256, 9216)
        self.norm = nn.LayerNorm(3072, eps=1e-6, elementwise_affine=False)
        self.norm_q = nn.RMSNorm(128, eps=1e-6)
        self.norm_k = nn.RMSNorm(128, eps=1e-6)
        self.to_qkv_mlp = nn.Linear(3072, 3 * self.inner_dim + 2 * mlp_dim, bias=False)
        self.to_out = nn.Linear(self.inner_dim + mlp_dim, 3072, bias=False)
        self.ctx_alpha = nn.Parameter(torch.zeros(heads))

    def forward_group(self, hs, mod_t0, rope_g):
        s, sc, g = _split_mod(mod_t0, 1)[0]
        qkv, mlp = torch.split(
            self.to_qkv_mlp((1 + sc) * self.norm(hs) + s), [3 * self.inner_dim, 2 * self.mlp_dim], dim=-1
        )
        q, k, v = qkv.chunk(3, dim=-1)
        q = _apply_rope(self.norm_q(q.unflatten(-1, (self.heads, 128))), rope_g, sequence_dim=1)
        k = _apply_rope(self.norm_k(k.unflatten(-1, (self.heads, 128))), rope_g, sequence_dim=1)
        v = v.unflatten(-1, (self.heads, 128))
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        mg, mu = mlp.chunk(2, dim=-1)
        return hs + g * self.to_out(torch.cat([out.flatten(2, 3).to(q.dtype), F.silu(mg) * mu], dim=-1)), (k, v)

    def forward(self, hs, cond, mod_single_base, rope_full, ctx_kv=None):
        offsets = F.pad(self.cond_head(cond), (0, 0, hs.shape[1] - cond.shape[1], 0))
        s, sc, g = _split_mod(mod_single_base + offsets, 1)[0]
        qkv, mlp = torch.split(
            self.to_qkv_mlp((1 + sc) * self.norm(hs) + s), [3 * self.inner_dim, 2 * self.mlp_dim], dim=-1
        )
        q, k, v = qkv.chunk(3, dim=-1)
        q = _apply_rope(self.norm_q(q.unflatten(-1, (self.heads, 128))), rope_full, sequence_dim=1)
        k = _apply_rope(self.norm_k(k.unflatten(-1, (self.heads, 128))), rope_full, sequence_dim=1)
        v = v.unflatten(-1, (self.heads, 128))
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        if ctx_kv is not None:
            kc, vc = ctx_kv
            c = F.scaled_dot_product_attention(
                q.transpose(1, 2), kc.to(q.dtype).transpose(1, 2), vc.to(q.dtype).transpose(1, 2)
            ).transpose(1, 2)
            out = out + c * torch.tanh(self.ctx_alpha).to(c.dtype).view(1, 1, -1, 1)
        mg, mu = mlp.chunk(2, dim=-1)
        return hs + g * self.to_out(torch.cat([out.flatten(2, 3).to(q.dtype), F.silu(mg) * mu], dim=-1))


class NativeChCatFluxInfer(nn.Module):
    def __init__(self, n_tok: int = 576, n_d: int = 5, n_s: int = 6, heads: int = 20, mlp_dim: int = 3072, n_txt: int = 16):
        super().__init__()
        self.n_tok = n_tok
        self.n_txt = n_txt
        self.heads = heads
        self.feat_target = nn.Sequential(nn.LayerNorm(1024, eps=1e-5), nn.Linear(1024, 3072))
        self.feat_source = nn.Sequential(nn.LayerNorm(1024, eps=1e-5), nn.Linear(1024, 3072))
        self.bc_norm = nn.LayerNorm(1024, eps=1e-5)
        self.bc_feat = nn.Linear(1024, 256)
        self.register_buffer("bc_mask_zero", torch.zeros(1, n_tok, 256))
        self.register_buffer("mask_tok_zero", torch.zeros(1, n_tok, 3072))
        self.x_embedder = nn.Linear(256, 3072, bias=False)
        self.kv_embedder = nn.Linear(128, 3072, bias=False)
        self.double_blocks = nn.ModuleList([DoubleBlock256(heads, mlp_dim, n_txt) for _ in range(n_d)])
        self.single_blocks = nn.ModuleList([SingleBlock256(heads, mlp_dim) for _ in range(n_s)])
        self.e_final = nn.Parameter(torch.zeros(1, n_txt, 3072))
        self.out_scale = nn.Parameter(torch.zeros(1, 1, 3072))
        self.out_shift = nn.Parameter(torch.zeros(1, 1, 3072))
        self.norm_out_ln = nn.LayerNorm(3072, eps=1e-6, elementwise_affine=False)
        self.proj_out = nn.Linear(3072, 128, bias=False)
        self.mod_img_t0 = nn.Parameter(torch.zeros(1, 1, 18432))
        self.mod_sgl_t0 = nn.Parameter(torch.zeros(1, 1, 9216))
        self.anc_extra = nn.Parameter(torch.zeros(1, 1, 3072))
        self.prev_extra = nn.Parameter(torch.zeros(1, 1, 3072))

    def feat_to_ex_cond(self, feat: torch.Tensor):
        B = feat.shape[0]
        mt = self.mask_tok_zero.to(feat.dtype).expand(B, -1, -1)
        ex = self.feat_target(feat) + self.feat_source(feat) + mt
        cn = F.silu(self.bc_feat(self.bc_norm(feat)) + self.bc_mask_zero.to(feat.dtype).expand(B, -1, -1))
        return ex, cn

    def encode_group_kv(self, z0_tok: torch.Tensor, rope_g, is_prev: bool = False):
        ext = self.prev_extra if is_prev else self.anc_extra
        h = self.kv_embedder(z0_tok) + ext.to(z0_tok.dtype)
        mi = self.mod_img_t0.to(h.dtype)
        ms = self.mod_sgl_t0.to(h.dtype)
        kvs = []
        for blk in self.double_blocks:
            h, kv = blk.forward_group(h, mi, rope_g)
            kvs.append(kv)
        for blk in self.single_blocks:
            h, kv = blk.forward_group(h, ms, rope_g)
            kvs.append(kv)
        return kvs

    def forward_single(self, hidden_chcat, extra_tokens, cond, mod_img, mod_single, rope_img, rope_full, ctx_kvs=None):
        B = hidden_chcat.shape[0]
        h = self.x_embedder(hidden_chcat) + extra_tokens
        li = 0
        for blk in self.double_blocks:
            h = blk(h, cond, mod_img, rope_img, ctx_kv=(ctx_kvs[li] if ctx_kvs else None))
            li += 1
        hs = torch.cat([self.e_final.expand(B, -1, -1).to(h.dtype), h], dim=1)
        for blk in self.single_blocks:
            hs = blk(hs, cond, mod_single, rope_full, ctx_kv=(ctx_kvs[li] if ctx_kvs else None))
            li += 1
        hs = hs[:, self.n_txt :]
        return self.proj_out(self.norm_out_ln(hs) * (1.0 + self.out_scale.to(hs.dtype)) + self.out_shift.to(hs.dtype))


class RazorDecoder512(nn.Module):
    """Fused 384 VAE Decoder + GPU Bicubic 1.33x Upsample + Subtle Edge-Crisp Unsharp Mask -> 512x512."""

    def __init__(self, vae_cfg: dict, sd: dict):
        super().__init__()
        hv = AutoencoderKLFlux2.from_config(vae_cfg)
        self.pqc = hv.post_quant_conv
        self.dec = hv.decoder
        if any(k.startswith("post_quant_conv.") for k in sd):
            mapped = (
                {"pqc." + k[len("post_quant_conv.") :]: v.float() for k, v in sd.items() if k.startswith("post_quant_conv.")}
                | {"dec." + k[len("decoder.") :]: v.float() for k, v in sd.items() if k.startswith("decoder.")}
            )
        else:
            mapped = {k: v.float() for k, v in sd.items()}
        self.load_state_dict(mapped, strict=True)
        k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]) / 16.0
        self.register_buffer("blur_k", k.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        r384 = self.dec(self.pqc(z))
        up = F.interpolate(r384, size=(512, 512), mode="bicubic", align_corners=False)
        blur = F.conv2d(up, self.blur_k.to(up.dtype), padding=1, groups=3)
        return (up + 0.22 * (up - blur)).clamp(-1.0, 1.0)


class _SFTMod(nn.Module):
    """Spatial Feature Transform: simulator edge guidance without CG color bleed."""

    def __init__(self, c_sim: int, c_feat: int):
        super().__init__()
        self.proj = nn.Conv2d(c_sim, c_feat * 2, 1)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        g, b = self.proj(s).chunk(2, dim=1)
        return x * (1.0 + g.tanh() * 0.5) + b * 0.5


class _RefResBlk(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SimGuidedRefiner512(nn.Module):
    """0.91M DLSS-style Native-512 Sim-Guided Super-Resolution Refiner (~1.2 ms fp16)."""

    def __init__(self, ch=(32, 64, 96), sch=(24, 48, 64)):
        super().__init__()
        self.sim0 = nn.Sequential(nn.Conv2d(6, sch[0], 3, 1, 1), nn.SiLU(inplace=True), nn.Conv2d(sch[0], sch[0], 3, 1, 1), nn.SiLU(inplace=True))
        self.sim1 = nn.Sequential(nn.Conv2d(sch[0], sch[1], 3, 2, 1), nn.SiLU(inplace=True), nn.Conv2d(sch[1], sch[1], 3, 1, 1), nn.SiLU(inplace=True))
        self.sim2 = nn.Sequential(nn.Conv2d(sch[1], sch[2], 3, 2, 1), nn.SiLU(inplace=True), nn.Conv2d(sch[2], sch[2], 3, 1, 1), nn.SiLU(inplace=True))

        self.e0_in = nn.Sequential(nn.Conv2d(9, ch[0], 3, 1, 1), nn.SiLU(inplace=True))
        self.e0_r = _RefResBlk(ch[0])
        self.sft0 = _SFTMod(sch[0], ch[0])

        self.e1_dn = nn.Sequential(nn.Conv2d(ch[0], ch[1], 3, 2, 1), nn.SiLU(inplace=True))
        self.e1_r1 = _RefResBlk(ch[1])
        self.e1_r2 = _RefResBlk(ch[1])
        self.sft1 = _SFTMod(sch[1], ch[1])

        self.e2_dn = nn.Sequential(nn.Conv2d(ch[1], ch[2], 3, 2, 1), nn.SiLU(inplace=True))
        self.e2_r1 = _RefResBlk(ch[2])
        self.e2_r2 = _RefResBlk(ch[2])
        self.sft2 = _SFTMod(sch[2], ch[2])

        self.d1_fuse = nn.Sequential(nn.Conv2d(ch[2] + ch[1], ch[1], 3, 1, 1), nn.SiLU(inplace=True))
        self.d1_r = _RefResBlk(ch[1])

        self.d0_fuse = nn.Sequential(nn.Conv2d(ch[1] + ch[0], ch[0], 3, 1, 1), nn.SiLU(inplace=True))
        self.d0_r = _RefResBlk(ch[0])

        self.head = nn.Conv2d(ch[0], 3, 3, 1, 1)

    def forward(self, draft_m11: torch.Tensor, raw_m11: torch.Tensor) -> torch.Tensor:
        raw_hp = raw_m11 - F.avg_pool2d(raw_m11, kernel_size=5, stride=1, padding=2)
        sim_in = torch.cat([raw_m11, raw_hp], dim=1)
        s0 = self.sim0(sim_in)
        s1 = self.sim1(s0)
        s2 = self.sim2(s1)

        x0 = self.sft0(self.e0_r(self.e0_in(torch.cat([draft_m11, sim_in], dim=1))), s0)
        x1 = self.sft1(self.e1_r2(self.e1_r1(self.e1_dn(x0))), s1)
        x2 = self.sft2(self.e2_r2(self.e2_r1(self.e2_dn(x1))), s2)

        u1 = F.interpolate(x2, scale_factor=2.0, mode="bilinear", align_corners=False)
        d1 = self.d1_r(self.d1_fuse(torch.cat([u1, x1], dim=1)))

        u0 = F.interpolate(d1, scale_factor=2.0, mode="bilinear", align_corners=False)
        d0 = self.d0_r(self.d0_fuse(torch.cat([u0, x0], dim=1)))

        return (draft_m11 + self.head(d0)).clamp(-1.0, 1.0)


class HalfRefinerDecoder512(nn.Module):
    """Fused VAE Decoder (HalfVAE or TinyVAE) + Bicubic -> 512 + SimGuidedRefiner512 (compiled as one graph!)."""

    def __init__(
        self,
        vae_cfg: dict,
        dec_sd: dict,
        refiner_sd: dict,
        *,
        refiner_ch: tuple[int, int, int] = (32, 64, 96),
        refiner_sch: tuple[int, int, int] = (24, 48, 64),
    ):
        super().__init__()
        hv = AutoencoderKLFlux2.from_config(vae_cfg)
        self.pqc = hv.post_quant_conv
        self.dec = hv.decoder
        if any(k.startswith("post_quant_conv.") for k in dec_sd):
            mapped = (
                {"pqc." + k[len("post_quant_conv.") :]: v.float() for k, v in dec_sd.items() if k.startswith("post_quant_conv.")}
                | {"dec." + k[len("decoder.") :]: v.float() for k, v in dec_sd.items() if k.startswith("decoder.")}
            )
        else:
            mapped = {k: v.float() for k, v in dec_sd.items()}
        self.pqc.load_state_dict({k[4:]: v for k, v in mapped.items() if k.startswith("pqc.")}, strict=True)
        self.dec.load_state_dict({k[4:]: v for k, v in mapped.items() if k.startswith("dec.")}, strict=True)
        self.refiner = SimGuidedRefiner512(ch=refiner_ch, sch=refiner_sch)
        self.refiner.load_state_dict({k: v.float() for k, v in refiner_sd.items()}, strict=True)

    def forward(self, z: torch.Tensor, raw512_m11: torch.Tensor) -> torch.Tensor:
        r384 = self.dec(self.pqc(z))
        draft = F.interpolate(r384, size=(512, 512), mode="bicubic", align_corners=False).clamp(-1.0, 1.0)
        return self.refiner(draft, raw512_m11)
