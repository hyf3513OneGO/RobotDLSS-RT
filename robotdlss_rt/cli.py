"""Command-line interface for RobotDLSS-RT (`robotdlss-rt render`, `robotdlss-rt bench`)."""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from .api import SPEEDS, TIERS, RobotDLSS


def _cmd_render(args: argparse.Namespace) -> None:
    model = RobotDLSS.from_pretrained(args.model, tier=args.tier, device=args.device, speed=args.speed)
    _, info = model.render_clip(
        args.clip_dir,
        out_dir=args.out_dir,
        max_frames=args.max_frames,
        video=not args.png,
        short_side=args.short_side,
    )
    print(f"[robotdlss-rt] rendered {info['frames']} frames at {info['fps']} FPS ({info['ms_per_camera_frame']} ms/f) -> {args.out_dir}")


def _cmd_bench(args: argparse.Namespace) -> None:
    model = RobotDLSS.from_pretrained(args.model, tier=args.tier, device=args.device, speed=args.speed)
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 255, (384, 384, 3), dtype=np.uint8)
    rgb = rng.integers(0, 255, (384, 384, 3), dtype=np.uint8)
    dep = np.full((384, 384), 1.5, dtype=np.float32)
    c2w = np.eye(4, dtype=np.float64)

    session = model.stream(ref, fovy=60.0, convention="opengl")
    for _ in range(5):
        _ = session.step(rgb, depth=dep, cam_to_world=c2w)
    session.reset()

    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.frames):
        _ = session.step(rgb, depth=dep, cam_to_world=c2w)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    ms_cpu = (time.perf_counter() - t0) * 1000.0 / args.frames

    if model.device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(args.frames):
        _ = session.step_tensor(rgb, depth=dep, cam_to_world=c2w)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    ms_gpu = (time.perf_counter() - t1) * 1000.0 / args.frames

    vram_str = ""
    if model.device.type == "cuda":
        a = torch.cuda.max_memory_allocated() / 1e9
        r = torch.cuda.max_memory_reserved() / 1e9
        vram_str = f" | PeakVRAM={a:.2f}/{r:.2f} GB"
    print(
        f"[robotdlss-rt bench | speed={args.speed}] "
        f"step()={ms_cpu:.2f} ms ({1000.0/ms_cpu:.1f} FPS) | "
        f"step_tensor()={ms_gpu:.2f} ms ({1000.0/ms_gpu:.1f} FPS){vram_str}"
    )
    session.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="robotdlss-rt", description="RobotDLSS-RT: real-time 512x512 sim-to-real renderer")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ren = sub.add_parser("render", help="Render a RobotDLSS clip folder")
    p_ren.add_argument("clip_dir", help="Input clip directory containing views and refs/")
    p_ren.add_argument("-o", "--out-dir", required=True, help="Output directory for rendered MP4/PNGs")
    p_ren.add_argument("--model", default=None, help="Path to safetensors dir, .pt bundle, or HF Hub repo id")
    p_ren.add_argument("--tier", default=None, choices=TIERS, help="Weight tier when loading from HF Hub or root dir (30fps/50fps/100fps)")
    p_ren.add_argument("--speed", default="balanced", choices=SPEEDS, help="Speed preset (default: balanced, honors bundle tier defaults)")
    p_ren.add_argument("--device", default="cuda")
    p_ren.add_argument("--short-side", type=int, default=512)
    p_ren.add_argument("--max-frames", type=int, default=0)
    p_ren.add_argument("--png", action="store_true", help="Write PNG frames instead of MP4")
    p_ren.set_defaults(func=_cmd_render)

    p_bench = sub.add_parser("bench", help="Benchmark live T=1 streaming throughput & VRAM")
    p_bench.add_argument("--model", default=None, help="Path to safetensors dir, .pt bundle, or HF Hub repo id")
    p_bench.add_argument("--tier", default=None, choices=TIERS, help="Weight tier when loading from HF Hub or root dir (30fps/50fps/100fps)")
    p_bench.add_argument("--speed", default="balanced", choices=SPEEDS)
    p_bench.add_argument("--device", default="cuda")
    p_bench.add_argument("--frames", type=int, default=64)
    p_bench.set_defaults(func=_cmd_bench)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
