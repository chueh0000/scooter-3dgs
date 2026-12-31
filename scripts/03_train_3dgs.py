#!/usr/bin/env python3
"""Train a 3D Gaussian Splatting model using gsplat, tuned for 6 GB VRAM GPUs.

Wraps third_party/gsplat/examples/simple_trainer.py with safe defaults for an
RTX 3060 Laptop GPU (6 GB VRAM):
  - MCMC densification strategy with deterministic Gaussian cap (--cap_max)
  - Packed rasterization mode (--packed) for minimal VRAM overhead
  - 2x supersampled training resolution from 4K (1920x1080 via --data_factor 2)
  - Automatic standard 3DGS .ply export (--save_ply) compatible with SuperSplat,
    Blender, Three.js, Unity, Unreal, and 04_view_splat.py.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
GSPLAT_EXAMPLES_DIR = WORKSPACE_ROOT / "third_party" / "gsplat" / "examples"
SIMPLE_TRAINER = GSPLAT_EXAMPLES_DIR / "simple_trainer.py"


def build_train_command(args: argparse.Namespace) -> list[str]:
    """Construct the simple_trainer.py CLI command."""
    if not SIMPLE_TRAINER.is_file():
        raise FileNotFoundError(
            f"gsplat simple_trainer.py not found at {SIMPLE_TRAINER}. "
            "Verify the gsplat checkout in third_party/gsplat."
        )

    data_dir = args.data_dir.resolve()
    result_dir = args.result_dir.resolve()
    result_dir.mkdir(parents=True, exist_ok=True)

    # Verify expected image pyramid exists when data_factor > 1
    if args.data_factor > 1:
        expected_img_dir = data_dir / f"images_{args.data_factor}"
        if not expected_img_dir.is_dir():
            raise FileNotFoundError(
                f"Expected downscaled image folder {expected_img_dir} for "
                f"--data_factor {args.data_factor}. Re-run 02_run_colmap.py or "
                "adjust --data_factor."
            )

    eval_steps = [s for s in [7000, args.max_steps] if s <= args.max_steps]
    save_steps = sorted(set(eval_steps))
    ply_steps = sorted(set(eval_steps))

    cmd = [
        sys.executable,
        str(SIMPLE_TRAINER),
        args.strategy,
        "--data_dir",
        str(data_dir),
        "--result_dir",
        str(result_dir),
        "--data_factor",
        str(args.data_factor),
        "--max_steps",
        str(args.max_steps),
        "--test_every",
        str(args.test_every),
        "--render_traj_path",
        args.render_traj_path,
        "--port",
        str(args.port),
        "--save_ply",
        "--eval_steps",
        *[str(s) for s in eval_steps],
        "--save_steps",
        *[str(s) for s in save_steps],
        "--ply_steps",
        *[str(s) for s in ply_steps],
    ]

    if args.packed:
        cmd.append("--packed")
    if args.sh_fp16:
        cmd.append("--sh_fp16")
    if args.antialiased:
        cmd.append("--antialiased")
    if args.headless:
        cmd.append("--disable_viewer")
    if args.disable_video:
        cmd.append("--disable_video")
    if args.bilateral_grid:
        cmd.extend(["--post_processing", "bilateral_grid"])
    if args.pose_opt:
        cmd.append("--pose_opt")

    if args.strategy == "mcmc":
        cmd.extend(["--strategy.cap-max", str(args.cap_max)])

    if args.extra_args:
        cmd.extend(args.extra_args)

    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 3DGS with gsplat (RTX 3060 6 GB VRAM optimized profile)."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Path to undistorted COLMAP dataset directory (contains images/ and sparse/0/).",
    )
    parser.add_argument(
        "--result_dir",
        type=Path,
        required=True,
        help="Output directory for checkpoints, renders, stats, and .ply exports.",
    )
    parser.add_argument(
        "--strategy",
        choices=["mcmc", "default"],
        default="mcmc",
        help="Densification strategy (default: mcmc — deterministic cap, ideal for 6 GB VRAM).",
    )
    parser.add_argument(
        "--cap_max",
        type=int,
        default=1_000_000,
        help="Max Gaussian budget for MCMC strategy (default: 1,000,000; lower to 600000 if tight on VRAM).",
    )
    parser.add_argument(
        "--data_factor",
        type=int,
        default=2,
        help="Resolution downsample factor (default: 2 -> 1920x1080 from 4K; use 4 for faster drafts).",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=30_000,
        help="Total optimization iterations (default: 30000; 7000 is good for fast previews).",
    )
    parser.add_argument(
        "--test_every",
        type=int,
        default=8,
        help="Hold out 1 of every N images for evaluation metrics (default: 8).",
    )
    parser.add_argument(
        "--packed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use packed rasterization for lower GPU memory usage (default: enabled).",
    )
    parser.add_argument(
        "--sh_fp16",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use fp16 spherical harmonics kernel input to save extra VRAM.",
    )
    parser.add_argument(
        "--antialiased",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Mip-Splatting anti-aliasing (cleaner thin scooter spokes/cables; default: enabled).",
    )
    parser.add_argument(
        "--bilateral_grid",
        action="store_true",
        help="Enable per-view bilateral grid appearance compensation (helpful if outdoor lighting shifted).",
    )
    parser.add_argument(
        "--pose_opt",
        action="store_true",
        help="Jointly refine COLMAP camera extrinsics during training.",
    )
    parser.add_argument(
        "--render_traj_path",
        choices=["ellipse", "interp", "spiral", "raw"],
        default="ellipse",
        help="Trajectory style for rendered preview video (default: ellipse).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for live viser web viewer (default: 8080).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable the live viser web viewer (lowest VRAM and exits immediately after training).",
    )
    parser.add_argument(
        "--disable_video",
        action="store_true",
        help="Skip rendering trajectory MP4 preview videos during evaluation.",
    )
    parser.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Optional extra flags passed directly to gsplat simple_trainer.py (prefix with --).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Strip leading '--' separator if provided before extra_args
    if args.extra_args and args.extra_args[0] == "--":
        args.extra_args = args.extra_args[1:]

    cmd = build_train_command(args)

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env["PYTHONPATH"] = (
        f"{GSPLAT_EXAMPLES_DIR}:{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else str(GSPLAT_EXAMPLES_DIR)
    )
    # Reduce PyTorch CUDA allocator fragmentation on 6 GB VRAM cards
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    print("[03_train_3dgs] Launching gsplat training:")
    print("  " + " ".join(cmd))
    if not args.headless:
        print(f"[03_train_3dgs] Live interactive viewer will be available at http://localhost:{args.port}")

    subprocess.run(cmd, cwd=str(GSPLAT_EXAMPLES_DIR), env=env, check=True)

    ply_dir = args.result_dir.resolve() / "ply"
    ply_files = sorted(ply_dir.glob("*.ply")) if ply_dir.is_dir() else []
    if ply_files:
        print(f"[03_train_3dgs] Training complete! Exported PLY files:")
        for p in ply_files:
            size_mb = p.stat().st_size / (1024 * 1024)
            print(f"  - {p} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
