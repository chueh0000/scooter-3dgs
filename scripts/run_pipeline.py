#!/usr/bin/env python3
"""End-to-end 4K video -> sharp frames -> GPU COLMAP -> 3DGS training pipeline.

Example:
    .venv/bin/python scripts/run_pipeline.py \
        --video inputs/scooter.mov \
        --name scooter
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 72}")
    print(f"[PIPELINE] {label}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'=' * 72}\n")
    t0 = time.time()
    subprocess.run(cmd, check=True)
    dt = time.time() - t0
    print(f"\n[PIPELINE] Completed '{label}' in {dt:.1f}s.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full 4K iPhone Video -> 3D Gaussian Splatting pipeline."
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path to the input 4K .mov / .mp4 video file.",
    )
    parser.add_argument(
        "--name",
        type=str,
        required=True,
        help="Project/scene name (used under datasets/<name> and outputs/<name>).",
    )

    # Stage 1: Frame extraction options
    parser.add_argument(
        "--target_frames",
        type=int,
        default=200,
        help="Approximate number of sharpest frames to extract (default: 200).",
    )
    parser.add_argument(
        "--oversample",
        type=float,
        default=3.0,
        help="Candidate oversampling ratio for motion-blur rejection (default: 3.0).",
    )
    parser.add_argument(
        "--force_sdr",
        choices=["auto", "always", "never"],
        default="auto",
        help="HDR-to-SDR Rec.709 tone-mapping mode (default: auto).",
    )

    # Stage 2: COLMAP options
    parser.add_argument(
        "--matcher",
        choices=["auto", "exhaustive", "sequential"],
        default="auto",
        help="COLMAP feature matching mode (default: auto -> exhaustive for <=250 frames).",
    )
    parser.add_argument(
        "--camera_model",
        type=str,
        default="OPENCV",
        help="COLMAP camera model before pinhole undistortion (default: OPENCV).",
    )

    # Stage 3: 3DGS training options
    parser.add_argument(
        "--strategy",
        choices=["mcmc", "default"],
        default="mcmc",
        help="3DGS densification strategy (default: mcmc).",
    )
    parser.add_argument(
        "--cap_max",
        type=int,
        default=1_000_000,
        help="MCMC max Gaussian budget for 6 GB VRAM safety (default: 1,000,000).",
    )
    parser.add_argument(
        "--data_factor",
        type=int,
        default=2,
        help="Training downsample factor from 4K (default: 2 -> 1920x1080).",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=30_000,
        help="Total 3DGS training steps (default: 30000).",
    )
    parser.add_argument(
        "--bilateral_grid",
        action="store_true",
        help="Enable bilateral grid appearance correction if outdoor lighting shifted.",
    )
    parser.add_argument(
        "--pose_opt",
        action="store_true",
        help="Enable joint camera pose refinement during 3DGS training.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for live viser viewer during training (default: 8080).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable live viewer during training and exit automatically on completion.",
    )
    parser.add_argument(
        "--disable_video",
        action="store_true",
        help="Skip trajectory MP4 preview rendering during evaluation.",
    )

    # Stage skipping for easy re-runs
    parser.add_argument("--skip_extract", action="store_true", help="Skip frame extraction.")
    parser.add_argument("--skip_colmap", action="store_true", help="Skip COLMAP SfM.")
    parser.add_argument("--skip_train", action="store_true", help="Skip 3DGS training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_root = WORKSPACE_ROOT / "datasets" / args.name
    raw_frames_dir = dataset_root / "raw_frames"
    colmap_work_dir = dataset_root / "colmap_work"
    undistorted_dir = dataset_root / "undistorted"
    result_dir = WORKSPACE_ROOT / "outputs" / args.name

    t_start = time.time()

    if not args.skip_extract:
        run_step(
            "1/3 Extracting sharp frames (blur-filtered)",
            [
                sys.executable,
                str(SCRIPTS_DIR / "01_extract_frames.py"),
                "--video",
                str(args.video.resolve()),
                "--output_dir",
                str(raw_frames_dir),
                "--target_frames",
                str(args.target_frames),
                "--oversample",
                str(args.oversample),
                "--force_sdr",
                args.force_sdr,
            ],
        )

    if not args.skip_colmap:
        run_step(
            "2/3 Running GPU COLMAP SfM + Pinhole Undistortion + Image Pyramids",
            [
                sys.executable,
                str(SCRIPTS_DIR / "02_run_colmap.py"),
                "--image_dir",
                str(raw_frames_dir),
                "--work_dir",
                str(colmap_work_dir),
                "--output_dir",
                str(undistorted_dir),
                "--matcher",
                args.matcher,
                "--camera_model",
                args.camera_model,
            ],
        )

    if not args.skip_train:
        train_cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "03_train_3dgs.py"),
            "--data_dir",
            str(undistorted_dir),
            "--result_dir",
            str(result_dir),
            "--strategy",
            args.strategy,
            "--cap_max",
            str(args.cap_max),
            "--data_factor",
            str(args.data_factor),
            "--max_steps",
            str(args.max_steps),
            "--port",
            str(args.port),
        ]
        if args.bilateral_grid:
            train_cmd.append("--bilateral_grid")
        if args.pose_opt:
            train_cmd.append("--pose_opt")
        if args.headless:
            train_cmd.append("--headless")
        if args.disable_video:
            train_cmd.append("--disable_video")

        run_step("3/3 Training 3D Gaussian Splatting model (gsplat)", train_cmd)

    total_min = (time.time() - t_start) / 60.0
    print(f"\n[PIPELINE] All requested stages completed in {total_min:.1f} minutes.")
    print(f"  Dataset : {undistorted_dir}")
    print(f"  Outputs : {result_dir}")
    print(f"  PLY dir : {result_dir / 'ply'}")
    print(
        f"  View    : {sys.executable} {SCRIPTS_DIR / '04_view_splat.py'} "
        f"--result_dir {result_dir}"
    )


if __name__ == "__main__":
    main()
