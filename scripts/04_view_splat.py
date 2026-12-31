#!/usr/bin/env python3
"""Launch the local interactive 3D Gaussian Splatting web viewer (viser + gsplat).

Accepts either:
  - A direct .ply file (--ply outputs/scooter/ply/point_cloud_29999.ply)
  - A direct .pt checkpoint (--ckpt outputs/scooter/ckpts/ckpt_29999_rank0.pt)
  - A result directory (--result_dir outputs/scooter) from which the latest
    .ply (or .pt checkpoint) is automatically selected.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
GSPLAT_EXAMPLES_DIR = WORKSPACE_ROOT / "third_party" / "gsplat" / "examples"
SIMPLE_VIEWER = GSPLAT_EXAMPLES_DIR / "simple_viewer.py"


def _step_sort_key(path: Path) -> int:
    match = re.search(r"(\d+)", path.stem)
    return int(match.group(1)) if match else -1


def resolve_target(
    ply: Path | None,
    ckpt: Path | None,
    result_dir: Path | None,
) -> tuple[Path | None, Path | None, Path]:
    """Resolve the PLY or checkpoint to display and the viewer output directory."""
    if ply is not None:
        if not ply.is_file():
            raise FileNotFoundError(f"PLY file not found: {ply}")
        return ply.resolve(), None, ply.resolve().parent

    if ckpt is not None:
        if not ckpt.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt}")
        return None, ckpt.resolve(), ckpt.resolve().parent

    if result_dir is None:
        raise ValueError("Specify one of --ply, --ckpt, or --result_dir.")

    result_dir = result_dir.resolve()
    ply_dir = result_dir / "ply"
    if ply_dir.is_dir():
        ply_files = sorted(ply_dir.glob("*.ply"), key=_step_sort_key)
        if ply_files:
            return ply_files[-1], None, result_dir

    ckpt_dir = result_dir / "ckpts"
    if ckpt_dir.is_dir():
        ckpt_files = sorted(ckpt_dir.glob("*.pt"), key=_step_sort_key)
        if ckpt_files:
            return None, ckpt_files[-1], result_dir

    raise FileNotFoundError(
        f"No .ply or .pt files found inside {result_dir}/ply or {result_dir}/ckpts"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive local browser viewer for trained 3DGS .ply or .pt models."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ply", type=Path, help="Path to a trained 3DGS .ply file.")
    group.add_argument("--ckpt", type=Path, help="Path to a gsplat .pt checkpoint file.")
    group.add_argument(
        "--result_dir",
        type=Path,
        help="Training output folder (auto-selects latest .ply or .pt).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Local HTTP port for the interactive web viewer (default: 8080).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not SIMPLE_VIEWER.is_file():
        raise FileNotFoundError(f"gsplat simple_viewer.py not found at {SIMPLE_VIEWER}")

    ply_path, ckpt_path, out_dir = resolve_target(args.ply, args.ckpt, args.result_dir)

    cmd = [
        sys.executable,
        str(SIMPLE_VIEWER),
        "--output_dir",
        str(out_dir),
        "--port",
        str(args.port),
    ]
    if ply_path is not None:
        cmd.extend(["--ply", str(ply_path)])
        print(f"[04_view_splat] Loading PLY: {ply_path}")
    elif ckpt_path is not None:
        cmd.extend(["--ckpt", str(ckpt_path)])
        print(f"[04_view_splat] Loading checkpoint: {ckpt_path}")

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env["PYTHONPATH"] = (
        f"{GSPLAT_EXAMPLES_DIR}:{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else str(GSPLAT_EXAMPLES_DIR)
    )

    print(f"[04_view_splat] Open http://localhost:{args.port} in your browser (Ctrl+C to stop).")
    subprocess.run(cmd, cwd=str(GSPLAT_EXAMPLES_DIR), env=env, check=True)


if __name__ == "__main__":
    main()
