#!/usr/bin/env python3
"""GPU-accelerated COLMAP SfM, pinhole undistortion, and image pyramid builder.

Uses pycolmap-cuda12 (CUDA SIFT extraction & matching) with CameraMode.SINGLE
for locked-lens iPhone 12 Pro Blackmagic Camera footage, then undistorts to a
clean PINHOLE camera model under:
    <output_dir>/
        images/         (full-res undistorted pinhole frames)
        images_2/       (1/2 scale Lanczos PNGs — default for 6 GB VRAM 3DGS)
        images_4/       (1/4 scale Lanczos PNGs — fast draft training)
        sparse/0/       (cameras.bin, images.bin, points3D.bin)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
import pycolmap
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(image_dir: Path) -> list[Path]:
    return sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def build_image_pyramids(
    undistorted_images_dir: Path,
    output_dir: Path,
    factors: tuple[int, ...] = (2, 4),
    num_workers: int | None = None,
) -> None:
    """Create downscaled PNG pyramids (images_2, images_4) using Lanczos resampling.

    Saving downscaled images as .png avoids gsplat's automatic JPEG->PNG
    re-resizing fallback and preserves maximum detail from 4K frames.
    """
    src_files = list_images(undistorted_images_dir)
    if not src_files:
        raise RuntimeError(f"No undistorted images found in {undistorted_images_dir}")

    workers = num_workers or min(8, os.cpu_count() or 4)

    for factor in factors:
        dst_dir = output_dir / f"images_{factor}"
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        def _resize_one(src_path: Path) -> None:
            dst_path = dst_dir / f"{src_path.stem}.png"
            with Image.open(src_path) as img:
                rgb = img.convert("RGB")
                new_w = max(1, int(round(rgb.width / factor)))
                new_h = max(1, int(round(rgb.height / factor)))
                resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
                resized.save(dst_path, format="PNG", compress_level=3)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(
                tqdm(
                    pool.map(_resize_one, src_files),
                    total=len(src_files),
                    desc=f"Building images_{factor} (1/{factor}x PNG)",
                    unit="img",
                )
            )


def normalize_sparse_layout(output_dir: Path) -> Path:
    """Ensure COLMAP binary model lives under <output_dir>/sparse/0/."""
    sparse_dir = output_dir / "sparse"
    sparse_0 = sparse_dir / "0"
    sparse_0.mkdir(parents=True, exist_ok=True)

    for fname in ("cameras.bin", "images.bin", "points3D.bin", "frames.bin", "rigs.bin"):
        src = sparse_dir / fname
        if src.is_file():
            shutil.move(str(src), str(sparse_0 / fname))

    return sparse_0


def run_colmap_pipeline(
    image_dir: Path,
    work_dir: Path,
    output_dir: Path,
    matcher: str = "auto",
    camera_model: str = "OPENCV",
    max_image_size: int = 3200,
    max_num_features: int = 8192,
    sequential_overlap: int = 15,
    use_cpu: bool = False,
) -> Path:
    """Run GPU COLMAP SfM, select largest model, undistort, and build pyramids."""
    image_dir = image_dir.resolve()
    work_dir = work_dir.resolve()
    output_dir = output_dir.resolve()

    images = list_images(image_dir)
    if len(images) < 3:
        raise RuntimeError(f"Need at least 3 images in {image_dir}, found {len(images)}")

    has_cuda = bool(getattr(pycolmap, "has_cuda", False)) and not use_cpu
    device = pycolmap.Device.cuda if has_cuda else pycolmap.Device.cpu

    if matcher == "auto":
        effective_matcher = "exhaustive" if len(images) <= 250 else "sequential"
    else:
        effective_matcher = matcher

    print(
        f"[02_run_colmap] Found {len(images)} images | pycolmap={pycolmap.__version__} | "
        f"device={device.name} | camera_model={camera_model} | matcher={effective_matcher}"
    )

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    db_path = work_dir / "database.db"
    sparse_work_dir = work_dir / "sparse"
    sparse_work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Feature extraction
    t0 = time.time()
    reader_opts = pycolmap.ImageReaderOptions(camera_model=camera_model)
    extract_opts = pycolmap.FeatureExtractionOptions()
    extract_opts.max_image_size = max_image_size
    extract_opts.use_gpu = has_cuda
    extract_opts.sift.max_num_features = max_num_features
    # Avoid 2x upscaling (7680x4320 on 4K) to stay comfortably within 6 GB VRAM
    extract_opts.sift.first_octave = 0

    print("[02_run_colmap] Step 1/4: Extracting SIFT features...")
    pycolmap.extract_features(
        database_path=db_path,
        image_path=image_dir,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_opts,
        extraction_options=extract_opts,
        device=device,
    )
    print(f"[02_run_colmap] Feature extraction finished in {time.time() - t0:.1f}s.")

    # 2. Feature matching
    t0 = time.time()
    match_opts = pycolmap.FeatureMatchingOptions()
    match_opts.use_gpu = has_cuda

    print(f"[02_run_colmap] Step 2/4: Running {effective_matcher} matching...")
    if effective_matcher == "exhaustive":
        pycolmap.match_exhaustive(
            database_path=db_path,
            matching_options=match_opts,
            device=device,
        )
    else:
        pairing_opts = pycolmap.SequentialPairingOptions(
            overlap=sequential_overlap,
            quadratic_overlap=True,
        )
        pycolmap.match_sequential(
            database_path=db_path,
            matching_options=match_opts,
            pairing_options=pairing_opts,
            device=device,
        )
    print(f"[02_run_colmap] Feature matching finished in {time.time() - t0:.1f}s.")

    # 3. Incremental SfM mapping
    t0 = time.time()
    print("[02_run_colmap] Step 3/4: Running incremental SfM mapping...")
    mapper_opts = pycolmap.IncrementalPipelineOptions()
    mapper_opts.multiple_models = True
    reconstructions = pycolmap.incremental_mapping(
        database_path=db_path,
        image_path=image_dir,
        output_path=sparse_work_dir,
        options=mapper_opts,
    )
    if not reconstructions:
        raise RuntimeError(
            "COLMAP incremental_mapping failed to reconstruct any 3D model. "
            "Check that frames are sharp, have overlapping viewpoints, and contain "
            "static background texture."
        )

    best_idx, best_rec = max(
        reconstructions.items(), key=lambda kv: kv[1].num_reg_images()
    )
    best_sparse_dir = sparse_work_dir / str(best_idx)
    reg_images = best_rec.num_reg_images()
    num_pts = best_rec.num_points3D()
    reg_ratio = 100.0 * reg_images / len(images)

    print(
        f"[02_run_colmap] SfM completed in {time.time() - t0:.1f}s | "
        f"models={len(reconstructions)} | best model #{best_idx}: "
        f"{reg_images}/{len(images)} images registered ({reg_ratio:.1f}%), "
        f"{num_pts:,} sparse 3D points."
    )
    if reg_ratio < 80.0:
        print(
            "[WARN] Less than 80% of frames registered! Consider re-capturing with "
            "slower motion, locked shutter speed (>=1/250s), stabilization OFF, and "
            "more visible static background."
        )

    # 4. Pinhole image undistortion
    t0 = time.time()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[02_run_colmap] Step 4/4: Undistorting images to PINHOLE camera model...")
    pycolmap.undistort_images(
        output_path=output_dir,
        input_path=best_sparse_dir,
        image_path=image_dir,
        output_type="COLMAP",
    )
    sparse_0 = normalize_sparse_layout(output_dir)

    # Clean up unused MVS script files created by COLMAP undistort_images
    for extra_name in ("run-colmap-geometric.sh", "run-colmap-photometric.sh", "stereo"):
        extra = output_dir / extra_name
        if extra.is_dir():
            shutil.rmtree(extra)
        elif extra.is_file():
            extra.unlink()

    print(f"[02_run_colmap] Undistortion finished in {time.time() - t0:.1f}s.")

    # 5. Build Lanczos 1/2 and 1/4 PNG pyramids
    build_image_pyramids(output_dir / "images", output_dir, factors=(2, 4))

    summary = {
        "pycolmap_version": pycolmap.__version__,
        "cuda_used": has_cuda,
        "camera_model": camera_model,
        "matcher": effective_matcher,
        "input_images": len(images),
        "registered_images": reg_images,
        "registration_percent": round(reg_ratio, 2),
        "sparse_points3D": num_pts,
        "num_models": len(reconstructions),
        "selected_model_index": int(best_idx),
        "undistorted_dir": str(output_dir),
        "sparse_dir": str(sparse_0),
    }
    (output_dir / "colmap_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"[02_run_colmap] Dataset ready for 3DGS at: {output_dir}")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GPU COLMAP SfM + Pinhole undistortion for 3DGS."
    )
    parser.add_argument(
        "--image_dir",
        type=Path,
        required=True,
        help="Input directory containing extracted sharp frames.",
    )
    parser.add_argument(
        "--work_dir",
        type=Path,
        required=True,
        help="Working directory for COLMAP database and raw sparse models.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Final undistorted PINHOLE dataset directory for 3DGS training.",
    )
    parser.add_argument(
        "--matcher",
        choices=["auto", "exhaustive", "sequential"],
        default="auto",
        help="Feature matching strategy (default: auto -> exhaustive for <=250 frames).",
    )
    parser.add_argument(
        "--camera_model",
        type=str,
        default="OPENCV",
        help="COLMAP camera model before undistortion (default: OPENCV).",
    )
    parser.add_argument(
        "--max_image_size",
        type=int,
        default=3200,
        help="Max image dimension for SIFT extraction (default: 3200).",
    )
    parser.add_argument(
        "--max_num_features",
        type=int,
        default=8192,
        help="Max SIFT features per frame (default: 8192).",
    )
    parser.add_argument(
        "--sequential_overlap",
        type=int,
        default=15,
        help="Frame overlap window when using --matcher sequential (default: 15).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU mode even if CUDA is available.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_colmap_pipeline(
        image_dir=args.image_dir,
        work_dir=args.work_dir,
        output_dir=args.output_dir,
        matcher=args.matcher,
        camera_model=args.camera_model,
        max_image_size=args.max_image_size,
        max_num_features=args.max_num_features,
        sequential_overlap=args.sequential_overlap,
        use_cpu=args.cpu,
    )


if __name__ == "__main__":
    main()
