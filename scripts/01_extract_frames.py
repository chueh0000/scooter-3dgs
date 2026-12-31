#!/usr/bin/env python3
"""Extract sharp, blur-filtered frames from a 4K iPhone / Blackmagic Camera video.

Streams frames directly from FFmpeg (handling H.264, HEVC/H.265, Apple ProRes,
QuickTime rotation metadata, VFR->CFR conversion, and optional HDR->SDR
tone-mapping) without writing temporary candidate files to disk.

For each uniform time window across the video, the frame with the highest
Variance-of-Laplacian sharpness score is kept so handheld motion blur is
automatically filtered out before COLMAP SfM and 3DGS training.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm


def probe_video(video_path: Path) -> dict[str, Any]:
    """Inspect video stream metadata using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)

    video_stream = None
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video":
            video_stream = stream
            break
    if video_stream is None:
        raise RuntimeError(f"No video stream found in {video_path}")

    # Parse duration
    duration = float(
        video_stream.get("duration")
        or info.get("format", {}).get("duration")
        or 0.0
    )

    # Parse FPS from avg_frame_rate or r_frame_rate
    fps_str = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "30/1"
    num, den = (fps_str.split("/") + ["1"])[:2]
    fps = float(num) / float(den) if float(den) != 0 else 30.0

    nb_frames = video_stream.get("nb_frames")
    if nb_frames is not None and str(nb_frames).isdigit():
        total_frames = int(nb_frames)
    else:
        total_frames = max(1, int(round(duration * fps)))

    if duration <= 0 and fps > 0:
        duration = total_frames / fps

    color_transfer = str(video_stream.get("color_transfer", "")).lower()
    color_primaries = str(video_stream.get("color_primaries", "")).lower()
    pix_fmt = str(video_stream.get("pix_fmt", "")).lower()

    is_hdr = (
        color_transfer in {"arib-std-b67", "smpte2084"}
        or ("bt2020" in color_primaries and "10" in pix_fmt)
    )

    return {
        "codec_name": video_stream.get("codec_name", "unknown"),
        "width": int(video_stream.get("width", 0)),
        "height": int(video_stream.get("height", 0)),
        "fps": fps,
        "duration": duration,
        "total_frames": total_frames,
        "pix_fmt": pix_fmt,
        "color_transfer": color_transfer or "unspecified",
        "color_primaries": color_primaries or "unspecified",
        "is_hdr": is_hdr,
    }


def ffmpeg_has_filters(*filter_names: str) -> bool:
    """Return True if all specified FFmpeg filters are compiled into ffmpeg."""
    res = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=True,
    )
    available = res.stdout
    return all(f" {name} " in available for name in filter_names)


def build_video_filter(
    sample_fps: float,
    is_hdr: bool,
    force_sdr: str,
    max_width: int | None,
) -> tuple[str, bool]:
    """Build the FFmpeg -vf filter chain and return (filter_str, tonemapped)."""
    filters: list[str] = [f"fps={sample_fps:.6f}"]
    tonemapped = False

    want_sdr = force_sdr == "always" or (force_sdr == "auto" and is_hdr)
    if want_sdr:
        if ffmpeg_has_filters("zscale", "tonemap"):
            filters.append(
                "zscale=t=linear:npl=100,format=gbrpf32le,"
                "zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
                "zscale=t=bt709:m=bt709:r=tv,format=rgb24"
            )
            tonemapped = True
        else:
            print(
                "[WARN] HDR video detected, but system FFmpeg lacks zscale/tonemap. "
                "Falling back to standard BT.709 colorspace conversion. "
                "For best results, record in Rec.709 in Blackmagic Camera.",
                file=sys.stderr,
            )
            if ffmpeg_has_filters("colorspace"):
                filters.append("colorspace=all=bt709:iall=bt2020:fast=1")

    if max_width is not None and max_width > 0:
        filters.append(f"scale='min({max_width},iw)':-2:flags=lanczos")

    return ",".join(filters), tonemapped


def read_ppm_frame(stream) -> np.ndarray | None:
    """Read one binary P6 PPM frame from a buffered binary stream into an RGB numpy array."""
    magic = stream.readline()
    if not magic:
        return None
    while magic.strip() == b"" or magic.startswith(b"#"):
        magic = stream.readline()
        if not magic:
            return None
    if magic.strip() != b"P6":
        raise RuntimeError(f"Unexpected PPM header magic: {magic!r}")

    tokens: list[bytes] = []
    while len(tokens) < 3:
        line = stream.readline()
        if not line:
            return None
        line = line.split(b"#", 1)[0].strip()
        if line:
            tokens.extend(line.split())

    width, height, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
    if maxval != 255:
        raise RuntimeError(f"Unsupported PPM maxval: {maxval}")

    expected_bytes = width * height * 3
    raw = stream.read(expected_bytes)
    if len(raw) < expected_bytes:
        return None

    return np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))


def compute_sharpness(rgb_frame: np.ndarray) -> float:
    """Compute Variance-of-Laplacian sharpness on a normalized ~1280px grayscale view.

    Resizing to ~1280px before computing the Laplacian suppresses high-ISO sensor
    noise on 4K footage so noisy/blurry frames don't falsely score as sharp.
    """
    h, w = rgb_frame.shape[:2]
    gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
    max_side = max(h, w)
    if max_side > 1280:
        scale = 1280.0 / max_side
        gray = cv2.resize(
            gray,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def save_frame(rgb_frame: np.ndarray, out_path: Path, fmt: str, jpg_quality: int) -> None:
    """Save an RGB numpy array to disk as JPEG or PNG."""
    bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    if fmt == "jpg":
        ok = cv2.imwrite(str(out_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality])
    else:
        ok = cv2.imwrite(str(out_path), bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    if not ok:
        raise RuntimeError(f"Failed to write frame to {out_path}")


def extract_sharp_frames(
    video_path: Path,
    output_dir: Path,
    target_frames: int = 200,
    oversample: float = 3.0,
    fmt: str = "jpg",
    jpg_quality: int = 97,
    force_sdr: str = "auto",
    max_width: int | None = None,
) -> Path:
    """Extract sharpness-filtered frames from a video into output_dir."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    meta = probe_video(video_path)
    duration = meta["duration"]
    src_fps = meta["fps"]
    total_src_frames = meta["total_frames"]

    print(
        f"[01_extract_frames] Input: {video_path.name} | "
        f"{meta['width']}x{meta['height']} @ {src_fps:.2f} fps | "
        f"duration={duration:.2f}s (~{total_src_frames} frames) | "
        f"codec={meta['codec_name']} | transfer={meta['color_transfer']} "
        f"(HDR={meta['is_hdr']})"
    )

    effective_target = min(target_frames, total_src_frames)
    desired_candidates = min(total_src_frames, int(math.ceil(effective_target * max(1.0, oversample))))
    sample_fps = min(src_fps, desired_candidates / max(duration, 1e-3))
    expected_candidates = max(1, int(round(duration * sample_fps)))
    bucket_size = max(1, int(round(expected_candidates / max(1, effective_target))))

    vf_str, tonemapped = build_video_filter(sample_fps, meta["is_hdr"], force_sdr, max_width)
    print(
        f"[01_extract_frames] Sampling at {sample_fps:.2f} fps (~{expected_candidates} candidates) "
        f"-> keeping sharpest 1-of-{bucket_size} (target ~{effective_target} frames, format={fmt})"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    # Clean previously extracted frames in this folder to avoid mixing runs
    for old in list(output_dir.glob("frame_*.jpg")) + list(output_dir.glob("frame_*.png")):
        old.unlink()

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        vf_str,
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "-",
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None

    saved_count = 0
    candidate_idx = 0
    best_frame: np.ndarray | None = None
    best_score = -1.0
    best_candidate_idx = -1
    kept_scores: list[float] = []
    all_scores: list[float] = []
    output_resolution: list[int] | None = None

    def flush_bucket() -> None:
        nonlocal saved_count, best_frame, best_score, best_candidate_idx, output_resolution
        if best_frame is None:
            return
        saved_count += 1
        ext = "jpg" if fmt == "jpg" else "png"
        out_path = output_dir / f"frame_{saved_count:05d}.{ext}"
        save_frame(best_frame, out_path, fmt, jpg_quality)
        if output_resolution is None:
            output_resolution = [int(best_frame.shape[1]), int(best_frame.shape[0])]
        kept_scores.append(best_score)
        best_frame = None
        best_score = -1.0
        best_candidate_idx = -1

    with tqdm(total=expected_candidates, desc="Scoring & filtering frames", unit="frame") as pbar:
        while True:
            frame = read_ppm_frame(proc.stdout)
            if frame is None:
                break
            score = compute_sharpness(frame)
            all_scores.append(score)

            if score > best_score:
                best_score = score
                best_frame = frame.copy()
                best_candidate_idx = candidate_idx

            candidate_idx += 1
            pbar.update(1)

            if candidate_idx % bucket_size == 0:
                flush_bucket()

    flush_bucket()

    stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg exited with status {ret}: {stderr_text}")
    if saved_count == 0:
        raise RuntimeError("No frames were extracted from the input video.")

    summary = {
        "source_video": str(video_path.resolve()),
        "source_metadata": meta,
        "tonemapped_hdr_to_sdr": tonemapped,
        "sample_fps": sample_fps,
        "candidates_evaluated": candidate_idx,
        "frames_saved": saved_count,
        "output_resolution": output_resolution,
        "format": fmt,
        "sharpness_all_median": float(np.median(all_scores)) if all_scores else 0.0,
        "sharpness_kept_median": float(np.median(kept_scores)) if kept_scores else 0.0,
        "sharpness_kept_min": float(np.min(kept_scores)) if kept_scores else 0.0,
        "sharpness_kept_max": float(np.max(kept_scores)) if kept_scores else 0.0,
    }
    meta_path = output_dir.parent / "extract_metadata.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"[01_extract_frames] Saved {saved_count} sharp frames ({output_resolution[0]}x{output_resolution[1]}) "
        f"to {output_dir}\n"
        f"  Median sharpness improved: {summary['sharpness_all_median']:.1f} -> "
        f"{summary['sharpness_kept_median']:.1f}"
    )
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract sharpness-filtered frames from a 4K video for 3DGS."
    )
    parser.add_argument("--video", type=Path, required=True, help="Input .mov/.mp4 video path.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory for selected sharp frames.",
    )
    parser.add_argument(
        "--target_frames",
        type=int,
        default=200,
        help="Approximate number of sharp frames to keep (default: 200).",
    )
    parser.add_argument(
        "--oversample",
        type=float,
        default=3.0,
        help="Candidate oversampling ratio for blur rejection (default: 3.0).",
    )
    parser.add_argument(
        "--format",
        choices=["jpg", "png"],
        default="jpg",
        help="Output frame image format (default: jpg @ quality 97).",
    )
    parser.add_argument(
        "--jpg_quality",
        type=int,
        default=97,
        help="JPEG quality 1-100 when --format=jpg (default: 97).",
    )
    parser.add_argument(
        "--force_sdr",
        choices=["auto", "always", "never"],
        default="auto",
        help="Tone-map HDR/HLG/BT.2020 footage to Rec.709 SDR (default: auto).",
    )
    parser.add_argument(
        "--max_width",
        type=int,
        default=None,
        help="Optional max image width cap during extraction (default: keep full 4K).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extract_sharp_frames(
        video_path=args.video,
        output_dir=args.output_dir,
        target_frames=args.target_frames,
        oversample=args.oversample,
        fmt=args.format,
        jpg_quality=args.jpg_quality,
        force_sdr=args.force_sdr,
        max_width=args.max_width,
    )


if __name__ == "__main__":
    main()
