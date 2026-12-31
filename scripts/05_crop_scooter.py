#!/usr/bin/env python3
"""Isolate the scooter from a trained 3DGS .ply while preserving the original file.

Pipeline:
  1. Estimate the scooter center from COLMAP camera ray intersection (or origin).
  2. Fit the exact ground plane via RANSAC + SVD on the open concrete annulus
     surrounding the scooter (handling tilted ground planes accurately).
  3. Compute the scooter's PCA-aligned 3D oriented bounding box (OBB) above the floor.
  4. Surgically remove:
     - All background Gaussians outside the scooter OBB
     - The flat concrete floor slab while preserving compact dark tire/stand contact
     - Oversized blurry splats, invisible ghosts, and isolated KD-tree outlier floaters
  5. Optionally level the scooter upright onto z=0 and center at (0, 0), applying
     exact quaternion and degree-3 Spherical Harmonics (Wigner-D) rotation.
  6. Export a clean standalone .ply (never overwriting the original full-scene .ply).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
GSPLAT_EXAMPLES_DIR = WORKSPACE_ROOT / "third_party" / "gsplat" / "examples"


def eval_sh_basis_l1_to_l3(dirs: np.ndarray) -> np.ndarray:
    """Evaluate gsplat's exact real SH basis functions (indices 1..15) for unit dirs [N, 3]."""
    x = dirs[:, 0]
    y = dirs[:, 1]
    z = dirs[:, 2]
    z2 = z * z

    # Degree 1 (indices 1..3)
    c1 = 0.48860251190292
    sh1 = -c1 * y
    sh2 = c1 * z
    sh3 = -c1 * x

    # Degree 2 (indices 4..8)
    fTmp0B = -1.092548430592079 * z
    fC1 = x * x - y * y
    fS1 = 2.0 * x * y
    sh4 = 0.5462742152960395 * fS1
    sh5 = fTmp0B * y
    sh6 = 0.9461746957575601 * z2 - 0.3153915652525201
    sh7 = fTmp0B * x
    sh8 = 0.5462742152960395 * fC1

    # Degree 3 (indices 9..15)
    fTmp0C = -2.285228997322329 * z2 + 0.4570457994644658
    fTmp1B = 1.445305721320277 * z
    fC2 = x * fC1 - y * fS1
    fS2 = x * fS1 + y * fC1
    sh9 = -0.5900435899266435 * fS2
    sh10 = fTmp1B * fS1
    sh11 = fTmp0C * y
    sh12 = z * (1.865881662950577 * z2 - 1.119528997770346)
    sh13 = fTmp0C * x
    sh14 = fTmp1B * fC1
    sh15 = -0.5900435899266435 * fC2

    return np.stack(
        [sh1, sh2, sh3, sh4, sh5, sh6, sh7, sh8, sh9, sh10, sh11, sh12, sh13, sh14, sh15],
        axis=1,
    )


def compute_sh_rotation_matrix(R: np.ndarray, num_shN: int) -> np.ndarray:
    """Compute exact linear rotation matrix M [K, K] for shN under p' = R @ p.

    For a new unit direction d', the original direction is d = R.T @ d'.
    Solves Y(d') @ M = Y(R.T @ d') -> c' = M @ c on a 128-point Fibonacci sphere.
    """
    if num_shN == 0:
        return np.zeros((0, 0), dtype=np.float64)

    # Fibonacci sphere directions
    n_pts = 128
    idx = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    dirs_new = np.stack(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)],
        axis=1,
    )
    dirs_old = dirs_new @ R  # (R.T @ d')^T = d'^T @ R

    A = eval_sh_basis_l1_to_l3(dirs_new)[:, :num_shN]
    B = eval_sh_basis_l1_to_l3(dirs_old)[:, :num_shN]
    M, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
    residual = float(np.max(np.abs(A @ M - B)))
    assert residual < 1e-6, f"SH rotation solve residual too large: {residual}"
    return M


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of quaternion q1 [4] (w,x,y,z) with q2 [N, 4] (w,x,y,z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=1,
    )


def estimate_focus_from_colmap(data_dir: Path | None) -> np.ndarray:
    """Estimate the 3D scooter focus point via least-squares camera ray intersection."""
    if data_dir is None or not (data_dir / "sparse").exists():
        return np.array([0.0, 0.0, 0.2], dtype=np.float64)

    sys.path.insert(0, str(GSPLAT_EXAMPLES_DIR))
    from datasets.colmap import Parser

    parser = Parser(str(data_dir), factor=2, normalize=True, test_every=8)
    c2w = parser.camtoworlds
    cam_pos = c2w[:, :3, 3]
    cam_fwd = c2w[:, :3, 2]  # OpenCV +Z forward

    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for p, d in zip(cam_pos, cam_fwd):
        d = d / (np.linalg.norm(d) + 1e-12)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ p
    return np.linalg.solve(A, b)


def fit_floor_plane(
    means: np.ndarray,
    opas: np.ndarray,
    focus_xy: np.ndarray,
    inner_r: float = 0.65,
    outer_r: float = 2.2,
) -> tuple[np.ndarray, float]:
    """Fit exact ground plane (n_up, d) via RANSAC + SVD on open floor annulus."""
    r_xy = np.linalg.norm(means[:, :2] - focus_xy[None, :], axis=1)
    cand = (
        (r_xy > inner_r)
        & (r_xy < outer_r)
        & (means[:, 2] > -0.25)
        & (means[:, 2] < 0.25)
        & (opas > 0.2)
    )
    pts = means[cand]
    if len(pts) < 100:
        raise RuntimeError(f"Too few ground candidate points ({len(pts)}) for RANSAC plane fit.")

    rng = np.random.default_rng(42)
    best_inliers = -1
    best_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    best_d = 0.0
    for _ in range(500):
        idx = rng.choice(len(pts), 3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-8:
            continue
        n /= norm
        if n[2] < 0:
            n = -n
        d = -float(np.dot(n, p0))
        inliers = int((np.abs(pts @ n + d) < 0.008).sum())
        if inliers > best_inliers:
            best_inliers = inliers
            best_n, best_d = n, d

    inlier_pts = pts[np.abs(pts @ best_n + best_d) < 0.01]
    centroid = inlier_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    n = vt[-1]
    if n[2] < 0:
        n = -n
    d = -float(np.dot(n, centroid))
    tilt_deg = math.degrees(math.acos(float(np.clip(n[2], -1.0, 1.0))))
    print(
        f"[05_crop_scooter] Floor plane fit: normal={np.round(n, 5)} "
        f"(tilt={tilt_deg:.2f} deg), inliers={len(inlier_pts):,}/{len(pts):,}, "
        f"std={np.std(inlier_pts @ n + d):.5f}"
    )
    return n, d


def crop_scooter_ply(
    input_ply: Path,
    output_ply: Path,
    data_dir: Path | None = None,
    floor_cut: float = 0.014,
    contact_cut: float = 0.003,
    contact_max_luma: float = 0.28,
    margin_l: float = 0.032,
    margin_w: float = 0.025,
    margin_h: float = 0.025,
    max_scale_cut: float = 0.045,
    min_opacity: float = 0.015,
    outlier_radius: float = 0.025,
    outlier_min_neighbors: int = 5,
    align_upright: bool = True,
) -> Path:
    """Crop the scooter out of a full-scene 3DGS PLY and write a standalone PLY."""
    input_ply = input_ply.resolve()
    output_ply = output_ply.resolve()
    if input_ply == output_ply:
        raise ValueError("Refusing to overwrite input_ply! Choose a separate output_ply path.")

    from gsplat import export_splats
    from gsplat.exporter import load_ply_to_splats

    print(f"[05_crop_scooter] Loading {input_ply} ...")
    splats = load_ply_to_splats(str(input_ply))
    means = splats["means"].numpy().astype(np.float64)
    quats = splats["quats"].numpy().astype(np.float64)
    scales_raw = splats["scales"].numpy().astype(np.float64)
    opas_raw = splats["opacities"].numpy().astype(np.float64)
    sh0 = splats["sh0"].numpy().astype(np.float64)
    shN = splats["shN"].numpy().astype(np.float64)

    opas = 1.0 / (1.0 + np.exp(-opas_raw))
    scales = np.exp(scales_raw)
    max_scale = scales.max(axis=1)

    C0 = 0.28209479177387814
    dc_rgb = np.clip(0.5 + C0 * sh0[:, 0, :], 0.0, 1.0)
    luma = 0.299 * dc_rgb[:, 0] + 0.587 * dc_rgb[:, 1] + 0.114 * dc_rgb[:, 2]

    focus = estimate_focus_from_colmap(data_dir)
    n_up, d_floor = fit_floor_plane(means, opas, focus[:2])
    h = means @ n_up + d_floor

    # Identify core above-ground scooter body for tight PCA OBB estimation
    r_xy = np.linalg.norm(means[:, :2] - focus[:2][None, :], axis=1)
    core_mask = (r_xy < 0.70) & (h > 0.035) & (h < 0.55) & (opas > 0.15)
    core_pts = means[core_mask]
    if len(core_pts) < 1000:
        raise RuntimeError(f"Expected dense scooter core, found only {len(core_pts)} points.")

    u1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u1 -= np.dot(u1, n_up) * n_up
    u1 /= np.linalg.norm(u1)
    u2 = np.cross(n_up, u1)

    p_mean = core_pts.mean(axis=0)
    floor_center = p_mean - (np.dot(p_mean, n_up) + d_floor) * n_up

    rel_core = core_pts - floor_center
    xy_core = np.stack([rel_core @ u1, rel_core @ u2], axis=1)
    _, eigvecs = np.linalg.eigh(np.cov(xy_core.T))
    axis_l = eigvecs[0, 1] * u1 + eigvecs[1, 1] * u2
    axis_l /= np.linalg.norm(axis_l)
    axis_w = np.cross(n_up, axis_l)
    axis_w /= np.linalg.norm(axis_w)

    rel_all = means - floor_center
    coord_l = rel_all @ axis_l
    coord_w = rel_all @ axis_w

    # Auto-derive tight OBB bounds from core 0.05%-99.95% percentiles + safety margin
    l_min, l_max = np.percentile(coord_l[core_mask], [0.05, 99.95])
    w_min, w_max = np.percentile(coord_w[core_mask], [0.05, 99.95])
    h_max = float(np.percentile(h[core_mask], 99.95))

    l_lo, l_hi = float(l_min - margin_l), float(l_max + margin_l)
    w_lo, w_hi = float(w_min - margin_w), float(w_max + margin_w)
    h_hi = h_max + margin_h
    contact_w_lim = max(abs(w_min), abs(w_max)) * 0.72

    print(
        f"[05_crop_scooter] Scooter OBB: L=[{l_lo:.3f}, {l_hi:.3f}], "
        f"W=[{w_lo:.3f}, {w_hi:.3f}], H=[{contact_cut:.3f}/{floor_cut:.3f}, {h_hi:.3f}]"
    )

    # Primary geometric + floor-slab mask
    in_obb = (
        (coord_l >= l_lo)
        & (coord_l <= l_hi)
        & (coord_w >= w_lo)
        & (coord_w <= w_hi)
        & (h <= h_hi)
        & (max_scale < max_scale_cut)
        & (opas >= min_opacity)
    )
    above_floor = h >= floor_cut
    tire_stand_contact = (
        (h >= contact_cut)
        & (h < floor_cut)
        & (luma < contact_max_luma)
        & (max_scale < 0.015)
        & (np.abs(coord_w) < contact_w_lim)
    )
    mask = in_obb & (above_floor | tire_stand_contact)
    n_after_obb = int(mask.sum())

    # KD-tree isolated floater pruning against opaque scooter manifold
    kept_idx = np.flatnonzero(mask)
    kept_pts = means[kept_idx]
    kept_opas = opas[kept_idx]
    anchor_pts = kept_pts[kept_opas >= 0.12]
    tree = cKDTree(anchor_pts)
    neighbor_counts = tree.query_ball_point(kept_pts, r=outlier_radius, return_length=True)
    dense_keep = neighbor_counts >= outlier_min_neighbors

    final_idx = kept_idx[dense_keep]
    print(
        f"[05_crop_scooter] Kept {len(final_idx):,} / {len(means):,} Gaussians "
        f"(OBB+floor: {n_after_obb:,}, removed {n_after_obb - len(final_idx):,} isolated floaters)"
    )

    out_means = means[final_idx]
    out_quats = quats[final_idx]
    out_quats /= np.linalg.norm(out_quats, axis=1, keepdims=True) + 1e-12
    out_scales = scales_raw[final_idx]
    out_opas = opas_raw[final_idx]
    out_sh0 = sh0[final_idx]
    out_shN = shN[final_idx]

    if align_upright:
        # Rotate scooter frame (axis_l, axis_w, n_up) -> canonical (+X, +Y, +Z), floor at z=0
        R = np.stack([axis_l, axis_w, n_up], axis=0)  # rows = new basis vectors
        assert abs(np.linalg.det(R) - 1.0) < 1e-5, f"Non-proper rotation matrix det={np.linalg.det(R)}"

        # Shift so scooter OBB horizontal center is at (0, 0) and floor is at z=0
        l_mid = 0.5 * (l_min + l_max)
        w_mid = 0.5 * (w_min + w_max)
        origin = floor_center + l_mid * axis_l + w_mid * axis_w

        out_means = (out_means - origin[None, :]) @ R.T

        # Rotate quaternions (scipy returns xyzw -> convert to gsplat wxyz)
        q_xyzw = Rotation.from_matrix(R).as_quat()
        q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
        out_quats = quat_mul_wxyz(q_wxyz, out_quats)
        out_quats /= np.linalg.norm(out_quats, axis=1, keepdims=True) + 1e-12

        # Exact degree-1..3 Spherical Harmonics rotation
        M_sh = compute_sh_rotation_matrix(R, out_shN.shape[1])
        out_shN = np.einsum("ij,njc->nic", M_sh, out_shN)
        print("[05_crop_scooter] Leveled upright onto z=0, centered at (0, 0), with exact SH rotation.")

    output_ply.parent.mkdir(parents=True, exist_ok=True)
    export_splats(
        means=torch.from_numpy(out_means.astype(np.float32)),
        scales=torch.from_numpy(out_scales.astype(np.float32)),
        quats=torch.from_numpy(out_quats.astype(np.float32)),
        opacities=torch.from_numpy(out_opas.astype(np.float32)),
        sh0=torch.from_numpy(out_sh0.astype(np.float32)),
        shN=torch.from_numpy(out_shN.astype(np.float32)),
        format="ply",
        save_to=str(output_ply),
    )

    size_mb = output_ply.stat().st_size / (1024 * 1024)
    print(f"[05_crop_scooter] Exported standalone scooter PLY: {output_ply} ({size_mb:.1f} MB)")
    print(f"[05_crop_scooter] Original full-scene PLY untouched: {input_ply}")
    return output_ply


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop background & concrete floor from a 3DGS .ply to isolate the scooter."
    )
    parser.add_argument(
        "--input_ply",
        type=Path,
        default=WORKSPACE_ROOT / "outputs" / "scooter" / "ply" / "point_cloud_29999.ply",
        help="Input full-scene 3DGS .ply (never overwritten).",
    )
    parser.add_argument(
        "--output_ply",
        type=Path,
        default=WORKSPACE_ROOT / "outputs" / "scooter" / "ply" / "scooter_only.ply",
        help="Output cropped scooter-only .ply path.",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=WORKSPACE_ROOT / "datasets" / "scooter" / "undistorted",
        help="Optional COLMAP dataset dir for automatic orbit-center estimation.",
    )
    parser.add_argument(
        "--floor_cut",
        type=float,
        default=0.014,
        help="Height above floor plane to cleanly remove concrete slab (default: 0.014).",
    )
    parser.add_argument(
        "--contact_cut",
        type=float,
        default=0.003,
        help="Lower height threshold for keeping dark compact tire/stand contact splats (default: 0.003).",
    )
    parser.add_argument(
        "--align",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Level upright onto z=0 and center at (0, 0) with exact SH rotation (default: enabled).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    crop_scooter_ply(
        input_ply=args.input_ply,
        output_ply=args.output_ply,
        data_dir=args.data_dir if args.data_dir.exists() else None,
        floor_cut=args.floor_cut,
        contact_cut=args.contact_cut,
        align_upright=args.align,
    )


if __name__ == "__main__":
    main()
