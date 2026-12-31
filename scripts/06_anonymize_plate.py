#!/usr/bin/env python3
"""Anonymize the rear license plate directly in 3D inside a cropped scooter .ply.

Uses depth-map unprojection + RANSAC plane fitting on the rear license plate,
permanently overwrites the RGB/SH colors of all Gaussians inside the 3D plate
volume (so no digits remain recoverable underneath), and places a crisp, flat,
opaque blank-plate Gaussian surface aligned with the plate plane.

Never overwrites the input .ply; writes a new public-safe .ply.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def look_at_w2c(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ eye
    return w2c


def anonymize_plate_ply(
    input_ply: Path,
    output_ply: Path,
    rear_x_max: float = -0.245,
    y_abs_max: float = 0.055,
    z_min: float = 0.135,
    z_max: float = 0.205,
) -> Path:
    """Detect the rear license plate in 3D, erase all digit colors, and export public PLY."""
    input_ply = input_ply.resolve()
    output_ply = output_ply.resolve()
    if input_ply == output_ply:
        raise ValueError("Refusing to overwrite input_ply! Provide a separate output_ply.")

    from gsplat import export_splats
    from gsplat.exporter import load_ply_to_splats
    from gsplat.rendering import rasterization

    print(f"[06_anonymize_plate] Loading {input_ply} ...")
    splats = load_ply_to_splats(str(input_ply))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    means_t = splats["means"].to(device)
    quats_t = F.normalize(splats["quats"].to(device), p=2, dim=-1)
    scales_t = torch.exp(splats["scales"].to(device))
    opas_t = torch.sigmoid(splats["opacities"].to(device))
    colors_t = torch.cat([splats["sh0"].to(device), splats["shN"].to(device)], dim=-2)
    sh_deg = int(math.sqrt(colors_t.shape[-2]) - 1)

    # Render Rear Center RGB + Expected Depth to unproject exact 3D plate surface
    W, H = 800, 600
    fx = fy = 1100.0
    K = torch.tensor(
        [[[fx, 0.0, W / 2.0], [0.0, fy, H / 2.0], [0.0, 0.0, 1.0]]],
        device=device,
        dtype=torch.float32,
    )
    eye_rc = np.array([-0.68, 0.0, 0.16], dtype=np.float64)
    target = np.array([-0.27, 0.0, 0.14], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    w2c_rc = look_at_w2c(eye_rc, target, up)
    c2w_rc = np.linalg.inv(w2c_rc)

    with torch.no_grad():
        out, alpha, _ = rasterization(
            means=means_t,
            quats=quats_t,
            scales=scales_t,
            opacities=opas_t,
            colors=colors_t,
            viewmats=torch.from_numpy(w2c_rc).to(device)[None],
            Ks=K,
            width=W,
            height=H,
            sh_degree=sh_deg,
            render_mode="RGB+ED",
            packed=True,
            rasterize_mode="antialiased",
        )

    rgb_img = out[0, :, :, :3].clamp(0, 1).cpu().numpy()
    depth_img = out[0, :, :, 3].cpu().numpy()
    alpha_img = alpha[0, :, :, 0].cpu().numpy()

    ys, xs = np.nonzero((alpha_img > 0.9) & (depth_img > 0.05))
    ds = depth_img[ys, xs]
    cam_pts = np.stack([(xs - W / 2.0) * ds / fx, (ys - H / 2.0) * ds / fy, ds], axis=1)
    wpts = (cam_pts @ c2w_rc[:3, :3].T) + c2w_rc[:3, 3]
    px_rgb = rgb_img[ys, xs]
    luma = 0.299 * px_rgb[:, 0] + 0.587 * px_rgb[:, 1] + 0.114 * px_rgb[:, 2]
    sat = px_rgb.max(axis=1) - px_rgb.min(axis=1)

    plate_white = (
        (wpts[:, 0] < rear_x_max)
        & (np.abs(wpts[:, 1]) < y_abs_max)
        & (wpts[:, 2] > z_min)
        & (wpts[:, 2] < z_max)
        & (luma > 0.52)
        & (sat < 0.20)
    )
    ppts = wpts[plate_white]
    if len(ppts) < 50:
        raise RuntimeError(
            f"Could not detect rear license plate surface (only {len(ppts)} candidate pixels)."
        )

    # Fit exact 3D plate plane via RANSAC + SVD
    rng = np.random.default_rng(42)
    best_inliers = -1
    best_n = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    best_d = 0.0
    for _ in range(1000):
        idx = rng.choice(len(ppts), 3, replace=False)
        n = np.cross(ppts[idx[1]] - ppts[idx[0]], ppts[idx[2]] - ppts[idx[0]])
        norm = np.linalg.norm(n)
        if norm < 1e-8:
            continue
        n /= norm
        if n[0] > 0:
            n = -n
        d = -float(np.dot(n, ppts[idx[0]]))
        cnt = int((np.abs(ppts @ n + d) < 0.0025).sum())
        if cnt > best_inliers:
            best_inliers = cnt
            best_n, best_d = n, d

    inliers = ppts[np.abs(ppts @ best_n + best_d) < 0.003]
    c = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - c, full_matrices=False)
    n = vt[-1]
    if n[0] > 0:
        n = -n
    u = np.cross(np.array([0.0, 0.0, 1.0]), n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)
    if v[2] < 0:
        v = -v

    rel_p = inliers - c
    pu, pv = rel_p @ u, rel_p @ v
    u_lo, u_hi = np.percentile(pu, [0.5, 99.5])
    v_lo, v_hi = np.percentile(pv, [0.5, 99.5])

    print(
        f"[06_anonymize_plate] Detected 3D plate plane: center={np.round(c, 4)}, "
        f"normal={np.round(n, 4)}, inliers={len(inliers)}/{len(ppts)}, "
        f"size=({u_hi - u_lo:.4f} x {v_hi - v_lo:.4f})"
    )

    # 1. Permanently wipe colors + SH of ALL Gaussians in the 3D plate volume
    m_np = splats["means"].numpy()
    rel_all = m_np - c
    all_u = rel_all @ u
    all_v = rel_all @ v
    all_n = rel_all @ n

    outer_plate = (
        (all_u >= u_lo - 0.002)
        & (all_u <= u_hi + 0.002)
        & (all_v >= v_lo - 0.002)
        & (all_v <= v_hi + 0.002)
        & (all_n >= -0.014)
        & (all_n <= 0.025)
    )
    inner_digits = (
        (all_u >= u_lo + 0.005)
        & (all_u <= u_hi - 0.005)
        & (all_v >= v_lo + 0.004)
        & (all_v <= v_hi - 0.004)
        & (all_n >= -0.022)
        & (all_n <= 0.030)
    )
    wipe_mask = outer_plate | inner_digits

    C0 = 0.28209479177387814
    blank_rgb = np.percentile(px_rgb[plate_white], 72, axis=0)
    blank_sh0 = (blank_rgb - 0.5) / C0

    means_out = splats["means"].clone()
    quats_out = splats["quats"].clone()
    scales_out = splats["scales"].clone()
    opas_out = splats["opacities"].clone()
    sh0_out = splats["sh0"].clone()
    shN_out = splats["shN"].clone()

    wm_t = torch.from_numpy(wipe_mask)
    sh0_out[wm_t, 0, :] = torch.from_numpy(blank_sh0.astype(np.float32))
    shN_out[wm_t] = 0.0

    # 2. Place a crisp, razor-thin opaque blank plate layer right on the plate face
    nu, nv = 32, 16
    us = np.linspace(u_lo + 0.0045, u_hi - 0.0045, nu)
    vs = np.linspace(v_lo + 0.0045, v_hi - 0.0045, nv)
    uu, vv = np.meshgrid(us, vs)
    grid_pts = (
        c[None, :]
        + uu.ravel()[:, None] * u[None, :]
        + vv.ravel()[:, None] * v[None, :]
        + 0.0005 * n[None, :]
    )

    R_plate = np.stack([u, v, n], axis=1)
    if np.linalg.det(R_plate) < 0:
        R_plate[:, 1] *= -1
    q_xyzw = Rotation.from_matrix(R_plate).as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)

    du = (us[1] - us[0]) * 0.55
    dv = (vs[1] - vs[0]) * 0.55
    dn = 0.0005
    n_new = len(grid_pts)

    means_final = torch.cat([means_out, torch.from_numpy(grid_pts.astype(np.float32))], dim=0)
    quats_final = torch.cat([quats_out, torch.from_numpy(np.tile(q_wxyz, (n_new, 1)))], dim=0)
    scales_final = torch.cat(
        [scales_out, torch.log(torch.tensor([[du, dv, dn]], dtype=torch.float32)).repeat(n_new, 1)],
        dim=0,
    )
    opas_final = torch.cat([opas_out, torch.full((n_new,), 4.2, dtype=torch.float32)], dim=0)
    sh0_final = torch.cat(
        [
            sh0_out,
            torch.from_numpy(blank_sh0.astype(np.float32)).view(1, 1, 3).repeat(n_new, 1, 1),
        ],
        dim=0,
    )
    shN_final = torch.cat(
        [shN_out, torch.zeros((n_new, shN_out.shape[1], 3), dtype=torch.float32)], dim=0
    )

    output_ply.parent.mkdir(parents=True, exist_ok=True)
    export_splats(
        means=means_final,
        scales=scales_final,
        quats=quats_final,
        opacities=opas_final,
        sh0=sh0_final,
        shN=shN_final,
        format="ply",
        save_to=str(output_ply),
    )

    size_mb = output_ply.stat().st_size / (1024 * 1024)
    print(
        f"[06_anonymize_plate] Wiped {int(wipe_mask.sum()):,} original plate Gaussians "
        f"+ added {n_new} crisp blank-plate surface splats."
    )
    print(f"[06_anonymize_plate] Exported public-safe PLY: {output_ply} ({size_mb:.1f} MB)")
    print(f"[06_anonymize_plate] Original PLY untouched : {input_ply}")
    return output_ply


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Anonymize rear license plate in 3D inside a cropped scooter .ply."
    )
    parser.add_argument(
        "--input_ply",
        type=Path,
        default=WORKSPACE_ROOT / "outputs" / "scooter" / "ply" / "scooter_only.ply",
        help="Input cropped scooter .ply (never overwritten).",
    )
    parser.add_argument(
        "--output_ply",
        type=Path,
        default=WORKSPACE_ROOT / "outputs" / "scooter" / "ply" / "scooter_only_public.ply",
        help="Output anonymized public-safe .ply.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    anonymize_plate_ply(args.input_ply, args.output_ply)


if __name__ == "__main__":
    main()
