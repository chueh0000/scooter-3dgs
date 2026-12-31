# Scooter 3D Gaussian Splatting Pipeline (4K iPhone Video → 3DGS)

End-to-end, CUDA-accelerated **3D Gaussian Splatting (3DGS)** reconstruction and object-isolation pipeline designed to turn a single handheld **4K iPhone / Blackmagic Camera** walkaround video into both a full-scene and a clean, upright, background-cropped standalone `.ply` 3D model — optimized to run smoothly on consumer **6 GB VRAM** GPUs (tested on an **NVIDIA GeForce RTX 3060 Laptop GPU**).

![Cropped Scooter 3DGS — Dark Studio Views](assets/scooter_studio_dark.jpg)

> **Live 3D Viewer (GitHub Pages)**: **[Open Interactive Scooter 3DGS Viewer →](https://chueh0000.github.io/scooter-3dgs/)** *(runs directly in your browser via WebGL2 + Spark.js — drag to orbit, scroll to zoom, dark/light studio themes, camera presets)*
>
> **Download the Full `.ply` Model**: Grab [`scooter_only_public.ply`](https://github.com/chueh0000/scooter-3dgs/releases/download/v1.0.0/scooter_only_public.ply) (`20.7 MB`, `92k` Gaussians, leveled upright on $z=0$, rear license plate anonymized in 3D) from the **[v1.0.0 Release](https://github.com/chueh0000/scooter-3dgs/releases/tag/v1.0.0)** — drag and drop into **[SuperSplat](https://supersplat.playcanvas.com/editor)** or run `04_view_splat.py`.

<details>
<summary>View on white studio background</summary>

![Cropped Scooter 3DGS — White Studio Views](assets/scooter_studio_white.jpg)

</details>

---

## Highlights & Reconstruction Results

Tested end-to-end on a 4m 35s 4K 30 fps H.265 Blackmagic Camera capture of a **SYM Z1 scooter** (RTX 3060 Laptop 6 GB VRAM):

| Stage | Outcome | Key Metrics |
| :--- | :--- | :--- |
| **1. Blur-Aware Frame Extraction** | `250` sharp 4K frames | Streams directly from FFmpeg (no temp files); best 1-of-4 Laplacian sharpness selection (`840.6 → 867.2` median) |
| **2. GPU Structure-from-Motion** | `250 / 250` registered (**100%**) | GPU `pycolmap` (`OPENCV` → `PINHOLE`), `158,018` sparse 3D points, **`1.06 px`** mean reprojection error at 4K |
| **3. 3DGS Training (`gsplat` MCMC)** | `30,000` steps (`~59 min`) | **`PSNR 25.91 dB`**, **`SSIM 0.8617`**, **`LPIPS 0.172`**, **~77 FPS** @ `1881×1058`, peak VRAM **`2.3 GB / 6.0 GB`** |
| **4. Automatic Background Cropping** | `scooter_only.ply` (`20.6 MB`) | RANSAC ground-plane fit (`4.83°` tilt), OBB + KD-tree floater pruning (`1,000,000 → 91,571` Gaussians), leveled upright on $z=0$ with exact degree-3 SH rotation |
| **5. 3D License Plate Anonymization** | `scooter_only_public.ply` (`20.7 MB`) | Depth-unprojected RANSAC plate plane; permanently wipes original digit SH colors in 3D + adds crisp blank-plate surface |
| **6. GitHub Pages WebGL Viewer** | `docs/scooter.compressed.ply` (`5.4 MB`) | PlayCanvas/SuperSplat compressed PLY (preserving full SH3 reflections) rendered in-browser with Three.js + Spark.js |

![Held-Out Validation Comparison: Ground Truth vs 3DGS Render](assets/val_comparison.jpg)

---

## Pipeline Overview

```mermaid
flowchart LR
    A["4K .mov / .mp4<br/>(Blackmagic Camera)"] --> B["01_extract_frames.py<br/>(FFmpeg + Blur Rejection)"]
    B --> C["02_run_colmap.py<br/>(GPU pycolmap + Undistort)"]
    C --> D["03_train_3dgs.py<br/>(gsplat MCMC 6GB Profile)"]
    D --> E["point_cloud_29999.ply<br/>(Full Scene)"]
    E --> F["05_crop_scooter.py<br/>(RANSAC Floor + OBB + SH Align)"]
    F --> G["scooter_only.ply<br/>(Standalone Object)"]
    G --> I["06_anonymize_plate.py<br/>(3D Blank Plate)"]
    I --> J["scooter_only_public.ply<br/>(Public Release)"]
    J --> K["docs/index.html<br/>(GitHub Pages Viewer)"]
    E --> H["04_view_splat.py<br/>(Interactive Viser Web Viewer)"]
    J --> H
```

---

## Repository Structure

```text
.
├── assets/                     # Compact showcase renders for documentation
├── docs/
│   ├── index.html              # GitHub Pages interactive WebGL2 3DGS viewer (Three.js + Spark.js)
│   └── scooter.compressed.ply  # 5.4 MB compressed PLY (full SH3, anonymized plate) served by GitHub Pages
├── scripts/
│   ├── setup_env.sh            # Reproducible .venv + PyTorch + pycolmap + gsplat + fused-ssim setup
│   ├── 01_extract_frames.py    # Streaming FFmpeg extractor with Variance-of-Laplacian blur rejection & HDR->SDR check
│   ├── 02_run_colmap.py        # GPU pycolmap SfM, PINHOLE undistortion, and Lanczos 1/2x & 1/4x PNG pyramids
│   ├── 03_train_3dgs.py        # 6 GB VRAM-tuned gsplat MCMC trainer (--packed, --antialiased, --save_ply)
│   ├── 04_view_splat.py        # Local browser 3DGS viewer (viser + nerfview + gsplat)
│   ├── 05_crop_scooter.py      # RANSAC floor removal, OBB + KD-tree floater pruning, upright SH-exact alignment
│   ├── 06_anonymize_plate.py   # 3D depth-unprojected RANSAC license plate erasure for public sharing
│   └── run_pipeline.py         # Single-command orchestrator (01 -> 02 -> 03)
├── inputs/                     # Place your raw .mov / .mp4 videos here (gitignored)
├── datasets/                   # Generated frames & COLMAP reconstructions (gitignored)
├── outputs/                    # Checkpoints, renders, videos, and .ply models (gitignored)
├── requirements.txt            # Python runtime & viewer dependencies
├── LICENSE
└── README.md
```

---

## Setup (Ubuntu Linux + NVIDIA GPU)

### Prerequisites
- Ubuntu 22.04+ with an NVIDIA GPU (Ampere/Turing/Ada/Blackwell, ≥ 6 GB VRAM) and NVIDIA driver
- System packages: `python3`, `python3-venv`, `python3-dev`, `ffmpeg`, `git`, `build-essential`, `cmake`, `ninja-build`, and CUDA Toolkit (`nvcc`)

### One-Command Environment Install

```bash
git clone https://github.com/chueh0000/scooter-3dgs.git
cd scooter-3dgs
bash scripts/setup_env.sh
```

> **Note:** `scripts/setup_env.sh` creates an isolated `.venv/`, installs PyTorch, GPU-accelerated `pycolmap-cuda12`, and [`requirements.txt`](requirements.txt), clones `nerfstudio-project/gsplat` into `third_party/gsplat`, auto-detects your GPU compute capability (`sm_XX`), and pre-compiles `gsplat` (with `BUILD_3DGUT=0` to keep build RAM low) and `fused-ssim`.
> To explicitly target PyTorch CUDA 12.6 wheels, run:
> ```bash
> TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash scripts/setup_env.sh
> ```

---

## Quick Start

### 1. Reconstruct Full Scene from a 4K Video
Drop your video into `inputs/scooter.mov` and run:

```bash
.venv/bin/python scripts/run_pipeline.py \
    --video inputs/scooter.mov \
    --name scooter \
    --target_frames 250 \
    --oversample 4.0 \
    --pose_opt \
    --bilateral_grid
```

- Open **http://localhost:8080** during training to watch the 3D scene reconstruct live (or add `--headless` for minimum VRAM and automatic exit when finished).
- `--pose_opt` refines subtle camera/focus-breathing residuals; `--bilateral_grid` compensates for mild outdoor exposure drift across longer captures.
- Final full-scene output: `outputs/scooter/ply/point_cloud_29999.ply`

### 2. Crop Background & Anonymize License Plate in 3D
Preserves `point_cloud_29999.ply` untouched and generates a leveled, centered standalone `.ply` (plus an optional public-safe version with the license plate permanently blanked in 3D):

```bash
# Crop background & level upright onto z=0
.venv/bin/python scripts/05_crop_scooter.py \
    --input_ply outputs/scooter/ply/point_cloud_29999.ply \
    --output_ply outputs/scooter/ply/scooter_only.ply \
    --data_dir datasets/scooter/undistorted

# Optional: erase rear license plate digits directly in 3D for public sharing
.venv/bin/python scripts/06_anonymize_plate.py \
    --input_ply outputs/scooter/ply/scooter_only.ply \
    --output_ply outputs/scooter/ply/scooter_only_public.ply
```

### 3. Inspect Locally in Your Browser

```bash
# View cropped public scooter model
.venv/bin/python scripts/04_view_splat.py \
    --ply outputs/scooter/ply/scooter_only_public.ply \
    --port 8081

# View full scene with background
.venv/bin/python scripts/04_view_splat.py \
    --result_dir outputs/scooter \
    --port 8080
```

You can also drag any exported `.ply` directly into **[SuperSplat](https://supersplat.playcanvas.com/editor)** (runs locally in-browser) for interactive fine-touch editing or `.splat` / `.spz` compression.

---

## Running Individual Stages

```bash
# 1. Extract sharpest frames (blur-filtered, auto HDR->SDR detection)
.venv/bin/python scripts/01_extract_frames.py \
    --video inputs/scooter.mov \
    --output_dir datasets/scooter/raw_frames \
    --target_frames 250 \
    --oversample 4.0

# 2. GPU COLMAP SfM + Pinhole undistortion + Lanczos 1080p/540p PNG pyramids
.venv/bin/python scripts/02_run_colmap.py \
    --image_dir datasets/scooter/raw_frames \
    --work_dir datasets/scooter/colmap_work \
    --output_dir datasets/scooter/undistorted

# 3. Train 3DGS (RTX 3060 6 GB profile: MCMC 1M cap, packed, antialiased, 1080p)
.venv/bin/python scripts/03_train_3dgs.py \
    --data_dir datasets/scooter/undistorted \
    --result_dir outputs/scooter \
    --data_factor 2 \
    --cap_max 1000000 \
    --max_steps 30000 \
    --pose_opt \
    --bilateral_grid \
    --headless
```

### 6 GB VRAM Tuning Cheat Sheet
| Preset | Flags | Typical Peak VRAM |
| :--- | :--- | :--- |
| **Default (High Quality)** | `--data_factor 2 --cap_max 1000000 --packed --headless` | ~2.3–3.5 GB |
| **Fast Draft (~5 min)** | `--data_factor 4 --cap_max 500000 --max_steps 7000 --headless` | ~1.4 GB |
| **Extra Tight VRAM** | `--data_factor 2 --cap_max 700000 --sh_fp16 --packed --headless` | ~1.8 GB |

---

## Blackmagic Camera (iPhone) Capture Guide

To get crisp, floater-free 3DGS scans from handheld phone video:

| Setting | Recommended Value | Why |
| :--- | :--- | :--- |
| **Lens** | **Wide `1x` (26mm)** — do not zoom/switch | Keeps fixed intrinsics (`CameraMode.SINGLE`). |
| **Resolution & FPS** | **4K (3840×2160) @ 30 fps** | Full sensor sharpness; cleaner compression per frame than 60 fps. |
| **Codec** | **H.265 (HEVC)** or **Apple ProRes 422 LT** | Both decode natively via FFmpeg. |
| **Color Space** | **Rec.709** *(avoid HDR / Dolby Vision / HLG)* | Consistent colors across angles without tone-map drift. |
| **Stabilization** | **OFF** | Prevents electronic focal-length warping that breaks COLMAP calibration. |
| **Shutter Speed** | **Lock `1/250s` – `1/500s`** (outdoors) | Eliminates handheld motion blur. |
| **White Balance & ISO** | **Lock manually** | Prevents color/exposure shifts around the orbit. |
| **Focus** | **Lock AF on the subject** *(if unlocked, use `--pose_opt`)* | Minimizes focus breathing during close-ups. |

**Shooting Path**: Shoot under **overcast daylight / open shade** on textured static ground (parking lot/pavement). Walk slowly through **3 complete 360° orbits** — eye level, high angle (~45° down), and low angle (knee height) — plus smooth close-up passes on fine details (dashboard, emblems, calipers).

---

## License

This repository's pipeline scripts and documentation are released under the [MIT License](LICENSE). Third-party engines (`gsplat`, `pycolmap`, `fused-ssim`, `viser`, `nerfview`) retain their respective upstream licenses.
