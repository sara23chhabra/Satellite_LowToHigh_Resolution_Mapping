"""
Shared helper code for the SRM project (no PyTorch needed here).

You do not run this file. The step scripts import it, so it just has to sit
in the same folder as them.

Contains:
  - folder paths
  - loading the patch files made by generate_patches_v2.py
  - the bicubic baseline
  - the three quality metrics: PSNR, SSIM, SAM
  - small helpers for tables and for showing satellite images
"""

import os
import csv
import numpy as np
import cv2

# ---- Folders ----
# The project folder is the folder this file sits in, so the code works on any
# computer without editing (data/, models_v2/ and results_v2/ live next to the scripts).
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- Which dataset to use ----
#   "v1" = the first 8 tiles      (data/raw_tiles,    data/patches,    models,    results)
#   "v2" = the 26 UTM tiles       (data/raw_tiles_v2, data/patches_v2, models_v2, results_v2)
# Change this one line to switch. Every step script follows it, and the two
# datasets never overwrite each other's models or results.
DATASET = "v2"

_SUFFIX = "" if DATASET == "v1" else "_" + DATASET
RAW_TILES_DIR = os.path.join(PROJECT_DIR, "data", "raw_tiles" + _SUFFIX)
PATCHES_DIR = os.path.join(PROJECT_DIR, "data", "patches" + _SUFFIX)
MODELS_DIR = os.path.join(PROJECT_DIR, "models" + _SUFFIX)
RESULTS_DIR = os.path.join(PROJECT_DIR, "results" + _SUFFIX)
CHECKPOINT_PATH = os.path.join(MODELS_DIR, "srm_cnn_best.pt")

SCALE = 4                      # 4x super-resolution
REFLECTANCE_SCALE = 10000.0
DATA_RANGE = 1.0               # images are stored in the 0-1 range
RGB_IDX = [2, 1, 0]            # bands are B2,B3,B4,B8 -> Red,Green,Blue = 2,1,0
BAND_NAMES = ["Blue (B2)", "Green (B3)", "Red (B4)", "NIR (B8)"]


def load_split(name):
    """Load one split ('train', 'val' or 'test').

    Returns (lr, hr, regions):
        lr      (N, 32, 32, 4)   float32, 0-1
        hr      (N, 128, 128, 4) float32, 0-1
        regions (N,) text label of the region each patch came from
    """
    lr_path = os.path.join(PATCHES_DIR, "lr_%s.npy" % name)
    hr_path = os.path.join(PATCHES_DIR, "hr_%s.npy" % name)
    rg_path = os.path.join(PATCHES_DIR, "regions_%s.npy" % name)
    for p in (lr_path, hr_path, rg_path):
        if not os.path.exists(p):
            raise SystemExit(
                "Missing file: %s\nRun make_patches.py first (dataset %s)." % (p, DATASET))
    return np.load(lr_path), np.load(hr_path), np.load(rg_path)


# ---------------------------------------------------------------- baseline

def bicubic_upsample(lr):
    """The no-AI baseline: stretch each LR patch 4x with bicubic interpolation."""
    n, h, w, _ = lr.shape
    out = [cv2.resize(p, (w * SCALE, h * SCALE), interpolation=cv2.INTER_CUBIC) for p in lr]
    return np.clip(np.stack(out), 0.0, 1.0).astype(np.float32)


# ----------------------------------------------------------------- metrics
# Every metric returns ONE number PER PATCH (an array of length N), so we can
# average over all patches or over the patches of a single region.

def psnr(pred, target):
    """Peak Signal-to-Noise Ratio in dB. Higher = pixel values closer to truth."""
    diff = pred.astype(np.float64) - target.astype(np.float64)
    mse = np.mean(diff ** 2, axis=(1, 2, 3))
    mse = np.maximum(mse, 1e-12)
    return 10.0 * np.log10(DATA_RANGE ** 2 / mse)


def _ssim_band(x, y):
    c1 = (0.01 * DATA_RANGE) ** 2
    c2 = (0.03 * DATA_RANGE) ** 2
    blur = lambda a: cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_x, mu_y = blur(x), blur(y)
    var_x = blur(x * x) - mu_x * mu_x
    var_y = blur(y * y) - mu_y * mu_y
    cov = blur(x * y) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / \
               ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))
    return ssim_map[5:-5, 5:-5].mean()      # ignore the border, where the blur window is cut off


def ssim(pred, target):
    """Structural Similarity, 0-1. Higher = shapes and edges look more alike."""
    out = []
    for p, t in zip(pred.astype(np.float64), target.astype(np.float64)):
        out.append(np.mean([_ssim_band(p[..., c], t[..., c]) for c in range(p.shape[-1])]))
    return np.array(out)


def sam(pred, target):
    """Spectral Angle Mapper in degrees. Lower = colours (band ratios) better preserved."""
    p = pred.astype(np.float64)
    t = target.astype(np.float64)
    dot = np.sum(p * t, axis=-1)
    norm = np.linalg.norm(p, axis=-1) * np.linalg.norm(t, axis=-1)
    cos = np.clip(dot / np.maximum(norm, 1e-12), -1.0, 1.0)
    return np.degrees(np.arccos(cos)).mean(axis=(1, 2))


def all_metrics(pred, target):
    """Return {'psnr': array, 'ssim': array, 'sam': array}, one value per patch."""
    return {"psnr": psnr(pred, target), "ssim": ssim(pred, target), "sam": sam(pred, target)}


# ------------------------------------------------------------------ tables

def region_rows(regions):
    """List of (label, mask) for every region plus an 'ALL' row at the end."""
    rows = [(r, regions == r) for r in sorted(set(regions.tolist()))]
    rows.append(("ALL", np.ones(len(regions), dtype=bool)))
    return rows


def save_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ----------------------------------------------------------------- display

def stretch_limits(img4):
    """Contrast-stretch limits (2nd and 98th percentile of the RGB bands)."""
    rgb = img4[..., RGB_IDX]
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    return lo, hi


def to_display(img4, lo, hi):
    """4-band image -> RGB image you can show, using the given stretch limits."""
    return np.clip((img4[..., RGB_IDX] - lo) / (hi - lo), 0, 1)
