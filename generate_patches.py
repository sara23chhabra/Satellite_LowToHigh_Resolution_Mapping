"""
Patch + synthetic LR/HR pair generator for the SRM project.

What this does:
- Reads each downloaded Sentinel-2 GeoTIFF (4 bands: B2, B3, B4, B8)
- Normalizes pixel values to a sane 0-1 range
- Cuts each tile into small HR patches (e.g. 128x128)
- For each HR patch, creates a synthetic LR patch by downsampling
  (this is your "fake low-res" input, per Option A from the plan)
- Saves everything as .npy files, split into train/val/test folders

Setup (one-time):
    pip install rasterio numpy opencv-python scikit-learn

Then just run:
    python3 generate_patches.py
"""

import os
import glob
import numpy as np
import rasterio
import cv2
from sklearn.model_selection import train_test_split

# ---- 1. Paths ----
RAW_TILES_DIR = os.path.expanduser("~/Documents/Sara/College/SRM/data/raw_tiles")
OUTPUT_DIR = os.path.expanduser("~/Documents/Sara/College/SRM/data/patches")

# ---- 2. Patch settings ----
HR_PATCH_SIZE = 128       # size of each "ground truth" HR patch, in pixels
DOWNSCALE_FACTOR = 4      # 4x super-resolution -> LR patch will be 32x32
LR_PATCH_SIZE = HR_PATCH_SIZE // DOWNSCALE_FACTOR
STRIDE = 96               # step size when cutting patches; < HR_PATCH_SIZE means overlap (more patches)

# ---- 3. Normalization ----
# Sentinel-2 L2A surface reflectance values are typically 0-10000 (scaled by 10000).
# We clip and rescale to 0-1 for stable neural network training.
REFLECTANCE_SCALE = 10000.0


def load_tile(path):
    """Load a GeoTIFF and return a (H, W, 4) float32 array normalized to 0-1."""
    with rasterio.open(path) as src:
        bands = src.read()  # shape: (4, H, W) -- order matches BANDS in download script: B2,B3,B4,B8
    bands = bands.astype(np.float32) / REFLECTANCE_SCALE
    bands = np.clip(bands, 0.0, 1.0)
    bands = np.transpose(bands, (1, 2, 0))  # -> (H, W, 4)
    return bands


def make_lr(hr_patch):
    """Downsample an HR patch to create a synthetic LR patch (Option A: self-degradation)."""
    lr = cv2.resize(
        hr_patch,
        (LR_PATCH_SIZE, LR_PATCH_SIZE),
        interpolation=cv2.INTER_CUBIC,
    )
    return lr


def extract_patches(image, region_name):
    """Cut a full tile into overlapping HR patches, skipping any with missing/no-data pixels."""
    h, w, _ = image.shape
    hr_patches = []

    for y in range(0, h - HR_PATCH_SIZE + 1, STRIDE):
        for x in range(0, w - HR_PATCH_SIZE + 1, STRIDE):
            patch = image[y:y + HR_PATCH_SIZE, x:x + HR_PATCH_SIZE, :]

            # Skip patches that are mostly black/no-data (common at tile edges)
            if patch.mean() < 0.01:
                continue

            hr_patches.append(patch)

    print(f"  {region_name}: extracted {len(hr_patches)} HR patches")
    return hr_patches


def main():
    tile_paths = glob.glob(os.path.join(RAW_TILES_DIR, "*.tif"))
    if not tile_paths:
        print(f"No .tif files found in {RAW_TILES_DIR}")
        print("Make sure your downloaded GeoTIFFs are directly inside that folder.")
        return

    print(f"Found {len(tile_paths)} tile(s) in {RAW_TILES_DIR}\n")

    all_hr_patches = []

    for path in tile_paths:
        region_name = os.path.splitext(os.path.basename(path))[0]
        print(f"Processing {region_name}...")
        image = load_tile(path)
        patches = extract_patches(image, region_name)
        all_hr_patches.extend(patches)

    print(f"\nTotal HR patches across all regions: {len(all_hr_patches)}")

    if len(all_hr_patches) < 20:
        print(
            "WARNING: very few patches found. Check that your GeoTIFFs downloaded "
            "correctly and aren't mostly empty/no-data."
        )

    # ---- 4. Generate synthetic LR patches ----
    print("Generating synthetic LR patches...")
    all_lr_patches = [make_lr(p) for p in all_hr_patches]

    hr_array = np.stack(all_hr_patches).astype(np.float32)  # (N, 128, 128, 4)
    lr_array = np.stack(all_lr_patches).astype(np.float32)  # (N, 32, 32, 4)

    # ---- 5. Train / val / test split ----
    idx = np.arange(len(hr_array))
    train_idx, temp_idx = train_test_split(idx, test_size=0.2, random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    splits = {"train": train_idx, "val": val_idx, "test": test_idx}
    for split_name, split_idx in splits.items():
        np.save(os.path.join(OUTPUT_DIR, f"hr_{split_name}.npy"), hr_array[split_idx])
        np.save(os.path.join(OUTPUT_DIR, f"lr_{split_name}.npy"), lr_array[split_idx])
        print(f"  {split_name}: {len(split_idx)} patches saved")

    print(f"\nDone. Patch files saved to: {OUTPUT_DIR}")
    print(f"HR patch shape: {HR_PATCH_SIZE}x{HR_PATCH_SIZE}x4")
    print(f"LR patch shape: {LR_PATCH_SIZE}x{LR_PATCH_SIZE}x4")


if __name__ == "__main__":
    main()
