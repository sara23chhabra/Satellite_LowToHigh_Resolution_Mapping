"""
Patch + synthetic LR/HR pair generator, VERSION 2 (leak-free split).

What changed from version 1:
  1. SPATIAL BLOCK SPLIT (fixes data leakage)
     Each tile is cut into 256x256 "blocks" like a chessboard. Every block is
     assigned to train, val or test. Patches are only cut INSIDE a block, so no
     pixel is ever shared between train and test. Every region still appears
     in all three splits, so the desert/forest/water regions are not lost.
  2. MORE REALISTIC LOW-RES IMAGES
     LR patches are made with area averaging (cv2.INTER_AREA): each LR pixel is
     the mean of a 4x4 group of HR pixels, like a bigger satellite pixel
     collecting light from a bigger area.
  3. STRICTER EMPTY-PIXEL FILTER
     A patch is skipped if more than 1% of its pixels are empty (no data).
  4. REGION LABELS SAVED
     regions_<split>.npy records which region each patch came from, so we can
     later report results per land-cover type.

Output (same folder and file names as before, plus region labels):
    data/patches/hr_train.npy, lr_train.npy, regions_train.npy
    data/patches/hr_val.npy,   lr_val.npy,   regions_val.npy
    data/patches/hr_test.npy,  lr_test.npy,  regions_test.npy

Note: this OVERWRITES the version 1 patch files (they can be regenerated any time).

Run:
    python3 generate_patches_v2.py
"""

import os
import glob
import numpy as np
import rasterio
import cv2

# ---- 1. Paths ----
RAW_TILES_DIR = os.path.expanduser("~/Documents/Sara/College/SRM/data/raw_tiles")
OUTPUT_DIR = os.path.expanduser("~/Documents/Sara/College/SRM/data/patches")

# ---- 2. Patch settings ----
HR_PATCH_SIZE = 128                 # high-res "ground truth" patch
DOWNSCALE_FACTOR = 4                # 4x super-resolution
LR_PATCH_SIZE = HR_PATCH_SIZE // DOWNSCALE_FACTOR   # 32
BLOCK_SIZE = 256                    # chessboard block size
STRIDE = 64                         # step inside a block -> 3x3 = 9 patches per block

# ---- 3. Split settings ----
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15                # the rest (~70%) goes to train
SEED = 42                           # fixed, so the split is the same every run

# ---- 4. Cleaning settings ----
REFLECTANCE_SCALE = 10000.0         # Sentinel-2 L2A values are stored as reflectance x 10000
MAX_EMPTY_FRACTION = 0.01           # skip patch if >1% of pixels are empty


def load_tile(path):
    """Load a GeoTIFF -> (H, W, 4) float32 array in 0-1. Empty pixels become 0."""
    with rasterio.open(path) as src:
        bands = src.read().astype(np.float32)   # (4, H, W): B2, B3, B4, B8
        nodata = src.nodata
    if nodata is not None:
        bands[bands == nodata] = 0.0
    bands = np.nan_to_num(bands, nan=0.0)
    bands = np.clip(bands / REFLECTANCE_SCALE, 0.0, 1.0)
    return np.transpose(bands, (1, 2, 0))        # -> (H, W, 4)


def make_lr(hr_patch):
    """Synthetic low-res patch: each LR pixel = average of a 4x4 group of HR pixels."""
    return cv2.resize(hr_patch, (LR_PATCH_SIZE, LR_PATCH_SIZE), interpolation=cv2.INTER_AREA)


def patches_in_block(block):
    """Cut 128x128 patches that stay entirely inside one 256x256 block."""
    patches = []
    for y in range(0, BLOCK_SIZE - HR_PATCH_SIZE + 1, STRIDE):
        for x in range(0, BLOCK_SIZE - HR_PATCH_SIZE + 1, STRIDE):
            p = block[y:y + HR_PATCH_SIZE, x:x + HR_PATCH_SIZE, :]
            empty_fraction = np.mean(np.all(p == 0, axis=-1))
            if empty_fraction > MAX_EMPTY_FRACTION:
                continue
            patches.append(p)
    return patches


def split_tile(image, rng):
    """Cut a tile into blocks, assign blocks to splits, return patches per split."""
    h, w, _ = image.shape
    blocks = []
    for by in range(h // BLOCK_SIZE):
        for bx in range(w // BLOCK_SIZE):
            y, x = by * BLOCK_SIZE, bx * BLOCK_SIZE
            ps = patches_in_block(image[y:y + BLOCK_SIZE, x:x + BLOCK_SIZE, :])
            if ps:                                  # ignore fully-empty blocks
                blocks.append(ps)

    result = {"train": [], "val": [], "test": []}
    n = len(blocks)
    if n == 0:
        return result

    order = rng.permutation(n)
    n_test = max(1, round(n * TEST_FRACTION)) if n >= 3 else 0
    n_val = max(1, round(n * VAL_FRACTION)) if n >= 3 else 0
    for rank, block_idx in enumerate(order):
        if rank < n_test:
            split = "test"
        elif rank < n_test + n_val:
            split = "val"
        else:
            split = "train"
        result[split].extend(blocks[block_idx])
    return result


def main():
    tile_paths = sorted(glob.glob(os.path.join(RAW_TILES_DIR, "*.tif")))
    if not tile_paths:
        print(f"No .tif files found in {RAW_TILES_DIR}")
        return

    print(f"Found {len(tile_paths)} tile(s). Using spatial block split "
          f"({BLOCK_SIZE}x{BLOCK_SIZE} blocks).\n")
    rng = np.random.default_rng(SEED)

    hr = {"train": [], "val": [], "test": []}
    regions = {"train": [], "val": [], "test": []}

    print(f"{'region':<22}{'train':>7}{'val':>6}{'test':>6}")
    for path in tile_paths:
        name = os.path.splitext(os.path.basename(path))[0].replace("S2_", "")
        per_split = split_tile(load_tile(path), rng)
        for s in hr:
            hr[s].extend(per_split[s])
            regions[s].extend([name] * len(per_split[s]))
        print(f"{name:<22}{len(per_split['train']):>7}"
              f"{len(per_split['val']):>6}{len(per_split['test']):>6}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print()
    for s in ["train", "val", "test"]:
        if not hr[s]:
            print(f"  WARNING: {s} split is empty")
            continue
        hr_arr = np.stack(hr[s]).astype(np.float32)
        lr_arr = np.stack([make_lr(p) for p in hr[s]]).astype(np.float32)
        np.save(os.path.join(OUTPUT_DIR, f"hr_{s}.npy"), hr_arr)
        np.save(os.path.join(OUTPUT_DIR, f"lr_{s}.npy"), lr_arr)
        np.save(os.path.join(OUTPUT_DIR, f"regions_{s}.npy"), np.array(regions[s]))
        print(f"  {s}: {len(hr_arr)} patches saved  (HR {hr_arr.shape[1:]}, LR {lr_arr.shape[1:]})")

    total = sum(len(v) for v in hr.values())
    print(f"\nTotal: {total} patches. Saved to {OUTPUT_DIR}")
    print("No pixel is shared between train, val and test.")


if __name__ == "__main__":
    main()
