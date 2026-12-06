"""
Patch generator for whichever dataset is selected in srm_common.py (DATASET).

Same method as generate_patches_v2.py:
  - each tile is cut into 256x256 blocks
  - whole blocks go to train / val / test (about 70 / 15 / 15), fixed seed
  - 128x128 patches are cut only inside a block, so no pixel is shared between sets
  - patches with more than 1% empty pixels are skipped
  - each low-res patch is the 4x4 average of its high-res patch

One difference: patches inside a block no longer overlap (4 per block instead
of 9). The data test showed that extra overlapping copies add almost nothing,
and this keeps memory and training time down.

Run:
    python3 make_patches.py
"""

import os
import glob
import numpy as np
import rasterio
import cv2

from srm_common import RAW_TILES_DIR, PATCHES_DIR, DATASET, REFLECTANCE_SCALE

HR_PATCH_SIZE = 128
LR_PATCH_SIZE = 32
BLOCK_SIZE = 256
STRIDE = 128                # no overlap inside a block -> 4 patches per block
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
SEED = 42
MAX_EMPTY_FRACTION = 0.01


def load_tile(path):
    with rasterio.open(path) as src:
        bands = src.read().astype(np.float32)
        nodata = src.nodata
    if bands.shape[0] != 4:
        raise SystemExit("%s has %d bands, expected 4" % (path, bands.shape[0]))
    if nodata is not None:
        bands[bands == nodata] = 0.0
    bands = np.nan_to_num(bands, nan=0.0)
    return np.transpose(np.clip(bands / REFLECTANCE_SCALE, 0.0, 1.0), (1, 2, 0))


def patches_in_block(block):
    out = []
    for y in range(0, BLOCK_SIZE - HR_PATCH_SIZE + 1, STRIDE):
        for x in range(0, BLOCK_SIZE - HR_PATCH_SIZE + 1, STRIDE):
            p = block[y:y + HR_PATCH_SIZE, x:x + HR_PATCH_SIZE, :]
            if np.mean(np.all(p == 0, axis=-1)) <= MAX_EMPTY_FRACTION:
                out.append(p)
    return out


def split_tile(image, rng):
    h, w, _ = image.shape
    blocks = []
    for by in range(h // BLOCK_SIZE):
        for bx in range(w // BLOCK_SIZE):
            y, x = by * BLOCK_SIZE, bx * BLOCK_SIZE
            ps = patches_in_block(image[y:y + BLOCK_SIZE, x:x + BLOCK_SIZE, :])
            if ps:
                blocks.append(ps)
    result = {"train": [], "val": [], "test": []}
    n = len(blocks)
    if n == 0:
        return result
    order = rng.permutation(n)
    n_test = max(1, round(n * TEST_FRACTION)) if n >= 3 else 0
    n_val = max(1, round(n * VAL_FRACTION)) if n >= 3 else 0
    for rank, b in enumerate(order):
        split = "test" if rank < n_test else ("val" if rank < n_test + n_val else "train")
        result[split].extend(blocks[b])
    return result


def main():
    tiles = sorted(glob.glob(os.path.join(RAW_TILES_DIR, "*.tif")))
    if not tiles:
        raise SystemExit("No .tif files found in %s" % RAW_TILES_DIR)
    print("Dataset %s: %d tiles in %s\n" % (DATASET, len(tiles), RAW_TILES_DIR))
    rng = np.random.default_rng(SEED)

    hr = {"train": [], "val": [], "test": []}
    regions = {"train": [], "val": [], "test": []}
    print("%-24s%7s%6s%6s" % ("region", "train", "val", "test"))
    for path in tiles:
        name = os.path.splitext(os.path.basename(path))[0].replace("S2_", "")
        per = split_tile(load_tile(path), rng)
        for s in hr:
            hr[s].extend(per[s])
            regions[s].extend([name] * len(per[s]))
        flag = "" if len(per["train"]) else "   <- no usable patches, check this tile"
        print("%-24s%7d%6d%6d%s" % (name, len(per["train"]), len(per["val"]), len(per["test"]), flag))

    os.makedirs(PATCHES_DIR, exist_ok=True)
    print()
    for s in ["train", "val", "test"]:
        if not hr[s]:
            print("  WARNING: %s split is empty" % s)
            continue
        hr_arr = np.stack(hr[s]).astype(np.float32)
        hr[s] = None                                  # free memory before the next split
        lr_arr = np.stack([cv2.resize(p, (LR_PATCH_SIZE, LR_PATCH_SIZE), interpolation=cv2.INTER_AREA)
                           for p in hr_arr]).astype(np.float32)
        np.save(os.path.join(PATCHES_DIR, "hr_%s.npy" % s), hr_arr)
        np.save(os.path.join(PATCHES_DIR, "lr_%s.npy" % s), lr_arr)
        np.save(os.path.join(PATCHES_DIR, "regions_%s.npy" % s), np.array(regions[s]))
        print("  %s: %d patches saved" % (s, len(hr_arr)))
    print("\nSaved to %s" % PATCHES_DIR)


if __name__ == "__main__":
    main()
