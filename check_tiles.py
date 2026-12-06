"""
Look at every downloaded tile of the selected dataset (DATASET in srm_common.py).

Saves one picture with all tiles side by side:
    results_v2/0_tile_check.png      (for dataset v2)

Use it to check that each tile shows what its name says (city, fields, desert,
forest, water) and is not mostly empty. Under each name it prints the tile
size and how much of it is empty.

Run:
    python3 check_tiles.py
"""

import os
import glob
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from srm_common import RAW_TILES_DIR, RESULTS_DIR, DATASET, REFLECTANCE_SCALE, RGB_IDX

COLS = 6


def main():
    tiles = sorted(glob.glob(os.path.join(RAW_TILES_DIR, "*.tif")))
    if not tiles:
        raise SystemExit("No .tif files found in %s" % RAW_TILES_DIR)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = int(np.ceil(len(tiles) / float(COLS)))
    fig, axes = plt.subplots(rows, COLS, figsize=(3.2 * COLS, 3.7 * rows))
    axes = np.atleast_1d(axes).ravel()

    print("%-26s%12s%10s" % ("tile", "size (px)", "empty"))
    for ax, path in zip(axes, tiles):
        name = os.path.splitext(os.path.basename(path))[0].replace("S2_", "")
        with rasterio.open(path) as src:
            arr = np.nan_to_num(src.read().astype(np.float32), nan=0.0) / REFLECTANCE_SCALE
        img = np.transpose(np.clip(arr, 0, 1), (1, 2, 0))
        h, w = img.shape[:2]
        empty = np.all(img == 0, axis=-1)
        pct = 100.0 * empty.mean()
        rgb = img[..., RGB_IDX]
        valid = rgb[~empty]
        if valid.size:
            lo, hi = np.percentile(valid, 2), np.percentile(valid, 98)
            rgb = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)
        ax.imshow(rgb[::2, ::2])                     # half size is plenty for a check
        ax.set_title("%s\n%dx%d px, %.0f%% empty" % (name, w, h, pct), fontsize=9)
        print("%-26s%12s%9.1f%%%s" % (name, "%dx%d" % (w, h), pct,
                                      "   <- mostly empty" if pct > 30 else ""))
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "0_tile_check.png")
    fig.savefig(out, dpi=110)
    print("\n%d tiles (dataset %s). Picture saved to:\n  %s" % (len(tiles), DATASET, out))


if __name__ == "__main__":
    main()
