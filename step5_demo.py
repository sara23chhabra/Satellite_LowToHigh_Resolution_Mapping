"""
STEP 5: the "10 m -> about 2.5 m" demo on real, native-resolution imagery.

What this does:
  - opens each raw 10 m tile in data/raw_tiles
  - takes a crop from the middle (160x160 pixels = 1.6 km x 1.6 km)
  - feeds the REAL 10 m crop into the trained model, which makes it 4x larger
    (640x640 pixels, about 2.5 m per pixel)
  - saves a side-by-side picture: native 10 m | bicubic 4x | CNN 4x
        results/7_demo_<region>.png

IMPORTANT: there is no real 2.5 m image to compare with, so this step gives
pictures only, no scores. It shows the model applied to its intended use and
relies on the scale assumption (what it learned for 40 m -> 10 m also works
for 10 m -> 2.5 m).

Run (after step3_train.py has finished):
    python3 step5_demo.py
"""

import os
import glob
import numpy as np
import cv2
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from srm_common import (stretch_limits, to_display, RAW_TILES_DIR, RESULTS_DIR,
                        CHECKPOINT_PATH, REFLECTANCE_SCALE, SCALE)
from srm_model import pick_device, load_trained_model, predict

CROP = 160      # crop size in native 10 m pixels
ZOOM = 40       # size of the zoomed-in box, in native pixels (400 m x 400 m)


def load_tile(path):
    with rasterio.open(path) as src:
        bands = src.read().astype(np.float32)
        nodata = src.nodata
    if nodata is not None:
        bands[bands == nodata] = 0.0
    bands = np.nan_to_num(bands, nan=0.0)
    return np.transpose(np.clip(bands / REFLECTANCE_SCALE, 0.0, 1.0), (1, 2, 0))


def demo_one(path, model, device):
    name = os.path.splitext(os.path.basename(path))[0].replace("S2_", "")
    img = load_tile(path)
    h, w, _ = img.shape
    if h < CROP or w < CROP:
        print("  %s: tile too small, skipped" % name)
        return
    y0, x0 = (h - CROP) // 2, (w - CROP) // 2
    crop = np.ascontiguousarray(img[y0:y0 + CROP, x0:x0 + CROP])
    if np.mean(np.all(crop == 0, axis=-1)) > 0.01:
        print("  %s: middle of the tile has empty pixels, skipped" % name)
        return

    big = CROP * SCALE
    bic = np.clip(cv2.resize(crop, (big, big), interpolation=cv2.INTER_CUBIC), 0, 1)
    sr = predict(model, crop[None], device, batch_size=1)[0]

    lo, hi = stretch_limits(crop)
    native_show = cv2.resize(to_display(crop, lo, hi), (big, big), interpolation=cv2.INTER_NEAREST)
    full = [native_show, to_display(bic, lo, hi), to_display(sr, lo, hi)]

    z0 = (CROP - ZOOM) // 2 * SCALE          # zoom box, in output pixels
    zs = ZOOM * SCALE
    titles = ["Native Sentinel-2 (10 m)", "Bicubic 4x (about 2.5 m grid)", "CNN 4x (about 2.5 m grid)"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10.4))
    for c in range(3):
        axes[0, c].imshow(full[c])
        axes[0, c].set_title(titles[c], fontsize=12)
        axes[0, c].add_patch(plt.Rectangle((z0, z0), zs, zs, fill=False, edgecolor="yellow", linewidth=1.5))
        axes[1, c].imshow(full[c][z0:z0 + zs, z0:z0 + zs], interpolation="nearest")
        axes[1, c].set_title("Zoom on the yellow box (400 m x 400 m)", fontsize=10)
        for r in range(2):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    fig.suptitle("%s: model applied to real 10 m data. No 2.5 m ground truth exists, "
                 "so this is a visual comparison only." % name.replace("_", " ").title(), fontsize=12)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "7_demo_%s.png" % name)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("  saved %s" % out)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tiles = sorted(glob.glob(os.path.join(RAW_TILES_DIR, "*.tif")))
    if not tiles:
        raise SystemExit("No .tif files found in %s" % RAW_TILES_DIR)
    device = pick_device()
    model, ckpt = load_trained_model(CHECKPOINT_PATH, device)
    print("Loaded model from epoch %d. Making demo images for %d tiles...\n" % (ckpt["epoch"], len(tiles)))
    for p in tiles:
        demo_one(p, model, device)
    print("\nDone. Images are in: %s" % RESULTS_DIR)


if __name__ == "__main__":
    main()
