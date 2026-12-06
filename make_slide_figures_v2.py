"""
Slide figure generator for the SRM project, VERSION 2.
(Figure 3 now shows the 256x256 block split used by generate_patches_v2.py.)

Reads your downloaded GeoTIFF tiles and the generated .npy patches, and saves
clean, labeled PNG images you can drop straight into your slides.

Outputs (saved to data/figures/):
  1_single_tile_<region>.png   - one true-color tile per region
  2_region_collage.png         - all regions in one grid
  3_patch_grid_overlay.png     - a tile with the block grid drawn on it + sample patches
  4_lr_hr_pairs.png            - LR input vs bicubic vs HR target (your key slide)

Run:
    python3 make_slide_figures_v2.py
"""

import os
import glob
import numpy as np
import rasterio
import cv2
import matplotlib
matplotlib.use("Agg")  # save to files, no popup windows needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ---- Paths (same as your other scripts) ----
BASE_DIR = os.path.expanduser("~/Documents/Sara/College/SRM/data")
RAW_TILES_DIR = os.path.join(BASE_DIR, "raw_tiles")
PATCHES_DIR = os.path.join(BASE_DIR, "patches")
FIG_DIR = os.path.join(BASE_DIR, "figures")

REFLECTANCE_SCALE = 10000.0
HR_PATCH_SIZE = 128
STRIDE = 64
BLOCK_SIZE = 256

# Band order from the download script: B2 (Blue), B3 (Green), B4 (Red), B8 (NIR)
RGB_IDX = [2, 1, 0]  # Red, Green, Blue


def load_tile(path):
    """Return (H, W, 4) float array in 0-1 reflectance."""
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32) / REFLECTANCE_SCALE
    arr = np.clip(arr, 0.0, 1.0)
    return np.transpose(arr, (1, 2, 0))


def to_rgb(img4):
    """Take a 4-band image, return a displayable RGB image with a contrast stretch.

    Raw satellite reflectance is usually dark (values around 0.0-0.3), so showing it
    directly looks nearly black. We stretch between the 2nd and 98th percentile.
    """
    rgb = img4[..., RGB_IDX]
    valid = rgb[rgb.sum(axis=-1) > 0]
    if valid.size == 0:
        return np.zeros_like(rgb)
    lo, hi = np.percentile(valid, 2), np.percentile(valid, 98)
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    return np.clip((rgb - lo) / (hi - lo), 0, 1)


def pretty_name(path):
    name = os.path.splitext(os.path.basename(path))[0]
    name = name.replace("S2_", "").replace("_", " ")
    return name.title()


def fig_single_tiles(tile_paths):
    for p in tile_paths:
        img = to_rgb(load_tile(p))
        h, w = img.shape[:2]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(img)
        ax.set_title(f"{pretty_name(p)}\nSentinel-2 composite, 10 m, true color ({w}x{h} px)", fontsize=11)
        ax.axis("off")
        out = os.path.join(FIG_DIR, f"1_single_tile_{os.path.splitext(os.path.basename(p))[0]}.png")
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"  saved {len(tile_paths)} single-tile images")


def fig_collage(tile_paths):
    n = len(tile_paths)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, p in zip(axes, tile_paths):
        ax.imshow(to_rgb(load_tile(p)))
        ax.set_title(pretty_name(p), fontsize=12)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Study regions across India (Sentinel-2, 10 m, true color)", fontsize=15, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "2_region_collage.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  saved region collage")


def fig_patch_grid(tile_paths):
    """Show the 256x256 block grid on one tile, plus sample patches from one block."""
    chosen = next((p for p in tile_paths if "urban" in p.lower()), tile_paths[0])
    img4 = load_tile(chosen)
    rgb = to_rgb(img4)
    h, w = rgb.shape[:2]

    fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(2, 4, width_ratios=[2.2, 1, 1, 1])
    ax_main = fig.add_subplot(gs[:, 0])
    ax_main.imshow(rgb)
    ax_main.set_title(f"{pretty_name(chosen)}: {BLOCK_SIZE}x{BLOCK_SIZE} blocks (yellow).\n"
                      "Each block goes wholly to train, val or test. Cyan = example block", fontsize=11)
    ax_main.axis("off")

    blocks = [(bx * BLOCK_SIZE, by * BLOCK_SIZE)
              for by in range(h // BLOCK_SIZE) for bx in range(w // BLOCK_SIZE)]
    for (x, y) in blocks:
        ax_main.add_patch(mpatches.Rectangle((x, y), BLOCK_SIZE, BLOCK_SIZE,
                                             fill=False, edgecolor="yellow", linewidth=1.0))

    # Highlight one block near the middle and show 6 of the 9 patches cut inside it
    bx0, by0 = blocks[len(blocks) // 2]
    ax_main.add_patch(mpatches.Rectangle((bx0, by0), BLOCK_SIZE, BLOCK_SIZE,
                                         fill=False, edgecolor="cyan", linewidth=2.5))
    offsets = [(ox, oy) for oy in range(0, BLOCK_SIZE - HR_PATCH_SIZE + 1, STRIDE)
               for ox in range(0, BLOCK_SIZE - HR_PATCH_SIZE + 1, STRIDE)]
    for i, (ox, oy) in enumerate(offsets[:6]):
        x, y = bx0 + ox, by0 + oy
        ax = fig.add_subplot(gs[i // 3, 1 + i % 3])
        ax.imshow(rgb[y:y + HR_PATCH_SIZE, x:x + HR_PATCH_SIZE])
        ax.set_title(f"Patch {i + 1} of {len(offsets)} (128x128)", fontsize=10)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "3_patch_grid_overlay.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  saved patch grid overlay")


def fig_lr_hr_pairs(n_examples=4):
    hr_path = os.path.join(PATCHES_DIR, "hr_train.npy")
    lr_path = os.path.join(PATCHES_DIR, "lr_train.npy")
    if not (os.path.exists(hr_path) and os.path.exists(lr_path)):
        print("  skipped LR/HR pairs: run generate_patches_v2.py first")
        return
    hr = np.load(hr_path)
    lr = np.load(lr_path)

    rng = np.random.default_rng(7)
    idxs = rng.choice(len(hr), size=n_examples, replace=False)

    fig, axes = plt.subplots(n_examples, 3, figsize=(9, 3 * n_examples))
    titles = ["LR input (32x32)", "Bicubic upsample (128x128)", "HR target (128x128)"]
    for r, i in enumerate(idxs):
        lr_img = lr[i]
        hr_img = hr[i]
        bicubic = cv2.resize(lr_img, (HR_PATCH_SIZE, HR_PATCH_SIZE), interpolation=cv2.INTER_CUBIC)

        # Use the HR patch's own contrast range for all three so they are comparable
        rgb_hr = hr_img[..., RGB_IDX]
        lo, hi = np.percentile(rgb_hr, 2), np.percentile(rgb_hr, 98)
        if hi - lo < 1e-6:
            hi = lo + 1e-6

        def show(a):
            return np.clip((a[..., RGB_IDX] - lo) / (hi - lo), 0, 1)

        # LR shown with nearest-neighbor so you can literally see the big pixels
        lr_show = cv2.resize(show(lr_img), (HR_PATCH_SIZE, HR_PATCH_SIZE), interpolation=cv2.INTER_NEAREST)
        panels = [lr_show, show(np.clip(bicubic, 0, 1)), show(hr_img)]
        for c in range(3):
            axes[r, c].imshow(panels[c])
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=11)

    fig.suptitle("Synthetic training pairs: the model learns LR -> HR", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "4_lr_hr_pairs.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  saved LR/HR pair comparison")


def main():
    tile_paths = sorted(glob.glob(os.path.join(RAW_TILES_DIR, "*.tif")))
    if not tile_paths:
        print(f"No .tif files found in {RAW_TILES_DIR}")
        return
    os.makedirs(FIG_DIR, exist_ok=True)
    print(f"Found {len(tile_paths)} tiles. Making figures...\n")

    fig_single_tiles(tile_paths)
    fig_collage(tile_paths)
    fig_patch_grid(tile_paths)
    fig_lr_hr_pairs()

    print(f"\nDone. Open this folder to see your images:\n  {FIG_DIR}")


if __name__ == "__main__":
    main()
