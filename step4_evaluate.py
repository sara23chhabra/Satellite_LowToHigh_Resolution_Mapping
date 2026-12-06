"""
STEP 4: final evaluation on the test set (CNN vs bicubic).

What this does:
  - loads the best trained model (models/srm_cnn_best.pt)
  - runs it on the test patches, which it has never seen
  - computes PSNR, SSIM and SAM for bicubic and for the CNN, per region
  - saves:
      results/test_results.csv            the full results table
      results/5_psnr_by_region.png        bar chart of the CNN's gain over bicubic
      results/6_examples_A.png, _B.png    LR | bicubic | CNN | real HR | error maps

Run (after step3_train.py has finished):
    python3 step4_evaluate.py
"""

import os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from srm_common import (load_split, bicubic_upsample, all_metrics, region_rows, save_csv,
                        stretch_limits, to_display, RESULTS_DIR, CHECKPOINT_PATH)
from srm_model import pick_device, load_trained_model, predict

CNN_COLOR = "#1a73e8"


def pretty(name):
    return name.replace("_", " ").title()


def fig_bars(labels, bic, cnn):
    """PSNR gain of the CNN over bicubic, per region (bars start at zero)."""
    gain = np.array(cnn) - np.array(bic)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x, gain, 0.6, color=[CNN_COLOR if l != "ALL" else "#174ea6" for l in labels])
    ax.axhline(0, color="black", linewidth=0.8)
    span = max(gain.max(), 0) - min(gain.min(), 0)
    for xi, g, b, c in zip(x, gain, bic, cnn):
        ax.text(xi, g + 0.02 * span if g >= 0 else g - 0.02 * span,
                "%+.2f dB\n%.1f to %.1f" % (g, b, c),
                ha="center", va="bottom" if g >= 0 else "top", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([pretty(l) for l in labels], rotation=20, ha="right")
    ax.set_ylabel("PSNR gain over bicubic (dB)")
    ax.set_ylim(min(gain.min(), 0) - 0.2 * span, max(gain.max(), 0) + 0.25 * span)
    ax.set_title("Test set: how much the CNN improves on bicubic, by region "
                 "(small text: bicubic to CNN PSNR)")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "5_psnr_by_region.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_examples(idxs, lr, hr, bic, sr, regions, m_bic, m_cnn, filename):
    titles = ["LR input (32x32)", "Bicubic", "CNN (ours)", "Real HR (truth)",
              "Bicubic error", "CNN error"]
    n = len(idxs)
    fig, axes = plt.subplots(n, 6, figsize=(17, 3.05 * n))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(idxs):
        lo, hi = stretch_limits(hr[i])
        size = hr.shape[1]
        lr_show = cv2.resize(to_display(lr[i], lo, hi), (size, size), interpolation=cv2.INTER_NEAREST)
        err_b = np.abs(bic[i] - hr[i]).mean(axis=-1)
        err_c = np.abs(sr[i] - hr[i]).mean(axis=-1)
        vmax = max(float(np.percentile(err_b, 99)), 1e-6)   # same scale for both error maps
        panels = [lr_show, to_display(bic[i], lo, hi), to_display(sr[i], lo, hi), to_display(hr[i], lo, hi)]
        for c in range(4):
            axes[r, c].imshow(panels[c])
        axes[r, 4].imshow(err_b, cmap="magma", vmin=0, vmax=vmax)
        axes[r, 5].imshow(err_c, cmap="magma", vmin=0, vmax=vmax)
        axes[r, 0].set_ylabel(pretty(regions[i]), fontsize=11)
        axes[r, 1].set_xlabel("PSNR %.2f dB" % m_bic["psnr"][i], fontsize=10)
        axes[r, 2].set_xlabel("PSNR %.2f dB" % m_cnn["psnr"][i], fontsize=10)
        for c in range(6):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=11)
    fig.suptitle("Test patches the model never saw. Error maps: brighter = bigger mistake "
                 "(same scale for both)", fontsize=12)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, filename)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    lr, hr, regions = load_split("test")
    device = pick_device()
    model, ckpt = load_trained_model(CHECKPOINT_PATH, device)
    print("Loaded model from epoch %d (val PSNR %.2f dB). Test patches: %d\n"
          % (ckpt["epoch"], ckpt["val_psnr"], len(lr)))

    bic = bicubic_upsample(lr)
    sr = predict(model, lr, device)
    m_bic = all_metrics(bic, hr)
    m_cnn = all_metrics(sr, hr)

    print("TEST RESULTS (4x): bicubic vs CNN")
    print("%-18s%5s | %8s%8s%8s | %8s%8s | %8s%8s" %
          ("", "", "PSNR dB", "", "", "SSIM", "", "SAM deg", ""))
    print("%-18s%5s | %8s%8s%8s | %8s%8s | %8s%8s" %
          ("region", "n", "bicubic", "CNN", "gain", "bicubic", "CNN", "bicubic", "CNN"))
    csv_rows, labels, bars_b, bars_c = [], [], [], []
    for label, mask in region_rows(regions):
        pb, pc = m_bic["psnr"][mask].mean(), m_cnn["psnr"][mask].mean()
        sb, sc = m_bic["ssim"][mask].mean(), m_cnn["ssim"][mask].mean()
        ab, ac = m_bic["sam"][mask].mean(), m_cnn["sam"][mask].mean()
        if label == "ALL":
            print("-" * 96)
        print("%-18s%5d | %8.2f%8.2f%+8.2f | %8.4f%8.4f | %8.3f%8.3f"
              % (label, mask.sum(), pb, pc, pc - pb, sb, sc, ab, ac))
        csv_rows.append((label, int(mask.sum()), "%.3f" % pb, "%.3f" % pc, "%.3f" % (pc - pb),
                         "%.4f" % sb, "%.4f" % sc, "%.4f" % ab, "%.4f" % ac))
        labels.append(label); bars_b.append(pb); bars_c.append(pc)

    better = float(np.mean(m_cnn["psnr"] > m_bic["psnr"])) * 100.0
    print("\nThe CNN beats bicubic (PSNR) on %.0f%% of test patches." % better)

    out_csv = os.path.join(RESULTS_DIR, "test_results.csv")
    save_csv(out_csv, ["region", "n_patches", "psnr_bicubic", "psnr_cnn", "psnr_gain",
                       "ssim_bicubic", "ssim_cnn", "sam_bicubic", "sam_cnn"], csv_rows)
    print("\nSaved: %s" % out_csv)
    print("Saved: %s" % fig_bars(labels, bars_b, bars_c))

    # One example per region, picked at random with a fixed seed (not hand-picked).
    rng = np.random.default_rng(7)
    picks = [int(rng.choice(np.where(regions == r)[0])) for r in sorted(set(regions.tolist()))]
    half = (len(picks) + 1) // 2
    for part, name in ((picks[:half], "6_examples_A.png"), (picks[half:], "6_examples_B.png")):
        if part:
            print("Saved: %s" % fig_examples(part, lr, hr, bic, sr, regions, m_bic, m_cnn, name))


if __name__ == "__main__":
    main()
