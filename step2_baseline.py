"""
STEP 2: the bicubic baseline (your first real numbers).

What this does:
  - takes every 32x32 LR test patch
  - stretches it to 128x128 with plain bicubic interpolation (no AI)
  - compares it with the real 128x128 HR patch using PSNR, SSIM and SAM
  - prints a table per region and saves it to results/baseline_results.csv

These are the numbers the CNN has to beat.

Run (takes a few seconds, no PyTorch needed):
    python3 step2_baseline.py
"""

import os
from srm_common import (load_split, bicubic_upsample, all_metrics, region_rows,
                        save_csv, RESULTS_DIR)


def main():
    lr, hr, regions = load_split("test")
    print("Test set: %d patches from %d regions\n" % (len(lr), len(set(regions.tolist()))))

    m = all_metrics(bicubic_upsample(lr), hr)

    print("BICUBIC BASELINE (4x, test set)")
    print("%-20s%6s%11s%9s%11s" % ("region", "n", "PSNR (dB)", "SSIM", "SAM (deg)"))
    rows = []
    for label, mask in region_rows(regions):
        row = (label, int(mask.sum()), m["psnr"][mask].mean(), m["ssim"][mask].mean(), m["sam"][mask].mean())
        rows.append(row)
        if label == "ALL":
            print("-" * 57)
        print("%-20s%6d%11.2f%9.4f%11.3f" % row)

    out = os.path.join(RESULTS_DIR, "baseline_results.csv")
    save_csv(out, ["region", "n_patches", "psnr_db", "ssim", "sam_deg"],
             [(r[0], r[1], "%.3f" % r[2], "%.4f" % r[3], "%.4f" % r[4]) for r in rows])
    print("\nSaved: %s" % out)
    print("Higher PSNR and SSIM are better. Lower SAM is better.")


if __name__ == "__main__":
    main()
