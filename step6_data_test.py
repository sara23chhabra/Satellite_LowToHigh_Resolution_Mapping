"""
STEP 6: is the amount of data what limits the model?

What this does:
  - trains the SAME network three times, on 25%, 50% and 100% of the training patches
  - every run gets the SAME number of update steps, so the only thing that
    differs is how much data the model sees
  - checks each run on the full validation set
  - prints a small table and saves:
        results/data_test.csv
        results/8_data_test.png

How to read the result:
  - If the gain keeps growing from 25% -> 50% -> 100%, more data should help.
  - If 50% and 100% give nearly the same gain, data is NOT the main limit,
    and collecting more will not change the score much.

This does not touch your saved model (models/srm_cnn_best.pt).

Run (about 20 minutes on your Mac):
    python3 step6_data_test.py
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn

from srm_common import load_split, save_csv, RESULTS_DIR
from srm_model import SRMNet, pick_device, to_tensor
from step3_train import augment, validate, BATCH_SIZE, LEARNING_RATE, SEED

FRACTIONS = [0.25, 0.5, 1.0]
STEPS = 2500            # update steps per run (about 40 epochs of the full dataset)
EVAL_EVERY = 250        # check validation this often


def subset_indices(regions, fraction):
    """Take the first `fraction` of each region's patches.

    Patches are stored block by block, so this keeps whole blocks and
    keeps every region represented.
    """
    keep = []
    for r in sorted(set(regions.tolist())):
        idx = np.where(regions == r)[0]
        keep.extend(idx[:max(1, int(round(len(idx) * fraction)))].tolist())
    return np.array(sorted(keep))


def train_once(lr_tr, hr_tr, lr_va, hr_va, device):
    torch.manual_seed(SEED)
    model = SRMNet().to(device)
    loss_fn = nn.L1Loss()
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=1e-6)

    best_psnr, step = -1.0, 0
    model.train()
    while step < STEPS:
        order = torch.randperm(len(lr_tr))
        for i in range(0, len(order), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            x, y = augment(lr_tr[idx], hr_tr[idx])
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % EVAL_EVERY == 0:
                _, psnr = validate(model, lr_va, hr_va, device)
                best_psnr = max(best_psnr, psnr)
                print("    step %4d/%d  val PSNR %.2f dB" % (step, STEPS, psnr))
                model.train()
            if step >= STEPS:
                break
    return best_psnr


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    lr_all, hr_all, regions = load_split("train")
    lr_va, hr_va, _ = load_split("val")
    lr_va, hr_va = to_tensor(lr_va), to_tensor(hr_va)
    device = pick_device()

    # Untrained network == bicubic, so this is the baseline to beat.
    torch.manual_seed(SEED)
    _, bicubic_psnr = validate(SRMNet().to(device), lr_va, hr_va, device)
    print("Device: %s   |   bicubic val PSNR: %.2f dB   |   %d steps per run\n"
          % (device, bicubic_psnr, STEPS))

    rows = []
    for frac in FRACTIONS:
        idx = subset_indices(regions, frac)
        print("Training on %3.0f%% of the data (%d patches)..." % (frac * 100, len(idx)))
        t0 = time.time()
        best = train_once(to_tensor(lr_all[idx]), to_tensor(hr_all[idx]), lr_va, hr_va, device)
        rows.append((frac, len(idx), best, best - bicubic_psnr))
        print("    done in %.1f min\n" % ((time.time() - t0) / 60.0))

    print("DATA TEST (same number of training steps for every run)")
    print("%-10s%10s%16s%18s" % ("data used", "patches", "val PSNR (dB)", "gain vs bicubic"))
    for frac, n, best, gain in rows:
        print("%-10s%10d%16.2f%+18.3f" % ("%.0f%%" % (frac * 100), n, best, gain))

    step_up = rows[-1][3] - rows[-2][3]
    print("\nGoing from 50%% to 100%% of the data changed the gain by %+.3f dB." % step_up)
    if step_up > 0.03:
        print("The gain is still growing with data, so more data should help.")
    else:
        print("The gain barely moved, so data is probably not the main limit.")
    print("(One run per setting, so treat differences under about 0.03 dB as noise.)")

    save_csv(os.path.join(RESULTS_DIR, "data_test.csv"),
             ["fraction", "n_patches", "best_val_psnr_db", "gain_vs_bicubic_db"],
             [("%.2f" % f, n, "%.3f" % b, "%.3f" % g) for f, n, b, g in rows])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r[1] for r in rows], [r[3] for r in rows], marker="o", color="#1a73e8")
    for _, n, _, g in rows:
        ax.annotate("%+.2f dB" % g, (n, g), textcoords="offset points", xytext=(0, 8), ha="center")
    ax.set_xlabel("Number of training patches")
    ax.set_ylabel("Validation PSNR gain over bicubic (dB)")
    ax.set_title("Does more training data help?")
    ax.set_ylim(0, max(r[3] for r in rows) * 1.25 + 0.01)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "8_data_test.png")
    fig.savefig(out, dpi=200)
    print("\nSaved: %s" % out)


if __name__ == "__main__":
    main()
