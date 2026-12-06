"""
STEP 7: is the SIZE of the model what limits the result?

What this does:
  - trains three versions of the network on the same data, for the same
    number of update steps:
        small       8 residual blocks, 64 feature maps   (the current model)
        deeper     16 residual blocks, 64 feature maps
        deep+wide  16 residual blocks, 96 feature maps
  - checks each on the validation set
  - prints a table and saves:
        <results folder>/model_test.csv
        <results folder>/9_model_test.png

How to read the result:
  - If the bigger models gain clearly more than the small one, model size
    is a limit, and the final model should be bigger.
  - If all three land within about 0.03 dB, size is not the limit.

This does not touch the saved model (srm_cnn_best.pt).
It uses whichever dataset is selected in srm_common.py (DATASET).

Run (roughly 1 hour on an Apple-silicon Mac; the last model is the slow one):
    caffeinate -i python3 step7_model_test.py
"""

import os
import time
import torch
import torch.nn as nn

from srm_common import load_split, save_csv, RESULTS_DIR, DATASET
from srm_model import SRMNet, pick_device, to_tensor
from step3_train import augment, validate, BATCH_SIZE, LEARNING_RATE, SEED

# name, residual blocks, feature maps
MODELS = [("small", 8, 64), ("deeper", 16, 64), ("deep+wide", 16, 96)]
STEPS = 2500            # same as step6_data_test.py, so the numbers are comparable
EVAL_EVERY = 250


def train_once(n_blocks, n_features, lr_tr, hr_tr, lr_va, hr_va, device):
    torch.manual_seed(SEED)
    model = SRMNet(n_features=n_features, n_blocks=n_blocks).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    loss_fn = nn.L1Loss()
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=1e-6)

    best, step = -1.0, 0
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
                best = max(best, psnr)
                print("    step %4d/%d  val PSNR %.2f dB" % (step, STEPS, psnr))
                model.train()
            if step >= STEPS:
                break
    return best, n_params


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    lr_tr, hr_tr, _ = load_split("train")
    lr_va, hr_va, _ = load_split("val")
    lr_tr, hr_tr, lr_va, hr_va = to_tensor(lr_tr), to_tensor(hr_tr), to_tensor(lr_va), to_tensor(hr_va)
    device = pick_device()

    torch.manual_seed(SEED)
    _, bicubic = validate(SRMNet().to(device), lr_va, hr_va, device)   # untrained == bicubic
    print("Dataset %s | device %s | %d training patches | bicubic val PSNR %.2f dB\n"
          % (DATASET, device, len(lr_tr), bicubic))

    rows = []
    for name, blocks, feats in MODELS:
        print("Training '%s' (%d blocks, %d feature maps)..." % (name, blocks, feats))
        t0 = time.time()
        best, n_params = train_once(blocks, feats, lr_tr, hr_tr, lr_va, hr_va, device)
        mins = (time.time() - t0) / 60.0
        rows.append((name, blocks, feats, n_params, best, best - bicubic, mins))
        print("    done in %.1f min\n" % mins)

    print("MODEL SIZE TEST (same data, same number of training steps)")
    print("%-11s%8s%10s%12s%15s%12s%9s" % ("model", "blocks", "features", "parameters",
                                           "val PSNR (dB)", "gain (dB)", "minutes"))
    for name, b, f, p, best, gain, mins in rows:
        print("%-11s%8d%10d%11.2fM%15.2f%+12.3f%9.1f" % (name, b, f, p / 1e6, best, gain, mins))

    diff = max(r[5] for r in rows[1:]) - rows[0][5]
    print("\nBest bigger model vs the small one: %+.3f dB." % diff)
    if diff > 0.03:
        print("A bigger model helps, so model size is one of the limits.")
    else:
        print("A bigger model barely helps, so model size is probably not the limit.")
    print("(One run per model, so treat differences under about 0.03 dB as noise.)")

    save_csv(os.path.join(RESULTS_DIR, "model_test.csv"),
             ["model", "blocks", "features", "parameters", "best_val_psnr_db", "gain_vs_bicubic_db", "minutes"],
             [(n, b, f, p, "%.3f" % best, "%.3f" % g, "%.1f" % m) for n, b, f, p, best, g, m in rows])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["%s\n%d blocks, %d maps\n%.2fM params" % (r[0], r[1], r[2], r[3] / 1e6) for r in rows]
    gains = [r[5] for r in rows]
    ax.bar(range(len(rows)), gains, 0.6, color="#1a73e8")
    for i, g in enumerate(gains):
        ax.text(i, g, "%+.2f dB" % g, ha="center", va="bottom")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Validation PSNR gain over bicubic (dB)")
    ax.set_title("Does a bigger model help?")
    ax.set_ylim(0, max(gains) * 1.25 + 0.01)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "9_model_test.png")
    fig.savefig(out, dpi=200)
    print("\nSaved: %s" % out)


if __name__ == "__main__":
    main()
