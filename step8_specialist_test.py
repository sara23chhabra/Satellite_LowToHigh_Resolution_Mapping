"""
STEP 8: would one specialist model per land type beat the single general model?

What this does:
  - loads the trained general model (srm_cnn_best.pt)
  - for each land type (urban, farmland, desert, forest, water):
        1. scores the general model on that type's validation patches
        2. makes a copy and trains it further ONLY on that type's training patches
        3. scores the specialist copy on the same validation patches
  - prints general vs specialist for every type and saves
        <results folder>/specialist_test.csv

How to read the result:
  - If specialists gain clearly more (over about 0.05 dB), the "classify the
    land type first, then use a specialist" idea is worth building.
  - If they land within about 0.03 dB of the general model, the single model
    is already doing the job and the idea can be dropped.

The land type is taken from the region name (for example punjab_farmland).
This does not change the saved general model.

Run (about 15 minutes):
    caffeinate -i python3 step8_specialist_test.py
"""

import os
import copy
import numpy as np
import torch
import torch.nn as nn

from srm_common import load_split, save_csv, RESULTS_DIR, CHECKPOINT_PATH, DATASET
from srm_model import pick_device, to_tensor, load_trained_model
from step3_train import augment, validate, BATCH_SIZE, SEED

STEPS = 800             # extra training steps per specialist
EVAL_EVERY = 200
FINE_TUNE_LR = 5e-5     # smaller than the original 2e-4: we are adjusting, not starting over
TYPES = ["urban", "farmland", "desert", "forest", "water"]


def land_type(region):
    t = region.split("_")[-1]
    return "urban" if t == "coastal" else t      # mumbai_coastal counts as urban


def fine_tune(model, lr_tr, hr_tr, lr_va, hr_va, device):
    torch.manual_seed(SEED)
    loss_fn = nn.L1Loss()
    opt = torch.optim.Adam(model.parameters(), lr=FINE_TUNE_LR)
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
                model.train()
            if step >= STEPS:
                break
    return best


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = pick_device()
    general, ckpt = load_trained_model(CHECKPOINT_PATH, device)
    lr_tr, hr_tr, reg_tr = load_split("train")
    lr_va, hr_va, reg_va = load_split("val")
    type_tr = np.array([land_type(r) for r in reg_tr])
    type_va = np.array([land_type(r) for r in reg_va])
    print("Dataset %s | device %s | general model from epoch %d\n" % (DATASET, device, ckpt["epoch"]))

    rows = []
    for t in TYPES:
        tr, va = type_tr == t, type_va == t
        if tr.sum() == 0 or va.sum() == 0:
            print("%s: no patches, skipped" % t)
            continue
        x_va, y_va = to_tensor(lr_va[va]), to_tensor(hr_va[va])
        _, psnr_general = validate(general, x_va, y_va, device)
        print("Training a %s specialist on %d patches..." % (t, tr.sum()))
        specialist = copy.deepcopy(general)
        psnr_special = fine_tune(specialist, to_tensor(lr_tr[tr]), to_tensor(hr_tr[tr]), x_va, y_va, device)
        rows.append((t, int(tr.sum()), int(va.sum()), psnr_general, psnr_special, psnr_special - psnr_general))
        del specialist

    print("\nSPECIALIST TEST (validation patches of each land type)")
    print("%-10s%8s%8s%14s%16s%12s" % ("type", "train", "val", "general (dB)", "specialist (dB)", "difference"))
    for t, ntr, nva, g, s, d in rows:
        print("%-10s%8d%8d%14.2f%16.2f%+12.3f" % (t, ntr, nva, g, s, d))
    mean_diff = float(np.mean([r[5] for r in rows]))
    print("\nAverage difference: %+.3f dB" % mean_diff)
    if mean_diff > 0.05:
        print("Specialists help. Classifying the land type first could be worth building.")
    else:
        print("Specialists barely help. The single general model is already enough.")
    print("(The specialist keeps its best of %d checks, so differences under about 0.03 dB are noise.)"
          % (STEPS // EVAL_EVERY))

    save_csv(os.path.join(RESULTS_DIR, "specialist_test.csv"),
             ["land_type", "n_train", "n_val", "general_psnr_db", "specialist_psnr_db", "difference_db"],
             [(t, a, b, "%.3f" % g, "%.3f" % s, "%.3f" % d) for t, a, b, g, s, d in rows])
    print("Saved: %s" % os.path.join(RESULTS_DIR, "specialist_test.csv"))


if __name__ == "__main__":
    main()
