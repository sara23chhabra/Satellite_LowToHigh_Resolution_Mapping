"""
STEP 9: does the model work in places it has NEVER trained on?

So far the test patches came from the same regions as the training patches
(different ground, same place). This test is stricter:

  - five whole regions are locked away (one per land type)
  - a fresh model is trained on the other 21 regions only
  - both models are then scored on the test patches of the five locked regions:
        "seen"    = your current model, which trained on those regions
        "unseen"  = the new model, which never saw them

How to read the result:
  - If "unseen" gains almost as much over bicubic as "seen", the model
    generalises to new places.
  - If "unseen" gains much less, the model depends on having seen the region.

The new model has the same size as your current model and gets the same
amount of training. It is saved as srm_cnn_unseen.pt and does not replace
your current model.

Run (about 45 minutes with the small model):
    caffeinate -i python3 step9_unseen_test.py
"""

import os
import copy
import time
import numpy as np
import torch
import torch.nn as nn

from srm_common import (load_split, bicubic_upsample, all_metrics, save_csv,
                        RESULTS_DIR, MODELS_DIR, CHECKPOINT_PATH, DATASET)
from srm_model import SRMNet, pick_device, to_tensor, predict, load_trained_model
from step3_train import augment, validate, BATCH_SIZE, LEARNING_RATE, SEED

# One region per land type, never shown to the new model.
HOLDOUT = ["hyderabad_urban", "haryana_farmland", "bikaner_desert", "kanha_forest", "pulicat_water"]
STEPS = 13600           # same amount of training as the current model (100 epochs x 136 steps)
EVAL_EVERY = 400


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = pick_device()
    seen_model, ckpt = load_trained_model(CHECKPOINT_PATH, device)
    n_blocks, n_features = ckpt["n_blocks"], ckpt["n_features"]

    lr_tr, hr_tr, reg_tr = load_split("train")
    lr_va, hr_va, reg_va = load_split("val")
    lr_te, hr_te, reg_te = load_split("test")
    missing = [r for r in HOLDOUT if r not in set(reg_te.tolist())]
    if missing:
        raise SystemExit("These hold-out regions are not in dataset %s: %s" % (DATASET, missing))

    keep_tr = ~np.isin(reg_tr, HOLDOUT)
    keep_va = ~np.isin(reg_va, HOLDOUT)
    x_tr, y_tr = to_tensor(lr_tr[keep_tr]), to_tensor(hr_tr[keep_tr])
    x_va, y_va = to_tensor(lr_va[keep_va]), to_tensor(hr_va[keep_va])
    print("Dataset %s | device %s | model: %d blocks, %d feature maps" % (DATASET, device, n_blocks, n_features))
    print("Locked away: %s" % ", ".join(HOLDOUT))
    print("Training on %d patches from %d regions (%d patches removed)\n"
          % (keep_tr.sum(), len(set(reg_tr[keep_tr].tolist())), (~keep_tr).sum()))

    torch.manual_seed(SEED)
    model = SRMNet(n_features=n_features, n_blocks=n_blocks).to(device)
    loss_fn = nn.L1Loss()
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=1e-6)

    best_l1, best_state, step, t0 = float("inf"), None, 0, time.time()
    model.train()
    try:
        while step < STEPS:
            order = torch.randperm(len(x_tr))
            for i in range(0, len(order), BATCH_SIZE):
                idx = order[i:i + BATCH_SIZE]
                x, y = augment(x_tr[idx], y_tr[idx])
                x, y = x.to(device), y.to(device)
                loss = loss_fn(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                step += 1
                if step % EVAL_EVERY == 0:
                    val_l1, val_psnr = validate(model, x_va, y_va, device)
                    mark = ""
                    if val_l1 < best_l1:
                        best_l1, best_state, mark = val_l1, copy.deepcopy(model.state_dict()), "  <- best"
                    print("step %5d/%d  val PSNR %.2f dB%s" % (step, STEPS, val_psnr, mark))
                    if step == EVAL_EVERY:
                        print("          estimated total time: about %.0f minutes"
                              % ((time.time() - t0) * STEPS / EVAL_EVERY / 60.0))
                    model.train()
                if step >= STEPS:
                    break
    except KeyboardInterrupt:
        print("\nStopped early. Using the best model so far.")
    if best_state is None:
        raise SystemExit("Stopped before the first check, nothing to evaluate.")
    model.load_state_dict(best_state)
    out_model = os.path.join(MODELS_DIR, "srm_cnn_unseen.pt")
    torch.save({"model": best_state, "epoch": 0, "val_l1": best_l1, "val_psnr": 0.0,
                "n_features": n_features, "n_blocks": n_blocks, "holdout": HOLDOUT}, out_model)

    # ---- score both models on the locked regions' test patches ----
    te = np.isin(reg_te, HOLDOUT)
    lr, hr, regions = lr_te[te], hr_te[te], reg_te[te]
    m_bic = all_metrics(bicubic_upsample(lr), hr)
    m_seen = all_metrics(predict(seen_model, lr, device), hr)
    m_unseen = all_metrics(predict(model, lr, device), hr)

    print("\nUNSEEN-REGION TEST (test patches of the five locked regions)")
    print("%-20s%4s | %9s%9s%9s | %11s%13s" %
          ("region", "n", "bicubic", "seen", "unseen", "gain seen", "gain unseen"))
    rows = []
    groups = [(r, regions == r) for r in HOLDOUT] + [("ALL FIVE", np.ones(len(regions), dtype=bool))]
    for label, mask in groups:
        b, s, u = m_bic["psnr"][mask].mean(), m_seen["psnr"][mask].mean(), m_unseen["psnr"][mask].mean()
        if label == "ALL FIVE":
            print("-" * 84)
        print("%-20s%4d | %9.2f%9.2f%9.2f | %+11.2f%+13.2f" % (label, mask.sum(), b, s, u, s - b, u - b))
        rows.append((label, int(mask.sum()), "%.3f" % b, "%.3f" % s, "%.3f" % u,
                     "%.3f" % (s - b), "%.3f" % (u - b),
                     "%.4f" % m_bic["ssim"][mask].mean(), "%.4f" % m_seen["ssim"][mask].mean(),
                     "%.4f" % m_unseen["ssim"][mask].mean(),
                     "%.4f" % m_bic["sam"][mask].mean(), "%.4f" % m_seen["sam"][mask].mean(),
                     "%.4f" % m_unseen["sam"][mask].mean()))

    gs = (m_seen["psnr"] - m_bic["psnr"]).mean()
    gu = (m_unseen["psnr"] - m_bic["psnr"]).mean()
    print("\nPSNR in dB. 'seen' trained on these regions, 'unseen' never did.")
    print("The unseen model keeps %.0f%% of the gain (%+.2f dB of %+.2f dB)." % (100.0 * gu / gs, gu, gs))
    print("SSIM  bicubic %.4f | seen %.4f | unseen %.4f"
          % (m_bic["ssim"].mean(), m_seen["ssim"].mean(), m_unseen["ssim"].mean()))
    print("SAM   bicubic %.3f | seen %.3f | unseen %.3f  (degrees, lower is better)"
          % (m_bic["sam"].mean(), m_seen["sam"].mean(), m_unseen["sam"].mean()))

    out = os.path.join(RESULTS_DIR, "unseen_test.csv")
    save_csv(out, ["region", "n", "psnr_bicubic", "psnr_seen", "psnr_unseen", "gain_seen", "gain_unseen",
                   "ssim_bicubic", "ssim_seen", "ssim_unseen", "sam_bicubic", "sam_seen", "sam_unseen"], rows)
    print("\nSaved: %s\nModel: %s" % (out, out_model))


if __name__ == "__main__":
    main()
