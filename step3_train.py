"""
STEP 3: train the CNN.

What this does:
  - loads the train and validation patches
  - builds the network (see srm_model.py)
  - shows it the training patches again and again (each full pass = 1 epoch),
    randomly flipped and rotated each time (data augmentation)
  - after every epoch, checks it on the validation patches
  - saves the best version so far to   models/srm_cnn_best.pt
  - saves a loss graph to              results/training_curve.png
  - saves the numbers to               results/training_log.csv

Run a 1-minute test first, to check everything works:
    python3 step3_train.py --quick

Then the real training:
    python3 step3_train.py

You can stop it early with Ctrl+C. The best model so far is already saved.
To train for a different number of epochs:  python3 step3_train.py --epochs 60
To train a bigger network:                  python3 step3_train.py --blocks 16 --features 96
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn

from srm_common import load_split, save_csv, MODELS_DIR, RESULTS_DIR, CHECKPOINT_PATH
from srm_model import SRMNet, pick_device, to_tensor, N_FEATURES, N_BLOCKS

# ---- Training settings ----
EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 2e-4        # how big each correction step is
SEED = 42


def augment(lr, hr):
    """Random flip / 90-degree rotation, applied identically to LR and HR."""
    k = int(torch.randint(0, 4, (1,)))
    if k:
        lr, hr = torch.rot90(lr, k, (2, 3)), torch.rot90(hr, k, (2, 3))
    if torch.rand(1) < 0.5:
        lr, hr = torch.flip(lr, (3,)), torch.flip(hr, (3,))
    return lr, hr


def validate(model, lr, hr, device):
    """Return (mean L1 error, mean PSNR in dB) on the validation set."""
    model.eval()
    l1_sum, psnr_sum = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(lr), 32):
            x, y = lr[i:i + 32].to(device), hr[i:i + 32].to(device)
            out = model(x).clamp(0.0, 1.0)
            l1_sum += (out - y).abs().mean(dim=(1, 2, 3)).sum().item()
            mse = ((out - y) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
            psnr_sum += (10.0 * torch.log10(1.0 / mse)).sum().item()
    return l1_sum / len(lr), psnr_sum / len(lr)


def save_curve(log, start_psnr, prefix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [r[0] for r in log]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, [r[1] for r in log], label="Training")
    a1.plot(ep, [r[2] for r in log], label="Validation")
    a1.set_xlabel("Epoch"); a1.set_ylabel("L1 loss (lower is better)")
    a1.set_title("Loss during training"); a1.legend(frameon=False)
    a2.plot(ep, [r[3] for r in log], label="CNN (validation)")
    a2.axhline(start_psnr, color="gray", linestyle="--", label="Bicubic baseline")
    a2.set_xlabel("Epoch"); a2.set_ylabel("PSNR in dB (higher is better)")
    a2.set_title("Validation PSNR"); a2.legend(frameon=False)
    for a in (a1, a2):
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, prefix + "training_curve.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--quick", action="store_true", help="tiny test run: 2 epochs on 64 patches")
    ap.add_argument("--blocks", type=int, default=N_BLOCKS, help="number of residual blocks (default 8)")
    ap.add_argument("--features", type=int, default=N_FEATURES, help="feature maps per layer (default 64)")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    lr_tr, hr_tr, _ = load_split("train")
    lr_va, hr_va, _ = load_split("val")
    epochs = args.epochs
    ckpt_path = CHECKPOINT_PATH
    if args.quick:
        lr_tr, hr_tr, lr_va, hr_va = lr_tr[:64], hr_tr[:64], lr_va[:32], hr_va[:32]
        epochs = 2
        ckpt_path = os.path.join(MODELS_DIR, "quick_test.pt")   # do not overwrite a real model

    lr_tr, hr_tr, lr_va, hr_va = to_tensor(lr_tr), to_tensor(hr_tr), to_tensor(lr_va), to_tensor(hr_va)

    device = pick_device()
    model = SRMNet(n_features=args.features, n_blocks=args.blocks).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("Device: %s   |   model size: %.2f million parameters" % (device, n_params / 1e6))
    print("Training patches: %d   validation patches: %d   epochs: %d\n" % (len(lr_tr), len(lr_va), epochs))

    loss_fn = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # Before training the network outputs exactly the bicubic image.
    start_l1, start_psnr = validate(model, lr_va, hr_va, device)
    print("Before training (same as bicubic): val L1 %.5f, val PSNR %.2f dB\n" % (start_l1, start_psnr))

    best_l1 = float("inf")
    best_epoch = 0
    log = []
    try:
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            model.train()
            order = torch.randperm(len(lr_tr))
            running, n_batches = 0.0, 0
            for i in range(0, len(order), BATCH_SIZE):
                idx = order[i:i + BATCH_SIZE]
                x, y = augment(lr_tr[idx], hr_tr[idx])
                x, y = x.to(device), y.to(device)
                loss = loss_fn(model(x), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running += loss.item()
                n_batches += 1
            scheduler.step()

            train_l1 = running / n_batches
            val_l1, val_psnr = validate(model, lr_va, hr_va, device)
            log.append((epoch, train_l1, val_l1, val_psnr))

            mark = ""
            if val_l1 < best_l1:
                best_l1, best_epoch = val_l1, epoch
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_l1": val_l1,
                            "val_psnr": val_psnr, "n_features": args.features, "n_blocks": args.blocks},
                           ckpt_path)
                mark = "  <- best so far, saved"
            secs = time.time() - t0
            print("epoch %3d/%d  train L1 %.5f  val L1 %.5f  val PSNR %.2f dB  (%.0fs)%s"
                  % (epoch, epochs, train_l1, val_l1, val_psnr, secs, mark))
            if epoch == 1 and epochs > 2:
                print("          estimated total time: about %.0f minutes" % (secs * epochs / 60.0))
    except KeyboardInterrupt:
        print("\nStopped early. The best model so far is saved.")

    if not log:
        return
    prefix = "quick_test_" if args.quick else ""     # a test run never overwrites real results
    save_csv(os.path.join(RESULTS_DIR, prefix + "training_log.csv"),
             ["epoch", "train_l1", "val_l1", "val_psnr_db"],
             [(e, "%.6f" % a, "%.6f" % b, "%.3f" % c) for e, a, b, c in log])
    curve = save_curve(log, start_psnr, prefix)

    best_psnr = [r[3] for r in log if r[0] == best_epoch][0]
    print("\nBest epoch: %d   val PSNR %.2f dB   (bicubic: %.2f dB, gain %+.2f dB)"
          % (best_epoch, best_psnr, start_psnr, best_psnr - start_psnr))
    print("Model saved to: %s" % ckpt_path)
    print("Loss graph:     %s" % curve)
    if args.quick:
        print("\nQuick test finished without errors. Now run:  python3 step3_train.py")


if __name__ == "__main__":
    main()
