"""
STEP 10: test the 10 m -> 2.5 m step against REAL 2.5 m images.

Until now the 2.5 m output could only be judged by eye, because we had no real
2.5 m image of the same place. The free OpenSR-test benchmark has exactly that:
real Sentinel-2 10 m patches paired with real 2.5 m images (aerial photos and
SPOT satellite images, adjusted to Sentinel-2 colours) of the same ground.

This script:
  - downloads those pairs (first run only),
  - sharpens each real Sentinel-2 patch 4x with bicubic and with our CNN,
  - scores both against the real 2.5 m image (PSNR, SSIM, SAM),
  - also asks the benchmark's own tool how much of the added detail is a real
    improvement, how much is invented (hallucination) and how much is missed
    (omission),
  - saves a table (CSV) and example pictures.

Nothing is trained here. It only uses models_v2/srm_cnn_best.pt.

IMPORTANT: the benchmark needs Python 3.10 or newer, so this one script is run
with the separate Python made for it (see the commands Claude gave), e.g.

    cd ~/Documents/Sara/College/SRM
    ~/srm_py311/bin/python step10_real_reference_test.py

Options:
    --datasets naip spain_crops      only these datasets
    --model models_v2/srm_cnn_small.pt   test another saved model
"""

import os
import sys
import argparse
import itertools
import numpy as np
import cv2

from srm_common import (bicubic_upsample, all_metrics, save_csv, stretch_limits,
                        to_display, RESULTS_DIR, CHECKPOINT_PATH, DATASET)

ALL_DATASETS = ["naip", "spain_crops", "spain_urban", "spot"]   # the 4x ones
DATASET_NOTES = {
    "naip": "USA, aerial photos",
    "spain_crops": "Spain, farmland, aerial photos",
    "spain_urban": "Spain, cities, aerial photos",
    "spot": "SPOT satellite",
}
SCALE = 4
# Our band order everywhere in this project: blue, green, red, near-infrared.
# The benchmark stores its 4-band images as red, green, blue, near-infrared.
RGBN_TO_OURS = [2, 1, 0, 3]
# In a full 12- or 13-band Sentinel-2 stack, B2, B3, B4, B8 sit at these positions.
S2_FULL_TO_OURS = [1, 2, 3, 7]
OPENSR_KEYS = ["ha_percent", "om_percent", "im_percent",
               "reflectance", "spectral", "spatial", "synthesis"]
# The benchmark tool has used different names for the same three scores.
OPENSR_ALIASES = {
    "ha_percent": ("ha_percent", "ha_metric", "ha", "hallucination", "hallucinations"),
    "om_percent": ("om_percent", "om_metric", "om", "omission", "omissions"),
    "im_percent": ("im_percent", "im_metric", "im", "improvement", "improvements"),
}
_RAW_SHOWN = [False]


# ------------------------------------------------------------- data handling

def to_nchw(a):
    """Make sure an image stack is (N, bands, H, W)."""
    a = np.asarray(a)
    if a.ndim == 3:
        a = a[None]
    if a.ndim != 4:
        raise ValueError("expected a 4-D image stack, got shape %s" % (a.shape,))
    if a.shape[1] > 16 and a.shape[-1] <= 16:      # bands are last -> move them
        a = a.transpose(0, 3, 1, 2)
    return a


def to_reflectance(a):
    """Benchmark images are whole numbers 0-10000. We use 0-1."""
    a = a.astype(np.float32)
    if np.nanmax(a) > 2.0:
        a = a / 10000.0
    return np.clip(np.nan_to_num(a), 0.0, 1.0)


def prepare(lr_raw, hr_raw):
    """Return (lr, hr, info) in OUR layout: (N, H, W, 4), bands blue/green/red/NIR, 0-1."""
    lr = to_nchw(lr_raw)
    hr = to_nchw(hr_raw)
    info = "LR stack %s %s, HR stack %s %s" % (lr.shape, lr.dtype, hr.shape, hr.dtype)

    if lr.shape[1] == 4:
        lr = lr[:, RGBN_TO_OURS]
    elif lr.shape[1] >= 12:
        lr = lr[:, S2_FULL_TO_OURS]
    else:
        raise ValueError("LR has %d bands, expected 4, 12 or 13" % lr.shape[1])
    if hr.shape[1] != 4:
        raise ValueError("HR has %d bands, expected 4" % hr.shape[1])
    hr = hr[:, RGBN_TO_OURS]

    lr = to_reflectance(lr).transpose(0, 2, 3, 1)
    hr = to_reflectance(hr).transpose(0, 2, 3, 1)

    # The 2.5 m image must be exactly 4x the 10 m one. Trim if it is not.
    h = min(lr.shape[1], hr.shape[1] // SCALE)
    w = min(lr.shape[2], hr.shape[2] // SCALE)
    lr = np.ascontiguousarray(lr[:, :h, :w])
    hr = np.ascontiguousarray(hr[:, :h * SCALE, :w * SCALE])
    return lr, hr, info


def shrink(hr):
    """Average the 2.5 m images down to 10 m (same way we make training inputs)."""
    n, h, w, _ = hr.shape
    return np.stack([cv2.resize(p, (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA)
                     for p in hr])


def band_check(lr, hr_small):
    """Check that our bands line up between the two sensors.

    For every one of our 4 bands, the matching band of the other image should be
    the most similar one. Returns (ok, best_order, text).
    """
    corr = np.zeros((4, 4))
    for i in range(4):
        a = lr[..., i].ravel().astype(np.float64)
        for j in range(4):
            b = hr_small[..., j].ravel().astype(np.float64)
            corr[i, j] = np.corrcoef(a, b)[0, 1]
    best, best_score = None, -1e9
    for perm in itertools.permutations(range(4)):
        s = sum(corr[i, perm[i]] for i in range(4))
        if s > best_score:
            best, best_score = perm, s
    ok = list(best) == [0, 1, 2, 3]
    text = "match of each band with its partner: " + \
           ", ".join("%.3f" % corr[i, i] for i in range(4))
    return ok, list(best), text


# ------------------------------------------------------------------- model

def load_model(path, device):
    import torch
    from srm_model import SRMNet
    if not os.path.exists(path):
        raise SystemExit("No trained model at %s" % path)
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:                       # older PyTorch has no such option
        ckpt = torch.load(path, map_location="cpu")
    model = SRMNet(n_features=ckpt["n_features"], n_blocks=ckpt["n_blocks"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt


# ------------------------------------------------- the benchmark's own scores

def _as_dict(obj):
    if isinstance(obj, dict):
        return obj
    for name in ("model_dump", "dict"):
        if hasattr(obj, name):
            try:
                return getattr(obj, name)()
            except Exception:
                pass
    return None


def opensr_one(metrics, lr, sr, hr):
    """Benchmark scores for one image. Inputs in OUR layout (H, W, 4)."""
    import torch

    def t(a):       # back to the benchmark's layout: (red, green, blue, NIR), bands first
        return torch.from_numpy(np.ascontiguousarray(a[..., RGBN_TO_OURS].transpose(2, 0, 1))).float()

    out = metrics.compute(lr=t(lr), sr=t(sr), hr=t(hr))
    d = _as_dict(out)
    if d is None:
        d = _as_dict(getattr(metrics, "results", None))
    if d is None:
        raise RuntimeError("could not read the result of Metrics.compute(): %r" % (out,))
    if not _RAW_SHOWN[0]:
        _RAW_SHOWN[0] = True
        print("  benchmark tool returned: %r" % (d,))
    res = {}
    for k in OPENSR_KEYS:
        for name in OPENSR_ALIASES.get(k, (k,)):
            if name in d and d[name] is not None:
                try:
                    res[k] = float(d[name])
                except (TypeError, ValueError):
                    continue
                break
    if not res:
        raise RuntimeError("no known scores in the result: %r" % (d,))
    return res


def opensr_scores(lr, bic, cnn, hr):
    """Average benchmark scores over all images, for bicubic and for the CNN.

    Returns (dict_bicubic, dict_cnn) or (None, None) if the tool fails.
    """
    try:
        import opensr_test
        metrics = opensr_test.Metrics()
    except Exception as e:
        print("  (benchmark tool could not start: %s)" % e)
        return None, None
    sums = [{}, {}]
    done = 0
    for i in range(len(lr)):
        try:
            for which, sr in enumerate((bic, cnn)):
                r = opensr_one(metrics, lr[i], sr[i], hr[i])
                for k, v in r.items():
                    sums[which][k] = sums[which].get(k, 0.0) + v
            done += 1
        except Exception as e:
            if done == 0:
                print("  (benchmark scores skipped: %s: %s)" % (type(e).__name__, e))
                return None, None
    if done == 0:
        return None, None
    return ({k: v / done for k, v in sums[0].items()},
            {k: v / done for k, v in sums[1].items()})


# ----------------------------------------------------------------- pictures

def save_examples(name, lr, bic, cnn, hr, gain, out_path):
    """Two example images: the one where the CNN helped most, and a typical one."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(gain)
    picks = [int(order[-1]), int(order[len(order) // 2])]
    labels = ["CNN helped most", "typical patch"]
    crop = 160                                      # zoom window, in 2.5 m pixels
    fig, axes = plt.subplots(len(picks), 4, figsize=(15, 3.9 * len(picks)))
    titles = ["Sentinel-2, real 10 m", "Bicubic 4x", "Our CNN 4x", "Real 2.5 m image"]
    for r, i in enumerate(picks):
        H, W = hr[i].shape[:2]
        c = min(crop, H, W)
        c -= c % SCALE
        y0 = ((H - c) // 2) // SCALE * SCALE
        x0 = ((W - c) // 2) // SCALE * SCALE
        lo, hi = stretch_limits(hr[i][y0:y0 + c, x0:x0 + c])
        lr_crop = lr[i][y0 // SCALE:(y0 + c) // SCALE, x0 // SCALE:(x0 + c) // SCALE]
        panels = [lr_crop, bic[i][y0:y0 + c, x0:x0 + c],
                  cnn[i][y0:y0 + c, x0:x0 + c], hr[i][y0:y0 + c, x0:x0 + c]]
        for k, img in enumerate(panels):
            ax = axes[r, k]
            ax.imshow(to_display(img, lo, hi), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[k], fontsize=12)
        axes[r, 0].set_ylabel("%s\n(CNN %+.2f dB vs bicubic)" % (labels[r], gain[i]), fontsize=10)
    fig.suptitle("Real-reference test: %s (%s). %d m x %d m shown."
                 % (name, DATASET_NOTES.get(name, ""), int(c * 2.5), int(c * 2.5)), fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    ap.add_argument("--model", default=CHECKPOINT_PATH)
    args = ap.parse_args()

    try:
        import opensr_test
    except ImportError:
        raise SystemExit(
            "The benchmark package 'opensr-test' is not installed in this Python (%s).\n"
            "Run this script with the separate Python made for it, for example:\n"
            "    ~/srm_py311/bin/python step10_real_reference_test.py" % sys.version.split()[0])

    from srm_model import pick_device, predict
    device = pick_device()
    model, ckpt = load_model(args.model, device)
    print("Model: %s  (%d blocks, %d feature maps, epoch %s) | device %s"
          % (os.path.basename(args.model), ckpt["n_blocks"], ckpt["n_features"],
             ckpt.get("epoch", "?"), device))
    print("Each dataset is downloaded the first time (can take a few minutes).\n")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows, table, control = [], [], []
    for name in args.datasets:
        print("=== %s (%s) ===" % (name, DATASET_NOTES.get(name, "")))
        try:
            ds = opensr_test.load(name)
            lr, hr, info = prepare(ds["L2A"], ds["HRharm"])
        except Exception as e:
            print("  could not load this dataset: %s: %s\n" % (type(e).__name__, e))
            continue
        print("  " + info)
        print("  using %d images, 10 m size %dx%d, 2.5 m size %dx%d, values %.3f to %.3f"
              % (len(lr), lr.shape[1], lr.shape[2], hr.shape[1], hr.shape[2],
                 float(lr.min()), float(lr.max())))

        hr_small = shrink(hr)
        ok, best, text = band_check(lr, hr_small)
        print("  band check: %s  (%s)" % ("OK" if ok else "WARNING, bands may be mixed up", text))
        if not ok:
            print("  best-matching order would be %s instead of [0, 1, 2, 3]. "
                  "Send this output to Claude before trusting the numbers." % best)
        # How well does the 2.5 m image, shrunk to 10 m, agree with Sentinel-2 itself?
        agree = float(np.mean(all_metrics(hr_small, lr)["psnr"]))
        print("  agreement between the two sensors at 10 m: %.2f dB "
              "(the two images are not identical even before any sharpening)" % agree)

        bic = bicubic_upsample(lr)
        cnn = predict(model, lr, device, batch_size=2)
        mb = all_metrics(bic, hr)
        mc = all_metrics(cnn, hr)
        gain = mc["psnr"] - mb["psnr"]
        wins = 100.0 * float(np.mean(gain > 0))
        ob, oc = opensr_scores(lr, bic, cnn, hr)

        # CONTROL: the same places, but at the scale the network was trained on.
        # Shrink the real 10 m Sentinel-2 image to 40 m and rebuild the 10 m image.
        # If the CNN gains here, the place (USA/Spain) and the single date are not
        # the problem; the loss happens at the real 10 m -> 2.5 m step.
        h4 = lr.shape[1] - lr.shape[1] % SCALE
        w4 = lr.shape[2] - lr.shape[2] % SCALE
        lr10 = np.ascontiguousarray(lr[:, :h4, :w4])
        lr40 = shrink(lr10)
        c_bic = all_metrics(bicubic_upsample(lr40), lr10)["psnr"]
        c_cnn = all_metrics(predict(model, lr40, device, batch_size=8), lr10)["psnr"]
        c_gain = c_cnn - c_bic
        control.append((name, len(lr), float(c_bic.mean()), float(c_cnn.mean()),
                        float(c_gain.mean()), 100.0 * float(np.mean(c_gain > 0))))

        row = [name, len(lr), agree,
               float(mb["psnr"].mean()), float(mc["psnr"].mean()), float(gain.mean()), wins,
               float(mb["ssim"].mean()), float(mc["ssim"].mean()),
               float(mb["sam"].mean()), float(mc["sam"].mean())]
        for k in ("im_percent", "ha_percent", "om_percent"):
            row.append("" if ob is None or k not in ob else ob[k])
            row.append("" if oc is None or k not in oc else oc[k])
        row += [control[-1][2], control[-1][3], control[-1][4]]
        rows.append(row)
        table.append((name, len(lr), mb, mc, gain, wins, ob, oc))

        out = os.path.join(RESULTS_DIR, "10_real_reference_%s.png" % name)
        try:
            save_examples(name, lr, bic, cnn, hr, gain, out)
            print("  saved " + out)
        except Exception as e:
            print("  (picture not saved: %s: %s)" % (type(e).__name__, e))
        print("")

    if not table:
        raise SystemExit("No dataset could be loaded. Send the messages above to Claude.")

    print("REAL-REFERENCE TEST (real Sentinel-2 10 m -> 2.5 m, scored against real 2.5 m images)")
    print("%-12s %4s | %8s %8s %7s %6s | %7s %7s | %7s %7s"
          % ("dataset", "n", "bicubic", "CNN", "gain", "wins", "SSIM b", "SSIM c", "SAM b", "SAM c"))
    for name, n, mb, mc, gain, wins, ob, oc in table:
        print("%-12s %4d | %8.2f %8.2f %+7.3f %5.0f%% | %7.4f %7.4f | %7.3f %7.3f"
              % (name, n, mb["psnr"].mean(), mc["psnr"].mean(), gain.mean(), wins,
                 mb["ssim"].mean(), mc["ssim"].mean(), mb["sam"].mean(), mc["sam"].mean()))
    print("PSNR in dB. 'wins' = share of images where the CNN is closer to the real image than bicubic.")

    print("\nCONTROL (same places, 40 m -> 10 m: the scale the network was trained on)")
    print("%-12s %4s | %8s %8s %7s %6s" % ("dataset", "n", "bicubic", "CNN", "gain", "wins"))
    for name, n, b, c, g, w in control:
        print("%-12s %4d | %8.2f %8.2f %+7.3f %5.0f%%" % (name, n, b, c, g, w))
    print("For comparison, on our own Indian test set the gain at this scale is +0.88 dB.")

    if any(t[6] is not None for t in table):
        print("\nBENCHMARK'S OWN SCORES (share of the changed detail, 0 to 1)")
        print("%-12s | %-21s | %-21s | %-21s"
              % ("dataset", "improvement  bic / CNN", "hallucination bic / CNN", "omission   bic / CNN"))
        for name, n, mb, mc, gain, wins, ob, oc in table:
            if ob is None:
                print("%-12s | not available" % name)
                continue

            def pair(k):
                if k not in ob or k not in oc:
                    return "%-21s" % "n/a"
                return "%8.3f / %-10.3f" % (ob[k], oc[k])
            print("%-12s | %s | %s | %s" % (name, pair("im_percent"), pair("ha_percent"), pair("om_percent")))
        print("improvement = real detail added (higher is better). hallucination = detail that is "
              "not in the real image. omission = real detail that is still missing.")

        print("\nCONSISTENCY WITH THE SENTINEL-2 INPUT (benchmark tool; lower = more faithful to the input)")
        print("%-12s | %-23s | %-23s | %-23s"
              % ("dataset", "reflectance  bic / CNN", "spectral (deg) bic / CNN", "position (px) bic / CNN"))
        for name, n, mb, mc, gain, wins, ob, oc in table:
            if ob is None:
                print("%-12s | not available" % name)
                continue

            def pair2(k):
                if k not in ob or k not in oc:
                    return "%-23s" % "n/a"
                return "%9.4f / %-11.4f" % (ob[k], oc[k])
            print("%-12s | %s | %s | %s" % (name, pair2("reflectance"), pair2("spectral"), pair2("spatial")))
        print("reflectance = brightness difference, spectral = colour angle, position = shift, all "
              "measured between the sharpened image and the original Sentinel-2 image.")

    header = ["dataset", "n_images", "sensor_agreement_psnr",
              "psnr_bicubic", "psnr_cnn", "psnr_gain", "cnn_wins_percent",
              "ssim_bicubic", "ssim_cnn", "sam_bicubic", "sam_cnn",
              "improvement_bicubic", "improvement_cnn",
              "hallucination_bicubic", "hallucination_cnn",
              "omission_bicubic", "omission_cnn",
              "control_40to10_psnr_bicubic", "control_40to10_psnr_cnn", "control_40to10_gain"]
    tag = "" if os.path.abspath(args.model) == os.path.abspath(CHECKPOINT_PATH) else \
          "_" + os.path.splitext(os.path.basename(args.model))[0]
    out_csv = os.path.join(RESULTS_DIR, "real_reference_test%s.csv" % tag)
    save_csv(out_csv, header, rows)
    print("\nSaved: " + out_csv)
    print("Dataset %s results folder. Nothing was trained or changed." % DATASET)


if __name__ == "__main__":
    main()
