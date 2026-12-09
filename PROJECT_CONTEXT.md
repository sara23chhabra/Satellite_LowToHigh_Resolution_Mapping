# Sentinel-2 Super-Resolution Project: full context for a new teammate or AI assistant

Last updated: 6 December 2026 (9 December: GAN stage finished on Kaggle. It is sharper but less accurate and adds artefacts, so it is NOT adopted. The product model stays `srm_cnn_realpairs.pt`. Paper updated). This file is self-contained. Give it to any AI assistant
(or person) joining the project so they know what exists, what was decided, and what is left.

---

## 1. The project in one paragraph

A college deep-learning project (course: ANN/DL). We train a small residual CNN to make
Sentinel-2 satellite images 4x sharper. There is no sharper satellite to learn from, so we
build our own training pairs: take a real 10 m image, average it down to 40 m, and train the
network to rebuild the 10 m original. The trained network is then applied to real 10 m images
to produce output on a 2.5 m grid. That last step is a demo only: it rests on a
"scale-invariance" assumption and cannot be scored, because no 2.5 m reference exists.

## 2. Status snapshot

| Part | Status |
|---|---|
| Data download, first dataset "v1" (8 regions) | Done |
| Patch generation with leak-free split (v1) | Done: 990 train / 198 val / 198 test |
| Bicubic baseline | Done: 37.45 dB PSNR on test |
| CNN trained (100 epochs) and evaluated | Done: 37.90 dB PSNR on test, +0.45 dB over bicubic |
| 10 m -> 2.5 m demo figures | Done (static PNGs) |
| Data-amount test | Done on v1 and v2: more patches barely help (v2: +0.02 dB for 4x the data) |
| IEEE-style paper (.docx, 8 pages) | Rewritten 8-9 Dec with dataset v2, the four limit tests, the real-reference test, the real-pairs fine-tuning and the GAN result. Author block and reference check still open |
| Second dataset "v2" (26 regions, UTM projection) | Done: 2,170 train / 420 val / 419 test |
| Small CNN trained and evaluated on v2 | Done: 39.05 dB PSNR on test, +0.80 dB over bicubic (38.25 dB) |
| Model-size test (v2) | Done: a 3.4M-parameter model gains about +0.1 dB more than the 0.93M one |
| Specialist-per-land-type test (v2) | Done: no benefit (+0.02 dB, within noise). Idea dropped |
| Unseen-region test (v2) | Done: a model that never saw 5 regions keeps 91% of the gain there (+0.70 vs +0.76 dB) |
| **Final bigger model** (16 blocks, 96 features, 3.41M parameters) | Done: **39.13 dB PSNR on test, +0.88 dB over bicubic**. This is now `models_v2/srm_cnn_best.pt` |
| Code on GitHub | Done: `github.com/sara23chhabra/Satellite_LowToHigh_Resolution_Mapping`, branch `main`. Data is NOT in git |
| **Real-reference test of the 10 m -> 2.5 m step** | Done: against real 2.5 m images the CNN is about level with bicubic (-0.05 to +0.15 dB). The 40 m -> 10 m gain does NOT carry over |
| **Stage 2: fine-tune on real pairs** (Colab, SEN2NAIPv2) | Done: +0.65 dB over bicubic on held-out real 2.5 m validation images (the Mac model was +0.03 there). Model `models_v2/srm_cnn_realpairs.pt`. On the independent benchmark: +0.33 to +0.78 dB over bicubic on all four sets (the Mac model was -0.05 to +0.15) |
| **Stage 3: GAN on top of the fine-tuned CNN** (Kaggle) | Done, negative result: full GAN is 0.48 dB WORSE than bicubic on validation, with line/hatch artefacts. Not adopted. The independent benchmark confirms it: -0.37 to -0.65 dB against bicubic, false detail doubled |
| Single-date target test | Not started |
| Interactive demo app | Not started |
| Uncertainty map, several dates as input, georeferenced output, downstream task | Not started |

## 3. Environment

- macOS, Apple-silicon MacBook. PyTorch uses the Mac GPU (`mps`). About 9 s per epoch on v1.
- Python 3.9.6 (the system Python). All code must stay Python 3.9 compatible:
  no `match`, no `X | Y` type unions, no newer-only syntax.
- Libraries in use: `numpy`, `opencv-python`, `rasterio`, `matplotlib`, `torch`,
  `earthengine-api` (download only).
- Scripts are run from Terminal: `cd ~/Documents/Sara/College/SRM` then `python3 <script>.py`.
- The project owner is a beginner with the jargon. Explain in plain words, give exact commands.

## 4. Folder layout

On Sara's Mac everything is under `~/Documents/Sara/College/SRM/`. `PROJECT_DIR` in
`srm_common.py` is now "the folder this file sits in", so a teammate does not edit anything:
the data, model and result folders just have to sit next to the scripts.

```
SRM/
  *.py                     all scripts (listed below)
  data/raw_tiles/          v1: 8 GeoTIFF tiles (4 bands, 10 m)
  data/patches/            v1: hr_*.npy, lr_*.npy, regions_*.npy
  data/figures/            v1 slide figures 1-4
  models/srm_cnn_best.pt   v1 trained model
  results/                 v1 results: CSVs and figures 5-8
  data/raw_tiles_v2/       v2: 26 GeoTIFF tiles (4 bands, 10 m, UTM)
  data/patches_v2/, models_v2/, results_v2/     created by the scripts for v2
```

**Dataset switch.** `srm_common.py` has one line, `DATASET = "v1"` or `"v2"`. It decides
which of the folders above every script reads and writes. It is currently set to `"v2"`, which is now the main dataset.
Set it to `"v1"` only to reproduce the first results.

## 5. Scripts

| File | What it does | Run it? |
|---|---|---|
| `srm_common.py` | Paths, `DATASET` switch, `load_split`, bicubic baseline, metrics (PSNR, SSIM, SAM), display helpers | No, imported |
| `srm_model.py` | The network `SRMNet`, `pick_device`, `predict`, `load_trained_model` | No, imported |
| `download_sentinel2_gee.py` | v1 download, 6 regions, EPSG:4326 (two more regions came from an earlier version of this script that we no longer have) | Done |
| `download_sentinel2_gee_v2.py` | v2 download, 26 regions, native UTM projection, Drive folder `SRM_Sentinel2_v2` | To re-run |
| `generate_patches.py` | Original patch maker. Superseded: random split, leaked pixels | Do not use |
| `generate_patches_v2.py` | Made the current v1 patches. Hard-coded v1 paths. Stride 64 (9 patches per block) | Done |
| `make_patches.py` | Same method, follows the `DATASET` switch. Stride 128 (4 patches per block, no overlap) | For v2 |
| `check_tiles.py` | Collage of all tiles in the selected dataset, with size and percent empty | For v2 |
| `make_slide_figures_v2.py` | Slide figures 1-4 for v1 (hard-coded v1 paths) | Done |
| `step2_baseline.py` | Bicubic metrics on the test set, per region | Yes |
| `step3_train.py` | Trains the CNN. Flags: `--quick` (2-epoch test), `--epochs N`, `--blocks N`, `--features N` | Yes |
| `step4_evaluate.py` | Test-set table (bicubic vs CNN), gain chart, example figures | Yes |
| `step5_demo.py` | Applies the model to native 10 m crops, saves native / bicubic / CNN figures | Yes |
| `step6_data_test.py` | Trains on 25%, 50%, 100% of the data with equal steps | Done on v1 and v2 |
| `step7_model_test.py` | Trains 3 model sizes with equal steps | Done on v2 |
| `step8_specialist_test.py` | Fine-tunes a copy of the model on one land type at a time, compares with the general model | Done on v2 |
| `step10_real_reference_test.py` | Scores bicubic and the CNN at 10 m -> 2.5 m against real 2.5 m images from the OpenSR-test benchmark. Needs Python 3.10+: run with `~/srm_py311/bin/python` | Done |
| `step9_unseen_test.py` | Locks away 5 whole regions, trains on the other 21, compares 'seen' vs 'unseen' models on the locked regions. Saves `srm_cnn_unseen.pt` | Done on v2 |

Naming trap: the "_v2" in `generate_patches_v2.py` and `make_slide_figures_v2.py` means
"second version of the script". It does NOT mean "dataset v2".

### Interfaces an assistant will need

```python
# srm_common.py
load_split("train"|"val"|"test") -> (lr, hr, regions)
    # lr (N,32,32,4) float32 0-1; hr (N,128,128,4) float32 0-1; regions (N,) str
bicubic_upsample(lr) -> (N,128,128,4)          # cv2.INTER_CUBIC, clipped to 0-1
psnr(pred, target), ssim(pred, target), sam(pred, target) -> one value PER PATCH (array of N)
all_metrics(pred, target) -> {"psnr": ..., "ssim": ..., "sam": ...}
stretch_limits(img4) -> (lo, hi)               # 2nd/98th percentile of the RGB bands
to_display(img4, lo, hi) -> RGB image in 0-1   # for showing a 4-band image
RAW_TILES_DIR, PATCHES_DIR, MODELS_DIR, RESULTS_DIR, CHECKPOINT_PATH, RGB_IDX=[2,1,0]

# srm_model.py
SRMNet(n_bands=4, n_features=64, n_blocks=8)   # input (N,4,H,W) -> output (N,4,4H,4W)
pick_device() -> torch.device                  # mps, else cuda, else cpu
predict(model, lr_numpy_NHWC, device, batch_size=16) -> numpy (N,4H,4W,4), clipped 0-1
load_trained_model(CHECKPOINT_PATH, device) -> (model, ckpt)
    # ckpt keys: "model", "epoch", "val_l1", "val_psnr", "n_features", "n_blocks"
```

Reading a raw tile (as done in `step5_demo.py`): `rasterio.open(path).read()` gives
`(4, H, W)`; divide by 10000, clip to 0-1, transpose to `(H, W, 4)`. Empty pixels are 0 in
all four bands.

## 6. Data facts

- Source: Sentinel-2 Level-2A surface reflectance, `COPERNICUS/S2_SR_HARMONIZED`, via Google
  Earth Engine. Project id `lowtohighsatelliteimage`.
- Bands, in this order in every array: index 0 = B2 blue, 1 = B3 green, 2 = B4 red,
  3 = B8 near-infrared. These are the four bands that are natively 10 m.
- Dates 1 Jan to 31 Mar 2026 (dry season), scenes under 20% cloud, pixels masked with the
  SCL band (kept classes 4, 5, 6, 7), then a per-pixel **median** over all dates.
- Values divided by 10000 and clipped to 0-1. No per-band standardization, so band ratios
  are preserved.
- v1 regions: Bengaluru, Delhi, Mumbai (urban); Mandya (farmland); "Punjab farmland"
  (actually mostly the city of Ludhiana); Jaisalmer (desert); Corbett (forest); Chilika (water).
- v2 regions (26): 8 urban, 5 farmland, 3 desert, 5 forest, 5 water. All 26 tiles were
  checked by eye with `check_tiles.py` and kept. Two forest labels are loose: `melghat_forest`
  is brown leaf-off dry forest, and `nagarhole_forest` is a patchy dry mix with a reservoir.
  v2 patches do not overlap (stride 128, 4 per block).

### Split method (important, do not change casually)

Each tile is cut into non-overlapping 256x256 blocks. Whole blocks are assigned at random
(seed 42) to train / val / test in about 70 / 15 / 15. 128x128 patches are cut only inside
a block, so no pixel is shared between sets. Patches with more than 1% empty pixels are
dropped. The low-res patch is the 4x4 **area average** (`cv2.INTER_AREA`) of the high-res
patch. Every region appears in every set.

v1 counts (train / val / test): Bengaluru 72/18/18, Chilika 144/36/36, Corbett 144/36/36,
Delhi 108/18/18, Jaisalmer 108/18/18, Mandya 198/36/36, Mumbai 108/18/18, Punjab 108/18/18.
Total 990 / 198 / 198.

## 7. Model and training

```
input 4 bands, 32x32
 -> conv 3x3 (4 -> 64)
 -> 8 residual blocks [conv 3x3, ReLU, conv 3x3, + skip]   (64 -> 64)
 -> conv 3x3 (64 -> 64), + long skip from the first conv
 -> conv 3x3 (64 -> 256), PixelShuffle(2), ReLU            (64x64)
 -> conv 3x3 (64 -> 256), PixelShuffle(2), ReLU            (128x128)
 -> conv 3x3 (64 -> 4)
 -> + bicubic upsample of the input
output 4 bands, 128x128
```

- Every convolution: 3x3, stride 1, padding 1. No pooling. No batch normalization.
- 927,876 parameters. The last conv starts at zero, so the untrained network equals bicubic.
- The FINAL model is the same design with 16 residual blocks and 96 feature maps
  (3.41 million parameters). The diagram above shows the small one (8 blocks, 64 maps).
- Fully convolutional: works on any input size.
- Training: L1 loss, Adam, learning rate 2e-4 decayed to 1e-6 with cosine annealing,
  batch 16, 100 epochs, seed 42. Augmentation: random 90-degree rotation and horizontal
  flip, applied per batch, same transform for input and target. Best validation L1 is kept.

## 8. Results so far (dataset v1)

Training: validation PSNR went from 37.83 dB (bicubic) to 38.25 dB; best epoch 79; no
overfitting; the curve flattened as the learning rate decayed.

Test set, 198 patches:

| Region | PSNR bicubic | PSNR CNN | Gain | SSIM bic. | SSIM CNN | SAM bic. | SAM CNN |
|---|---|---|---|---|---|---|---|
| bengaluru_urban | 30.99 | 31.42 | +0.43 | 0.7000 | 0.7325 | 4.159 | 3.901 |
| chilika_water | 51.71 | 52.09 | +0.39 | 0.9881 | 0.9906 | 1.222 | 1.163 |
| corbett_forest | 35.77 | 36.26 | +0.50 | 0.8855 | 0.8999 | 2.134 | 1.914 |
| delhi_urban | 31.88 | 32.24 | +0.36 | 0.7303 | 0.7584 | 4.624 | 4.397 |
| jaisalmer_desert | 35.67 | 36.08 | +0.41 | 0.8408 | 0.8567 | 1.511 | 1.453 |
| mandya_farmland | 36.02 | 36.59 | +0.57 | 0.8889 | 0.9034 | 2.832 | 2.542 |
| mumbai_coastal | 32.18 | 32.58 | +0.39 | 0.7483 | 0.7768 | 4.168 | 3.891 |
| punjab_farmland | 34.29 | 34.69 | +0.40 | 0.7892 | 0.8073 | 3.389 | 3.110 |
| **ALL** | **37.45** | **37.90** | **+0.45** | **0.8485** | **0.8654** | **2.748** | **2.544** |

PSNR in dB (higher is better), SSIM 0-1 (higher is better), SAM in degrees (lower is
better). The CNN beats bicubic on 98% of test patches.

Data-amount test (`step6_data_test.py`, 2,500 steps per run, validation gain over bicubic):
25% of data +0.329 dB, 50% +0.346 dB, 100% +0.361 dB. Conclusion: the number of patches is
not the main limit.

Visual findings: the CNN output is slightly sharper than bicubic. Errors concentrate at
edges and in urban texture. In the 2.5 m demo the edges are somewhat crisper and no new
building-scale structure appears.

## 8b. Results on dataset v2 (26 regions, UTM), now the main results

### Final model (16 blocks, 96 feature maps): the headline numbers

Same training settings, 100 epochs. Validation PSNR 38.47 dB (bicubic) -> 39.30 dB, best
epoch 73. Validation stopped improving around epoch 57 while training loss kept creeping
down: the model has reached its limit, with no harmful overfitting.

Test set, 419 patches:

| | PSNR (dB) | SSIM | SAM (deg) |
|---|---|---|---|
| Bicubic | 38.25 | 0.8708 | 2.304 |
| Small CNN (0.93M) | 39.05 | 0.8884 | 2.051 |
| **Final CNN (3.41M)** | **39.13** | **0.8900** | **2.027** |
| Final vs bicubic | +0.88 | +0.0192 | -0.277 |

The final CNN beats bicubic on 100% of test patches. +0.88 dB is about 18% less squared
error than bicubic. The bigger model adds only +0.08 dB over the small one for 3.7x the
parameters, which confirms the model-size test: size is not the main limit.

Average PSNR gain by land type, final model (plain average of the per-region gains):

| Land type | Regions | Average gain | Range |
|---|---|---|---|
| Water | 5 | +1.33 dB | +0.26 (Chilika) to +2.28 (Sundarbans) |
| Farmland | 5 | +1.33 dB | +0.76 (Mandya) to +2.13 (Punjab) |
| Desert | 3 | +0.73 dB | +0.61 to +0.81 |
| Forest | 5 | +0.58 dB | +0.43 to +0.90 |
| Urban | 8 | +0.45 dB | +0.28 (Chennai) to +0.76 (Ahmedabad) |

Full 26-row table: `results_v2/test_results.csv`. Figures in `results_v2/` (training curve,
gain chart, examples, 26 demo images) are now from the final model. The small model's
files are kept as `models_v2/srm_cnn_small.pt` and `results_v2_small/`.

### Small model (8 blocks, 64 feature maps): earlier results

The model-size, specialist and unseen-region tests below all used this small model.

Same model and training settings as v1. About 25 s per epoch, 100 epochs.
Training: validation PSNR 38.47 dB (bicubic) -> 39.22 dB, best epoch 97, no overfitting.

Test set, 419 patches:

| | PSNR (dB) | SSIM | SAM (deg) |
|---|---|---|---|
| Bicubic | 38.25 | 0.8708 | 2.304 |
| CNN | 39.05 | 0.8884 | 2.051 |
| Change | +0.80 | +0.0176 | -0.253 |

The CNN beats bicubic on 100% of test patches. The full 26-row table is in
`results_v2/test_results.csv`.

Average PSNR gain by land type (plain average of the per-region gains):

| Land type | Regions | Average gain | Range |
|---|---|---|---|
| Water | 5 | +1.22 dB | +0.22 (Chilika) to +2.09 (Sundarbans) |
| Farmland | 5 | +1.17 dB | +0.69 (Mandya) to +1.87 (Punjab) |
| Desert | 3 | +0.66 dB | +0.55 to +0.74 |
| Forest | 5 | +0.52 dB | +0.36 to +0.82 |
| Urban | 8 | +0.43 dB | +0.32 (Bengaluru) to +0.71 (Ahmedabad) |

Reading: the gain is largest where the scene has long, regular, high-contrast edges (field
boundaries, shorelines, tidal channels) and smallest in dense cities.

Why v2 (+0.80 dB) is better than v1 (+0.45 dB) is NOT settled. Much of the rise comes from
the new regions being ones the CNN handles well. On the six regions whose box is unchanged
(Delhi, Mumbai, Jaisalmer, Chilika, Corbett, Ludhiana) the average gain went from +0.41 to
+0.51 dB, but those test sets are small (8 to 16 patches) and not the same patches, so this
does not prove the UTM projection helped. Small tiles have only 8 test patches: their
individual numbers are noisy.

### Model-size test (`step7_model_test.py`, v2, 2,500 steps each, validation)

| Model | Blocks | Features | Parameters | Gain over bicubic | Minutes |
|---|---|---|---|---|---|
| small (current) | 8 | 64 | 0.93M | +0.552 dB | 6.8 |
| deeper | 16 | 64 | 1.52M | +0.584 dB | 8.8 |
| deep+wide | 16 | 96 | 3.41M | +0.647 dB | 22.9 |

A bigger model helps a little (about +0.1 dB) at over 3x the training time. It was still
improving at the end of the test. Decision: train deep+wide once as the final model.

### Data-amount test (`step6_data_test.py`, v2, 2,500 steps each, validation)

| Data used | Patches | Val PSNR | Gain over bicubic |
|---|---|---|---|
| 25% | 543 | 39.01 dB | +0.535 dB |
| 50% | 1,085 | 39.02 dB | +0.553 dB |
| 100% | 2,170 | 39.02 dB | +0.552 dB |

Four times the data adds +0.02 dB, within noise (one run per setting). Same conclusion as
on v1: the number of patches is not the limit. Figure: `results_v2/8_data_test.png`.

### Specialist test (`step8_specialist_test.py`, v2, validation)

A copy of the general model was trained further (800 steps, learning rate 5e-5) on one land
type only, then compared with the general model on that type's validation patches.

| Land type | Train patches | General | Specialist | Difference |
|---|---|---|---|---|
| urban | 559 | 31.87 dB | 31.87 dB | +0.001 |
| farmland | 456 | 37.85 dB | 37.88 dB | +0.026 |
| desert | 208 | 38.81 dB | 38.83 dB | +0.019 |
| forest | 469 | 40.35 dB | 40.39 dB | +0.035 |
| water | 478 | 47.75 dB | 47.78 dB | +0.030 |

Average +0.022 dB, within noise. Conclusion: one general model is enough. "Classify the
land type first, then use a specialist" is not worth building. Good negative result for the paper.

### Unseen-region test (`step9_unseen_test.py`, v2, test patches)

Five whole regions, one per land type, were removed from training (488 patches). A new model
of the same size was trained on the other 21 regions (1,682 patches) for the same 13,600
steps. Both models were scored on the test patches of the five locked regions. 'Seen' is the
normal model (trained on all 26 regions), 'unseen' never saw these places.

| Region | Patches | Bicubic | Seen | Unseen | Gain seen | Gain unseen |
|---|---|---|---|---|---|---|
| hyderabad_urban | 20 | 32.65 | 33.08 | 33.07 | +0.42 | +0.41 |
| haryana_farmland | 16 | 36.58 | 38.17 | 37.95 | +1.60 | +1.37 |
| bikaner_desert | 16 | 40.59 | 41.29 | 41.22 | +0.70 | +0.63 |
| kanha_forest | 20 | 39.22 | 39.64 | 39.63 | +0.41 | +0.41 |
| pulicat_water | 20 | 54.11 | 54.96 | 54.91 | +0.84 | +0.79 |
| **All five** | **92** | **40.81** | **41.57** | **41.51** | **+0.76** | **+0.70** |

PSNR in dB. SSIM: bicubic 0.8981, seen 0.9126, unseen 0.9118. SAM: bicubic 1.729, seen 1.554,
unseen 1.566 degrees.

Reading: the model keeps 91% of its gain on places it never trained on. It has learned
general sharpening, not the look of particular places. Only farmland loses a visible amount
(0.23 dB), probably because field patterns differ from state to state. This answers caveat 7.

Limits of this test: one training run (no repeat with another seed), 92 patches, and the
unseen regions are still in India, in the same season, from the same sensor. It does not
show the model works on other countries or seasons. The validation PSNR printed during this
run (38.60 dB) is on a smaller validation set and must not be compared with 39.22 dB.

### Real-reference test (`step10_real_reference_test.py`): the 10 m -> 2.5 m step, scored

Data: the free OpenSR-test benchmark (Aybar et al., IEEE GRSL 2024, `pip install opensr-test`).
Real single-date Sentinel-2 L2A patches at 10 m, paired with real 2.5 m images of the same
ground, already colour-matched to Sentinel-2 (`HRharm`). Final model, no retraining.

| Dataset | Images | Bicubic | CNN | Gain | CNN wins | SSIM bic / CNN | SAM bic / CNN |
|---|---|---|---|---|---|---|---|
| naip (USA, aerial) | 62 | 36.56 | 36.72 | +0.154 | 84% | 0.8955 / 0.8994 | 1.737 / 1.724 |
| spain_crops (aerial) | 28 | 32.83 | 32.80 | -0.025 | 50% | 0.8319 / 0.8334 | 2.262 / 2.278 |
| spain_urban (aerial) | 20 | 29.27 | 29.21 | -0.052 | 50% | 0.7133 / 0.7166 | 4.041 / 4.087 |
| spot (SPOT satellite) | 9 | 33.11 | 33.12 | +0.009 | 44% | 0.8275 / 0.8312 | 1.894 / 2.102 |

PSNR in dB against the real 2.5 m image. Agreement between the two sensors at 10 m (the
2.5 m image averaged down, compared with Sentinel-2): naip 40.38, spain_crops 35.97,
spain_urban 32.32, spot 35.91 dB.

Reading: at the real 10 m -> 2.5 m step the CNN is about level with bicubic. The +0.88 dB
measured at 40 m -> 10 m does not carry over. SSIM is slightly higher everywhere (+0.002 to
+0.004); PSNR and SAM are mixed. The only clear gain is on naip, where the two sensors agree
best. This matches published findings that models trained on blurred copies lose their gain
on real cross-sensor pairs. It is a measured answer to the "scale-invariance" assumption.

Caveats: the reference comes from another sensor and date, so sensor mismatch is a large
part of every error and hides small sharpening gains. The test images are single-date,
from the USA and Spain, while the model was trained on median composites of India. Likely
cause, untested: a real 10 m pixel is blurrier than our "plain 4x4 average" training input,
so the network was trained to undo a milder blur than the real one.

**Control (same benchmark images, 40 m -> 10 m, the scale the network was trained on):**

| Dataset | Bicubic | CNN | Gain | CNN wins |
|---|---|---|---|---|
| naip | 38.68 | 39.43 | +0.745 | 98% |
| spain_crops | 37.35 | 38.50 | +1.148 | 100% |
| spain_urban | 32.83 | 33.49 | +0.656 | 100% |
| spot | 35.70 | 36.14 | +0.434 | 100% |

The network works as well on single-date images of the USA and Spain as on India (+0.88 dB)
when the task is the one it was trained on. So training on Indian land and on median
composites is NOT why the gain vanishes at 2.5 m. The loss comes from the real
10 m -> 2.5 m step itself (different scale, different sensor).

**Benchmark's own scores** (share of the changed detail; bicubic / CNN):

| Dataset | Improvement | Hallucination | Omission |
|---|---|---|---|
| naip | 0.040 / 0.078 | 0.037 / 0.060 | 0.922 / 0.862 |
| spain_crops | 0.076 / 0.119 | 0.064 / 0.088 | 0.860 / 0.793 |
| spain_urban | 0.079 / 0.125 | 0.065 / 0.084 | 0.857 / 0.791 |
| spot | 0.038 / 0.073 | 0.034 / 0.059 | 0.928 / 0.868 |

Improvement = real detail added, hallucination = detail not in the real image, omission =
real detail still missing. The CNN adds roughly twice as much real detail as false detail
relative to bicubic, and its improvement share is above its hallucination share on all four
sets, but 79 to 87% of the real fine detail is still missing. Bicubic's own non-zero
improvement and hallucination values are the noise floor of the measure.

### What limits the model: summary of the tests

- More patches: almost no gain (data test on v1 and on v2).
- Specialists per land type: no gain.
- Bigger model: about +0.1 dB.
- Seeing the test regions during training: worth only about 0.06 dB (unseen-region test).
- Single-date targets instead of median composites: not tested.
- Honest reading: the small model is close to what this data allows. Cities stay hard
  because their detail is smaller than a pixel and is lost in the low-res input.

## 9. Decisions and why

- **Synthetic pairs (40 m -> 10 m).** No free 2.5 m ground truth exists.
- **Area averaging for the low-res image**, not bicubic shrinking. A coarser sensor pixel
  collects light from a larger area.
- **Spatial block split**, not a random patch split. Random splitting leaked overlapping
  pixels into the test set.
- **Block split instead of holding out whole regions** (v1). With one desert, one forest and
  one water region, holding one out would remove that land type from training.
- **CNN before GAN.** A CNN is stable and measurable. A GAN can invent detail.
- **Residual learning on top of bicubic.** The network only learns what bicubic misses.
- **No batch norm, no colour augmentation.** Both can disturb band ratios.
- **L1 loss.** Less blurry than squared error.
- **Three metrics.** PSNR for pixel accuracy, SSIM for structure, SAM for spectral fidelity.

## 10. Known issues and caveats

1. **v1 tiles were exported in EPSG:4326 (latitude/longitude).** This stretches each image
   east-west and repeats some pixel columns. v2 exports in native UTM to avoid it. The draft
   paper and the project doc describe this as "slight smoothing", which is probably wrong
   and must be corrected.
2. **Median compositing may wash out thin features** such as roads. Untested. The
   single-date test is meant to check it.
3. The first v2 export failed for lack of Google Drive space (about 560 MB needed). Fixed
   and re-run successfully on 5 December.
4. **Bengaluru and Mandya (v1)** came from an earlier script version. Their exact boxes and
   settings are unconfirmed. In v2 their boxes are approximations.
5. **"Punjab farmland" (v1) is mostly city.** Relabelled "Farm/urban" in the paper. In v2
   that box is called `ludhiana_urban` and a new rural box is `punjab_farmland`.
6. **Metric scale.** PSNR and SSIM use a 0-1 range while most reflectance is below 0.3, so
   absolute values look high. Compare the gain over bicubic.
7. **Test blocks neighbour training blocks.** The split prevents pixel leakage. It does not
   test unseen geography. The unseen-region test (section 8b) covers this separately: 91% of
   the gain survives on five regions never used in training.
8. **The 20 references in the paper were written from memory** and have not been checked.
9. **The gain is modest** (+0.88 dB on v2 with the final model, about 18% less squared error than bicubic).
   Data amount and specialisation are ruled out as causes; model size explains about
   0.1 dB. Smooth median targets are an untested possible cause.
10. v1 and v2 results will not be directly comparable. Different tiles give a different
    bicubic baseline. Always compare against the baseline of the same dataset.

## 11. What we may and may not claim

- Yes: "The CNN beats bicubic at 40 m -> 10 m by X dB on held-out patches."
- Careful: "Applied to 10 m data, the output on a 2.5 m grid looks slightly sharper than
  bicubic" is true by eye, but against real 2.5 m images it is NOT measurably more accurate
  than bicubic. Say both.
- Yes: "On five Indian regions never used in training, the CNN keeps about 91% of its gain."
- No: "The output has true 2.5 m resolution." There is no ground truth.
- No: "The model works anywhere in the world / in any season." Not tested.

## 11b. New direction (7 December): aim the project at SIH26142

The project matches Smart India Hackathon 2026 problem statement SIH26142, "Deep Learning
Based Super Resolution Mapping (SRM) from Medium Resolution Satellite Imageries" (NTRO,
Software, Space Technology). In short it asks for: 10 m Sentinel-2 in, output finer than 4 m;
a model of the team's choice trained on PAIRED medium/high-resolution images; geospatial and
spectral consistency; pre-processing; accuracy assessment; validation against
high-resolution references; support for crop monitoring, urban analysis, disaster
assessment; and clear handling of uncertainty and error, because some detail is inferred.

Scorecard today: done = Sentinel-2 input and 2.5 m grid output, pre-processing, spectral
consistency (SAM), accuracy assessment, validation against high-resolution references
(step 10). Missing = training on real pairs, uncertainty reporting, georeferenced output
files, a downstream application.

Sara has said time is not the constraint and wants the project made strong. Heavy training
goes on Google Colab (her Mac is an M3 with 8 GB memory). Agreed order:

1. Diagnosis: DONE (real-reference test and control, section 8b).
2. Fine-tune the CNN on real pairs. Dataset chosen: SEN2NAIPv2 (`tacofoundation` on Hugging
   Face, CC0). Its cross-sensor subset has 8,000 real pairs, Sentinel-2 10 m (130x130) with
   NAIP 2.5 m (520x520), same 4 bands, 4x. USA only. Read with `tacoreader` 0.4.5 +
   `rasterio`. A first-look notebook `SRM_look_at_real_pairs.ipynb` was given to Sara; its
   output is pending. Keep OpenSR-test (especially Spain and SPOT) as the untouched exam.
3. Generative stage: continue training the SAME CNN with a critic (GAN), keeping the L1 term,
   plus a consistency rule (output averaged to 10 m must equal the input). Report sharpness
   against hallucination with the benchmark scores.
4. Uncertainty map (disagreement across flipped/rotated copies), checked against real error.
5. More than one date as input (SEN2NAIPv2 has a 16-date subset).
6. A downstream task (field boundaries or buildings, NDVI accuracy).
7. Tool: Sentinel-2 scene in, GeoTIFF with 2.5 m coordinates and an uncertainty layer out,
   plus the demo app.

Earlier work (sections 8 to 8b) stays as the baseline and the evidence for why real pairs
are needed.

### Stage 2 result (8 December): fine-tuning on real pairs

Notebook `SRM_stage2_finetune_real_pairs.ipynb`, run on a Colab T4 GPU. Facts about the data
as loaded: 8,000 pairs, LR 130x130 and HR 520x520 uint16 (reflectance x 10000), band order
red, green, blue, NIR (re-ordered to ours), HR already colour-matched to the LR. Reading
over the internet is slow (5 s per pair), so the notebook downloads the one `.taco` file
(about 10 GB) with `hf_hub_download` and opens it with `tacoreader.load(local_path)`.

Setup: start from `srm_cnn_best.pt` (16 blocks, 96 features); pairs with correlation >= 0.80;
validation = whole US states held out (300 images); images trimmed to 128x128 / 512x512;
L1 loss that forgives a misalignment of up to 2 HR pixels ("best shift"); Adam, learning
rate 1e-4 -> 1e-6 cosine, batch 16, LR crops 48x48, 20,000 steps (about 2.3 hours in total,
0.42 s per step; the run was interrupted once and resumed from Google Drive).

Validation (300 real 2.5 m images, best-shift PSNR): gain over bicubic rose from about
+0.03 dB (Mac model, quick-test estimate) to **+0.654 dB**, flat from about step 10,000.
Final: PSNR 37.99 dB plain, 38.51 dB best-shift. Training loss (0.0103) is higher than
validation loss (0.0080) because they are different places, not because of overfitting.

By eye: lines that the Mac model rendered with zig-zag artefacts (a double track, a road)
come out as clean, thinner lines that match the real 2.5 m image. Fine texture (individual
trees, houses) is still missing.

Full-run validation table (300 images): bicubic 37.85 dB best-shift; Mac model 37.89
(+0.037, better on 57%); fine-tuned 38.51 (+0.654, better on 98%). "Consistency with input"
(output box-averaged to 10 m versus the Sentinel-2 input): bicubic 57.88, Mac model 66.22,
fine-tuned 48.41 dB.

**Independent exam** (`step10_real_reference_test.py --model models_v2/srm_cnn_realpairs.pt`,
OpenSR-test, real 10 m -> real 2.5 m). Mac model in brackets:

| Dataset | Bicubic | Fine-tuned CNN | Gain | CNN wins | SAM bic / CNN |
|---|---|---|---|---|---|
| naip | 36.56 | 37.34 | +0.778 (was +0.154) | 100% | 1.737 / 1.595 |
| spain_crops | 32.83 | 33.16 | +0.332 (was -0.025) | 79% | 2.262 / 2.112 |
| spain_urban | 29.27 | 29.70 | +0.430 (was -0.052) | 85% | 4.041 / 3.727 |
| spot | 33.11 | 33.75 | +0.641 (was +0.009) | 100% | 1.894 / 1.722 |

SSIM also rises on all four. Benchmark scores, fine-tuned CNN (Mac model in brackets):
improvement 0.132 / 0.169 / 0.182 / 0.113 (0.078 / 0.119 / 0.125 / 0.073); hallucination
0.086 / 0.105 / 0.106 / 0.081 (0.060 / 0.088 / 0.084 / 0.059); omission 0.782 / 0.726 /
0.712 / 0.806 (0.862 / 0.793 / 0.791 / 0.868), in the order naip, spain_crops, spain_urban,
spot. Improvement stays above hallucination everywhere. Spain and SPOT were never seen in
training in any form, so the gain is not specific to the USA or to aerial cameras.

**The control flipped.** On the 40 m -> 10 m task the fine-tuned model is now WORSE than
bicubic (-0.69 to -0.81 dB; the Mac model was +0.43 to +1.15). Together with the opposite
result for the Mac model, this is a clean two-way finding: the blurred-copy task and the
real 10 m -> 2.5 m task are different problems, and a network good at one is bad at the
other. Most likely a real 10 m pixel is blurrier than a plain 4x4 average, so the real task
needs stronger sharpening, which over-sharpens plain averages. Use `srm_cnn_best.pt` only
for the 40 m -> 10 m results and `srm_cnn_realpairs.pt` for anything at 2.5 m.

Consistency note: the drop to 48.4 dB is partly expected for the same reason (the check
assumes a plain box average). Spectral accuracy against the real images (SAM) improved on
all four sets. `step10_real_reference_test.py` now also prints the benchmark tool's own
consistency scores (reflectance, spectral angle, position shift versus the input); not yet
re-run with that table.

### Stage 3 result (9 December): GAN stage, a negative result

Notebook `SRM_stage3_gan_KAGGLE.ipynb`, run as a background version on Kaggle (GPU T4,
85.9 minutes of training). Colab had no free GPU that day. Setup: continues from
`srm_cnn_realpairs.pt`; critic = 8 conv layers with spectral normalisation (7.13 million
numbers), sees only the 2.5 m image, hinge loss; CNN loss = best-shift L1 + 3e-3 x
adversarial term; no perceptual (VGG) loss; critic alone for the first 300 steps; 6,000
steps; learning rates 5e-5 (CNN) and 1e-4 (critic); 3,000 training pairs; validation on 200
images from held-out states (Maine, South Dakota, Virginia, Idaho, Tennessee).

"Sharpness" = mean absolute difference between neighbouring pixels, as a percentage of the
same value in the real 2.5 m image. The "dial" blends the weights of the stage-2 network
(0%) and the GAN network (100%).

| Setting | PSNR best-shift | vs bicubic | better than bicubic on | sharpness | consistency |
|---|---|---|---|---|---|
| bicubic | 37.85 dB | | | 31% | 57.89 dB |
| dial 0% (stage-2 CNN) | 38.53 | +0.674 | 98% | 35% | 48.38 |
| dial 25% | 38.48 | +0.621 | 98% | 36% | 48.78 |
| dial 50% | 38.33 | +0.479 | 88% | 40% | 48.68 |
| dial 75% | 38.03 | +0.179 | 63% | 48% | 47.89 |
| dial 100% (full GAN) | 37.37 | -0.484 | 29% | 68% | 45.89 |

Reading:
- The full GAN doubles the fine contrast (35% -> 68%) but is less accurate than bicubic.
- Training was unstable: at the 12 checkpoints, 500 steps apart, sharpness jumped between
  36% and 118% and the gain over bicubic between +0.41 and -2.74 dB. The LAST checkpoint was
  used, without choosing a good one.
- In the pictures (`gan_examples_full.png`) the full GAN adds regular line and hatch
  patterns that are not in the real image: invented texture.
- The dial works smoothly, but middle settings give up accuracy for little sharpness.
- Decision: the GAN is not adopted. `srm_cnn_realpairs.pt` stays the product model. This is
  reported in the paper as a negative result and as an illustration of "sharper is not more
  accurate", which is exactly what SIH26142 warns about.
- **Benchmark exam of `srm_gan_full.pt`** (`results_v2/real_reference_test_srm_gan_full.csv`),
  in the order naip, spain_crops, spain_urban, spot. PSNR gain over bicubic: -0.506, -0.646,
  -0.365, -0.405 dB (better than bicubic on 15%, 18%, 25%, 22% of images). SSIM and SAM worse
  than bicubic on all four. Improvement 0.180, 0.205, 0.219, 0.166 (fine-tuned CNN: 0.132,
  0.169, 0.182, 0.113). Hallucination 0.211, 0.170, 0.167, 0.190 (fine-tuned CNN: 0.086,
  0.105, 0.106, 0.081). Omission 0.609, 0.624, 0.614, 0.643. So the GAN adds more real detail
  than the fine-tuned CNN but twice as much false detail, and on naip and spot the false
  detail exceeds the real detail. Consistency with the input (benchmark tool, bicubic / GAN):
  reflectance 0.0018/0.0026, 0.0021/0.0032, 0.0038/0.0057, 0.0035/0.0049; spectral angle
  0.40/0.59, 0.41/0.61, 0.81/1.19, 0.65/0.90 degrees; position shift at most 0.02 pixel.
  On the 40 m -> 10 m control the GAN is 1.6 to 3.1 dB below bicubic.
- Careful: this exam run overwrote `results_v2/10_real_reference_*.png` with pictures of the
  GAN output. To get the fine-tuned model's pictures back (and its consistency table, not
  yet recorded), re-run `step10_real_reference_test.py --model models_v2/srm_cnn_realpairs.pt`.
- `srm_gan_half_full.pt` was not examined. A `.pt` file is a zip archive: Safari unpacks it
  into a folder on download and Chrome may name it `.zip`; just copy that zip to a `.pt` name.
- If retried: lower the adversarial weight (1e-3 or less), add a perceptual loss, average
  the generator weights over time, keep the best checkpoint by validation instead of the last.

Files (Kaggle Output, folder `SRM_out`): `srm_gan_full.pt` (full GAN),
`srm_gan_half_full.pt` (dial 50%), both in the normal checkpoint format.

## 12. Work plan: two people, working at the same time

### Track A: Sara (has the Earth Engine account, the data and the trained model)

- A1. DONE. v2 tiles exported, downloaded and checked.
- A2. DONE. v2 patches, baseline, training and evaluation (section 8b).
- A3. DONE. Model-size test and specialist test.
- A4. DONE. Unseen-region test (section 8b).
- A5. DONE (section 8b). Final bigger model. Commands used, with the backup first:
  ```
  cp models_v2/srm_cnn_best.pt models_v2/srm_cnn_small.pt
  cp -r results_v2 results_v2_small
  caffeinate -i python3 step3_train.py --blocks 16 --features 96
  python3 step4_evaluate.py
  python3 step5_demo.py
  ```
  Still to do: commit and push the new `models_v2/srm_cnn_best.pt` (about 14 MB) and
  `results_v2/` so the teammate gets them.
- A6. Optional. Single-date test: export about 6 regions as a least-cloudy single-date
  mosaic instead of a median, retrain, compare. Needs a new download script (not written).
- A7. Paper: update data, method and results sections with the v2 numbers and new figures.
- A8. Slides: method and results.

### Track B: teammate (needs only the project folder; keep `DATASET = "v2"`)

- B1. Set up: Python 3.9+, `pip3 install numpy opencv-python rasterio matplotlib torch
  streamlit`. Clone the GitHub repository, add the tiles and run `python3 make_patches.py`
  (see "How the teammate gets the project"). Run `python3 step2_baseline.py` and
  `python3 step4_evaluate.py`. The ALL row must read bicubic 38.25 dB, CNN 39.13 dB
  (39.05 dB if the repository still holds the small model).
- B2. Demo app, part 1 (spec below): test patches with live scores.
- B3. Demo app, part 2: real 10 m tile sharpened to a 2.5 m grid, before/after slider, zoom.
- B4. Spectral check: NDVI from the CNN output versus NDVI from the real image, on the test
  set. Report the mean absolute NDVI error for bicubic and for the CNN.
- B5. Paper: verify all 20 references against the real publications, correct the projection
  wording (issue 1), tighten introduction, related work and limitations.
- B6. Slides: problem, demo, limitations, answers to likely questions.
- B7. When Sara sends the final model: replace `models_v2/srm_cnn_best.pt`, re-check the app,
  record a backup video of the demo.

The demo app has NOT been written yet. The teammate's assistant can build it from the spec
below and the interfaces in section 5.

### How the teammate gets the project

- **Code, this file, results and the trained models: the GitHub repository**
  `github.com/sara23chhabra/Satellite_LowToHigh_Resolution_Mapping` (branch `main`). The model
  files are small (4 to 14 MB), so they are committed like code. `.gitignore` keeps `data/`,
  `__pycache__/` and `.DS_Store` out.
- **Data: the 26 tiles (about 560 MB) from the shared Google Drive folder `SRM_Sentinel2_v2`**
  (where Earth Engine exported them). The teammate puts them in `data/raw_tiles_v2/` and runs
  `python3 make_patches.py`. The split uses a fixed seed and a sorted file list, so this
  rebuilds the same patches. Proof: B1 must give bicubic 38.25 dB and CNN 39.13 dB. This
  has not yet been confirmed on a second computer.
- DVC was considered and not used: the data is one fixed set that never changes, and DVC
  with Google Drive needs extra Google Cloud setup. Revisit if the data starts changing.
- Do not commit `.tif` or `.npy` files: GitHub rejects files over 100 MB.

### Frontend brief (8 December): which model goes where

**Read this before building the app. There are now two networks for two different jobs,
and using the wrong one gives results worse than plain resizing.**

| File in `models_v2/` | Trained on | Use it for | Never use it for |
|---|---|---|---|
| `srm_cnn_best.pt` | blurred copies of our Indian tiles (40 m -> 10 m) | Tab 1, test patches with live scores | the 2.5 m tab (there it is only level with bicubic) |
| `srm_cnn_realpairs.pt` | the same network, fine-tuned on 8,000 real Sentinel-2 / 2.5 m aerial pairs | **Tab 2, real 10 m tile -> 2.5 m. This is the product model** | Tab 1 (there it is 0.7 to 0.8 dB WORSE than bicubic) |
| `srm_gan_full.pt`, `srm_gan_half_full.pt` | GAN stage on top of `srm_cnn_realpairs.pt` (9 Dec) | optional demonstration of "sharper but less accurate" in Tab 2, clearly labelled | the default view. The full GAN is worse than bicubic and adds artefacts |

All files have the same format and the same architecture (16 blocks, 96 feature maps), so
one loader serves all:

```python
from srm_model import load_trained_model, pick_device, predict
device = pick_device()
model, ckpt = load_trained_model("models_v2/srm_cnn_realpairs.pt", device)
sr = predict(model, lr, device, batch_size=2)   # lr: (N, H, W, 4) float 0-1 -> (N, 4H, 4W, 4)
```

- Band order in every array: blue, green, red, near-infrared. Values 0 to 1 (raw tile / 10000).
- If loading fails with a message about `weights_only`, load with
  `torch.load(path, map_location="cpu", weights_only=False)` and build `SRMNet(n_features=
  ckpt["n_features"], n_blocks=ckpt["n_blocks"])` by hand, as `step10_real_reference_test.py` does.
- The network is 3.41 million numbers. For Tab 2 keep the input crop at about 160x160 pixels
  (output 640x640) and `batch_size` 1 or 2, so it stays fast and fits in memory on a laptop.
- Load each model once and cache it (`st.cache_resource` in Streamlit). Only load the GAN
  files if `os.path.exists` says they are there.

**What each tab must show and say**

- Tab 1, "Accuracy test (40 m -> 10 m)": model `srm_cnn_best.pt`, data `load_split("test")`.
  Headline to display: bicubic 38.25 dB, CNN 39.13 dB (+0.88 dB), better on 100% of 419 test
  patches. Per-patch PSNR / SSIM / SAM are computed live with `all_metrics`.
- Tab 2, "Sentinel-2 10 m -> 2.5 m": model `srm_cnn_realpairs.pt`, data = crops of the raw
  tiles in `data/raw_tiles_v2/`. Show native 10 m, bicubic 4x and CNN 4x. There is no 2.5 m
  truth for India, so no live score. Put this text on screen: "Estimate on a 2.5 m grid, not
  true 2.5 m resolution. On an independent benchmark with real 2.5 m images this model beats
  bicubic by 0.33 to 0.78 dB; 11 to 18% of the true fine detail is recovered, 8 to 11% of the
  added detail is not real."
- Tab 3 (optional), "Evidence": no computing, just show saved results. Pictures
  `results_v2/10_real_reference_naip.png`, `..._spain_crops.png`, `..._spain_urban.png`,
  `..._spot.png` (these are from the fine-tuned model) and the tables
  `results_v2/real_reference_test.csv` (Mac model) and
  `results_v2/real_reference_test_srm_cnn_realpairs.csv` (fine-tuned model). The benchmark
  itself needs Python 3.10+ and a download, so do NOT run it inside the app.
- Tab 4 (optional), "Vegetation index": NDVI from the CNN output versus bicubic, as in the
  spec below.
- Optional sharpness slider, only if the GAN file (`srm_gan_full.pt`) exists. Default 0. Label it "experimental: looks sharper, is less accurate, can invent texture". Both networks have identical
  layers, so a setting `a` between 0 and 1 is a plain blend of their weights:
  `{k: (1 - a) * cnn_state[k] + a * gan_state[k] for k in cnn_state}`, loaded into a third
  `SRMNet`. 0 = safe fine-tuned network, 1 = full GAN. Say on screen that higher settings
  look sharper but are less accurate.

**Numbers the app may quote** (all in this file, sections 8b and 11b): +0.88 dB at
40 m -> 10 m; 91% of the gain kept on regions never seen; real-reference gains of the
fine-tuned model +0.78 (USA aerial), +0.33 (Spain farmland), +0.43 (Spain cities), +0.64 dB
(SPOT); the Mac model on the same test: +0.15, -0.03, -0.05, +0.01 dB.

**Getting the files:** `git pull`. `models_v2/srm_cnn_realpairs.pt` is about 14 MB and is
committed like code (Sara must have pushed it; if it is missing, ask her).

### Demo app spec (B2, B3)

- One file, `demo_app.py`, built with Streamlit. Run with `streamlit run demo_app.py`.
  Must work offline, from the saved model and local files. Python 3.9 compatible.
- Tab 1, "Test patch": choose a region and a test patch. Show the low-res input, bicubic,
  CNN and the real image side by side, with PSNR, SSIM and SAM for bicubic and CNN, and the
  two error maps on one colour scale.
- Tab 2, "10 m to 2.5 m": choose a raw tile and a crop position. Show native, bicubic 4x
  and CNN 4x, with a before/after slider and a zoom. State on screen that there is no
  2.5 m ground truth and the comparison is visual only.
- Tab 3 (optional), "Vegetation index": NDVI = (NIR - Red) / (NIR + Red) = (band 3 - band 2)
  / (band 3 + band 2), for the CNN output and the real image.
- Display images with `stretch_limits` / `to_display`, using the same limits for every
  panel in a comparison.
- Load the model once with `load_trained_model(CHECKPOINT_PATH, pick_device())`. The
  checkpoint stores the model size, so a bigger final model loads without code changes.

### Stretch goal

GAN stage (SRGAN/ESRGAN style), only if both tracks finish early. Report it as a
sharpness-versus-fidelity trade-off, checked with SAM, not as an accuracy gain.

## 13. Rules for anyone changing the code

- Do not tune anything on the test set. Choose settings on validation; touch test once.
- Do not change the split method, the metrics or the degradation without recording it:
  results before and after would no longer be comparable.
- Keep each dataset's models and results in its own folders (the `DATASET` switch does this).
- Keep code Python 3.9 compatible and runnable from Terminal with one command.
- Say plainly when something has not been run or verified.

## 14. Other documents

- Project doc (decisions, limitations, glossary of every term, likely examiner questions):
  the Claude Doc "Sentinel-2 Super-Resolution Project: What We Did and Why".
- Paper: `Sentinel2_SuperResolution_IEEE_Draft.docx` (8 pages, two-column). Rewritten on
  8 December, GAN result added on 9 December: title "Super-Resolution Mapping of Sentinel-2 Imagery from 10 m to 2.5 m: From
  Synthetic Training Pairs to Real Cross-Sensor Pairs". It covers dataset v2, the final
  model, the data / model-size / specialist / unseen-region tests, the real-reference test
  with its control, the real-pairs fine-tuning, and the GAN stage as a negative result
  (Tables VII and VIII, Fig. 5). The v1 experiment is one sentence. Built by
  `paper/build_paper.js` (node + `docx`); charts drawn by `paper/make_figs.py` from the
  numbers in this file; figures in `paper/figs/`. Still open: the author block has
  placeholders. References: the list now has 20 entries, ordered newest first (Sara's
  choice; IEEE normally orders by first citation), with all in-text numbers renumbered to
  match. Four were dropped as barely used: ResNet, the L1/L2 loss paper, SGDR and PyTorch.
  All 24 original entries were checked on 9 December against publisher, arXiv, CVF
  or library records and all exist with the cited authors, venue and year; [21] and [22] were
  completed (full author lists, article number). Page ranges of [3], [13], [14], [15], [18]
  were not shown on the pages opened and rest on the standard citation. [23] is the SIH
  statement (web). One wording was softened: [15] is now cited for "better restoration
  quality than L2", not "sharper"; and no picture of the
  40 m -> 10 m examples or of the study regions is included.

## 15. Continuing this project in a new chat

**For the assistant picking this up:**

- The working files from earlier chats are gone. The scripts live on Sara's Mac and (once
  set up) in the GitHub repository. Ask her to attach a zip of the scripts or the repository
  before changing any script, and edit those copies; do not rewrite scripts from this description.
- How Sara likes to work: plain language, jargon explained, exact Terminal commands given
  step by step, short answers. She pastes Terminal output back and expects it interpreted.
  She has asked to keep replies economical.
- Neither side can run the other's environment: the assistant has had no PyTorch or Earth
  Engine access, so training code was only syntax-checked before she ran it. Say so each time.
- Browser downloads land in `~/Downloads`; she then needs a `cp` command into the SRM
  folder. A re-downloaded file may be saved as `name (1).py`.
- `caffeinate -i` in front of long runs stops the Mac from sleeping.
- A second Python (3.11, made with `uv`) lives in `~/srm_py311/` only for
  `step10_real_reference_test.py`. Everything else still uses the system `python3` (3.9).

**Open items, in order:**

1. Follow the new direction in section 11b. Next action: read the output of the first-look
   notebook, then write the Colab fine-tuning notebook.
   All earlier planned training is done. Note `srm_cnn_unseen.pt` and the 'seen' numbers in the
   unseen-region test belong to the SMALL model (`srm_cnn_small.pt`). The GitHub repository exists and
   holds the final model. Not yet confirmed: that the teammate was added as a collaborator
   and that the tiles are shared from Google Drive.
2. Paper: complete with all experiments including the GAN and its benchmark exam
   (Table VIII). See section 14.
3. The project doc (Claude Doc) still describes the EPSG:4326 export as "slight smoothing"
   and has no v2 results. The paper no longer has this problem (it only reports v2).
4. The project doc needs the model-size, specialist and unseen-region results.
5. Demo app: not written. Either the teammate's assistant builds it or Sara asks for it.
6. Unknown and worth asking: the presentation date, and the teammate's name.
7. References in the paper were verified on 9 December (see section 14). Bengaluru/Mandya
   v1 settings are unconfirmed (v1 is no longer used in the paper).

**Project doc:** "Sentinel-2 Super-Resolution Project: What We Did and Why", a Claude Doc at
https://claude.ai/artifact/J2zH6ZRtb69fZqFx6M199N . It has a "Work plan for two people"
section and a "Results on the 26-region dataset" section.
