# Sentinel-2 Super-Resolution Project: full context for a new teammate or AI assistant

Last updated: 6 December 2026 (after the final model, the v2 data-amount test and the GitHub setup). This file is self-contained. Give it to any AI assistant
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
| IEEE-style draft paper (.docx, 6 pages) | Draft done, needs final numbers and reference check |
| Second dataset "v2" (26 regions, UTM projection) | Done: 2,170 train / 420 val / 419 test |
| Small CNN trained and evaluated on v2 | Done: 39.05 dB PSNR on test, +0.80 dB over bicubic (38.25 dB) |
| Model-size test (v2) | Done: a 3.4M-parameter model gains about +0.1 dB more than the 0.93M one |
| Specialist-per-land-type test (v2) | Done: no benefit (+0.02 dB, within noise). Idea dropped |
| Unseen-region test (v2) | Done: a model that never saw 5 regions keeps 91% of the gain there (+0.70 vs +0.76 dB) |
| **Final bigger model** (16 blocks, 96 features, 3.41M parameters) | Done: **39.13 dB PSNR on test, +0.88 dB over bicubic**. This is now `models_v2/srm_cnn_best.pt` |
| Code on GitHub | Done: `github.com/sara23chhabra/Satellite_LowToHigh_Resolution_Mapping`, branch `main`. Data is NOT in git |
| Single-date target test | Not started |
| Interactive demo app | Not started |
| GAN stage | Not started, stretch goal only |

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
- Yes: "Applied to 10 m data, the output on a 2.5 m grid looks sharper than bicubic."
- Yes: "On five Indian regions never used in training, the CNN keeps about 91% of its gain."
- No: "The output has true 2.5 m resolution." There is no ground truth.
- No: "The model works anywhere in the world / in any season." Not tested.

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
- Draft paper: `Sentinel2_SuperResolution_IEEE_Draft.docx` (6 pages, two-column, figures
  embedded, v1 results).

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

**Open items, in order:**

1. All planned training is done. Note `srm_cnn_unseen.pt` and the 'seen' numbers in the
   unseen-region test belong to the SMALL model (`srm_cnn_small.pt`). The GitHub repository exists and
   holds the final model. Not yet confirmed: that the teammate was added as a collaborator
   and that the tiles are shared from Google Drive.
2. After those: update the paper (.docx) with v2 results, new figures from `results_v2/`
   (`training_curve.png`, `5_psnr_by_region.png`, `6_examples_A.png`, a `7_demo_*.png`),
   the model-size and specialist findings, and the unseen-region result. The paper is
   generated by `paper/build_paper.js` (in the zip) with the `docx` npm library; figures go
   in `paper/figs/`. It currently holds v1 numbers and v1 figures.
3. Fix in paper and project doc: the EPSG:4326 export is described as "slight smoothing";
   it more likely duplicated pixel columns. Table I must list 26 regions; the two loose
   forest labels (Melghat, Nagarhole) should read "dry forest".
4. The project doc needs the model-size, specialist and unseen-region results.
5. Demo app: not written. Either the teammate's assistant builds it or Sara asks for it.
6. Unknown and worth asking: the presentation date, and the teammate's name.
7. References in the paper are unverified. Bengaluru/Mandya v1 settings are unconfirmed.

**Project doc:** "Sentinel-2 Super-Resolution Project: What We Did and Why", a Claude Doc at
https://claude.ai/artifact/J2zH6ZRtb69fZqFx6M199N . It has a "Work plan for two people"
section and a "Results on the 26-region dataset" section.
