# Sentinel-2 Super-Resolution Project: full context for a new teammate or AI assistant

Last updated: 5 December 2026. This file is self-contained. Give it to any AI assistant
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
| Data-amount test | Done: more patches barely help (+0.03 dB for 4x the data) |
| IEEE-style draft paper (.docx, 6 pages) | Draft done, needs final numbers and reference check |
| Second dataset "v2" (26 regions, UTM projection) | Export FAILED: Google Drive out of space. Must be re-run |
| Model-size test | Script written (`step7_model_test.py`), not yet run |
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

All paths are under `~/Documents/Sara/College/SRM/`. A teammate on another computer must
edit `PROJECT_DIR` in `srm_common.py` to wherever they put the folder.

```
SRM/
  *.py                     all scripts (listed below)
  data/raw_tiles/          v1: 8 GeoTIFF tiles (4 bands, 10 m)
  data/patches/            v1: hr_*.npy, lr_*.npy, regions_*.npy
  data/figures/            v1 slide figures 1-4
  models/srm_cnn_best.pt   v1 trained model
  results/                 v1 results: CSVs and figures 5-8
  data/raw_tiles_v2/       v2 tiles (empty until the export is re-run)
  data/patches_v2/, models_v2/, results_v2/     created by the scripts for v2
```

**Dataset switch.** `srm_common.py` has one line, `DATASET = "v1"` or `"v2"`. It decides
which of the folders above every script reads and writes. It is currently set to `"v2"`.
**A teammate who only has the v1 data must set it to `"v1"`.**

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
| `step3_train.py` | Trains the CNN. Flags: `--quick` (2-epoch test), `--epochs N` | Yes |
| `step4_evaluate.py` | Test-set table (bicubic vs CNN), gain chart, example figures | Yes |
| `step5_demo.py` | Applies the model to native 10 m crops, saves native / bicubic / CNN figures | Yes |
| `step6_data_test.py` | Trains on 25%, 50%, 100% of the data with equal steps | Done on v1 |
| `step7_model_test.py` | Trains 3 model sizes with equal steps | Not yet run |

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
- v2 regions (26): 8 urban, 5 farmland, 3 desert, 5 forest, 5 water. Coordinates were chosen
  from memory and are not yet checked on a map. `check_tiles.py` is for that check.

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
3. **The v2 export failed**: "Not enough space in Google Drive". It needs about 560 MB.
4. **Bengaluru and Mandya (v1)** came from an earlier script version. Their exact boxes and
   settings are unconfirmed. In v2 their boxes are approximations.
5. **"Punjab farmland" (v1) is mostly city.** Relabelled "Farm/urban" in the paper. In v2
   that box is called `ludhiana_urban` and a new rural box is `punjab_farmland`.
6. **Metric scale.** PSNR and SSIM use a 0-1 range while most reflectance is below 0.3, so
   absolute values look high. Compare the gain over bicubic.
7. **Test blocks neighbour training blocks.** The split prevents pixel leakage. It does not
   test unseen geography.
8. **The 20 references in the paper were written from memory** and have not been checked.
9. **The gain is small** (+0.45 dB). Possible causes, all unverified: small model, short
   training (about 6,200 steps), smooth median targets, the v1 projection artefact.
10. v1 and v2 results will not be directly comparable. Different tiles give a different
    bicubic baseline. Always compare against the baseline of the same dataset.

## 11. What we may and may not claim

- Yes: "The CNN beats bicubic at 40 m -> 10 m by X dB on held-out patches."
- Yes: "Applied to 10 m data, the output on a 2.5 m grid looks sharper than bicubic."
- No: "The output has true 2.5 m resolution." There is no ground truth.

## 12. Work plan: two people, working at the same time

After one hand-over of the project folder at the start, neither track waits for the other.

### Track A: Sara (needs the Earth Engine account)

- A1. Free about 0.6 GB of Google Drive space, re-run `download_sentinel2_gee_v2.py`,
  download the 26 tiles into `data/raw_tiles_v2/`, run `check_tiles.py`.
- A2. v2 dataset: `make_patches.py`, `step2_baseline.py`, `step3_train.py`,
  `step4_evaluate.py`.
- A3. Single-date test: export about 6 regions as a least-cloudy single-date mosaic instead
  of a median, retrain, compare the gain against the median version of the same regions.
- A4. Final model: best setup from A2, A3 and B2, trained 3 times with different seeds, plus
  a test on whole regions kept out of training.
- A5. Paper: data, method and results sections. Slides: method and results.

### Track B: teammate (needs only the project folder; set `DATASET = "v1"`)

- B1. Set up Python and libraries, edit `PROJECT_DIR`, run `step2_baseline.py` and
  `step4_evaluate.py`. The numbers must match section 8.
- B2. Model-size test: `caffeinate -i python3 step7_model_test.py` (about 1 hour).
- B3. Demo app (spec below).
- B4. Spectral check: NDVI from the CNN output versus NDVI from the real image.
- B5. Paper: verify all 20 references, correct the projection wording (issue 1), tighten
  the introduction, related work and limitations.
- B6. Slides: problem, demo, limitations, answers to likely questions. Record a backup
  video of the demo.

### Sync points

1. Start: Sara hands over the folder (scripts, `data/patches`, `models/srm_cnn_best.pt`,
   two raw tiles). AirDrop or USB, since the Drive is full.
2. Middle: the teammate reports the B2 result, so A4 uses the right model size.
3. End: Sara sends the final `srm_cnn_best.pt`. The app loads whatever model file is in the
   models folder, so the swap is replacing one file.

### Demo app spec (B3)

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
