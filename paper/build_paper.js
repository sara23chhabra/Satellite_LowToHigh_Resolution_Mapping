// Builds the IEEE-style draft paper. Figures are embedded if the PNG exists in ./figs,
// otherwise a labelled placeholder box is inserted.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType,
  WidthType, BorderStyle, SectionType, VerticalAlign,
} = require("docx");

const FONT = "Times New Roman";
const FIG_DIR = path.join(__dirname, "figs");
const COL_W = 5040;          // one column, DXA (3.5 in)
const PAGE_W = 10440;        // full text width, DXA (7.25 in)

// ---------- text helpers ----------
// **bold**, *italic* markers inside strings
function runs(text, opts = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...opts }));
    const tok = m[0];
    if (tok.startsWith("**")) out.push(new TextRun({ text: tok.slice(2, -2), font: FONT, ...opts, bold: true }));
    else out.push(new TextRun({ text: tok.slice(1, -1), font: FONT, ...opts, italics: true }));
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...opts }));
  return out;
}
const P = (text) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 200 },
  spacing: { after: 0, line: 240 }, children: runs(text, { size: 20 }),
});
const ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"];
let h1n = 0, h2n = 0;
const H1 = (text, numbered = true) => {
  h2n = 0;
  const label = numbered ? ROMAN[h1n++] + ". " : "";
  return new Paragraph({
    alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 200, after: 80 },
    children: [new TextRun({ text: label + text, font: FONT, size: 20, smallCaps: true })],
  });
};
const H2 = (text) => new Paragraph({
  alignment: AlignmentType.LEFT, keepNext: true, spacing: { before: 120, after: 60 },
  children: [new TextRun({ text: String.fromCharCode(65 + h2n++) + ". " + text, font: FONT, size: 20, italics: true })],
});
const EQ = (text, n) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 80, after: 80 },
  children: [...runs(text, { size: 20 }), new TextRun({ text: "     (" + n + ")", font: FONT, size: 20 })],
});
const caption = (text, align = AlignmentType.JUSTIFIED) => new Paragraph({
  alignment: align, spacing: { before: 60, after: 160 }, children: runs(text, { size: 16 }),
});
const tableTitle = (num, text) => [
  new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 0 },
    children: [new TextRun({ text: "TABLE " + num, font: FONT, size: 16 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 0, after: 60 },
    children: [new TextRun({ text, font: FONT, size: 16, smallCaps: true })] }),
];
const spacer = () => new Paragraph({ spacing: { after: 100 }, children: [] });

// ---------- tables ----------
const line = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function cell(text, w, o = {}) {
  return new TableCell({
    width: { size: w, type: WidthType.DXA }, columnSpan: o.span, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 20, bottom: 20, left: 30, right: 30 },
    borders: { top: o.top ? line : none, bottom: o.bottom ? line : none, left: none, right: none },
    children: [new Paragraph({ alignment: o.left ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text, font: FONT, size: o.size || 16, bold: !!o.bold })] })],
  });
}
function simpleTable(widths, header, rows, o = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const mk = (r, i, isHead) => new TableRow({
    children: r.map((t, c) => cell(t, widths[c], {
      left: c === 0, bold: isHead || (o.boldLast && i === rows.length - 1), size: o.size,
      top: isHead || (o.boldLast && i === rows.length - 1), bottom: isHead || i === rows.length - 1 })),
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
    rows: [mk(header, -1, true), ...rows.map((r, i) => mk(r, i, false))],
  });
}

// ---------- figures ----------
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function figure(file, widthIn, source) {
  const full = path.join(FIG_DIR, file);
  if (fs.existsSync(full)) {
    const { w, h } = pngSize(full);
    const pxW = Math.round(widthIn * 96);
    return new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(full),
        transformation: { width: pxW, height: Math.round(pxW * h / w) } })] });
  }
  const wDxa = Math.round(widthIn * 1440);
  const box = { style: BorderStyle.DASHED, size: 6, color: "888888" };
  return new Table({
    width: { size: wDxa, type: WidthType.DXA }, columnWidths: [wDxa], alignment: AlignmentType.CENTER,
    rows: [new TableRow({ children: [new TableCell({
      width: { size: wDxa, type: WidthType.DXA }, borders: { top: box, bottom: box, left: box, right: box },
      margins: { top: 300, bottom: 300, left: 100, right: 100 },
      children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
        new TextRun({ text: "[FIGURE PLACEHOLDER: insert " + source + "]", font: FONT, size: 16, color: "888888" })] })],
    })] })],
  });
}

// =====================================================================
// CONTENT
// =====================================================================
const title = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 },
    children: [new TextRun({ text: "Super-Resolution of Sentinel-2 Imagery Using a Residual CNN Trained on Synthetically Degraded Image Pairs", font: FONT, size: 48 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Sara Chhabra", font: FONT, size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "[Department Name]", font: FONT, size: 20, italics: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "[Institution Name]", font: FONT, size: 20, italics: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "[City, Country]", font: FONT, size: 20 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: "[email address]", font: FONT, size: 20 })] }),
];

const abs = (label, text) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 200 }, spacing: { after: 100 },
  children: [new TextRun({ text: label, font: FONT, size: 18, bold: true, italics: true }),
             new TextRun({ text, font: FONT, size: 18, bold: true })],
});

const partA = [
  abs("Abstract—", "Sentinel-2 provides free, global multispectral imagery, but its finest spatial resolution is 10 m. This paper presents a compact residual convolutional neural network for 4× single-image super-resolution of the four native 10 m Sentinel-2 bands (blue, green, red and near-infrared). Because no finer reference imagery is available, training pairs are generated by degrading 10 m surface-reflectance composites to 40 m with area averaging, and the network learns to reconstruct the original 10 m image. Data from eight regions of India covering urban, agricultural, desert, forest and water land cover yield 1,386 patch pairs, which are divided with a spatial block split so that no pixel is shared between the training, validation and test sets. On 198 held-out test patches the network improves on bicubic interpolation in every region, raising mean PSNR from 37.45 dB to 37.90 dB, SSIM from 0.8485 to 0.8654, and lowering the spectral angle from 2.748° to 2.544°. The trained model is then applied to native 10 m imagery to produce output on a 2.5 m grid under a scale-invariance assumption; this step is assessed visually only. The limitations of the approach and the planned improvements are discussed."),
  abs("Index Terms—", "super-resolution, Sentinel-2, convolutional neural network, residual learning, remote sensing, multispectral imagery."),

  H1("Introduction"),
  P("The Sentinel-2 mission of the European Space Agency acquires multispectral imagery of the land surface with a revisit time of a few days and distributes it free of charge [1]. Its finest spatial resolution is 10 m, available in the blue, green, red and near-infrared bands. This is sufficient for regional monitoring, but many applications, such as mapping small agricultural fields, urban structures and narrow water bodies, would benefit from finer detail. Imagery at metre-scale resolution exists, but it is commercial, costly and not acquired systematically."),
  P("Single-image super-resolution (SR) offers a way to estimate a finer image from a coarser one. Deep convolutional networks have become the standard approach to this problem [3], [7]. Supervised SR requires pairs of low- and high-resolution images, and for Sentinel-2 no co-registered reference finer than 10 m is freely available. A common solution is to train at a reduced scale: the available image is degraded to create the input, and the original image serves as the target [10], [11]."),
  P("This paper follows that strategy. The contributions are: (i) a reproducible data pipeline, built on Google Earth Engine [2], that produces cloud-free four-band composites for eight regions of India with varied land cover; (ii) a spatial block split that prevents pixel overlap between training and test data; (iii) a compact residual network of about 0.93 million parameters that learns a correction to bicubic interpolation; and (iv) an evaluation against the bicubic baseline using PSNR, SSIM and the spectral angle, reported per land-cover region. The results are those of a first, deliberately small experiment, and the paper states what they do and do not establish."),

  H1("Related Work"),
  P("Dong *et al.* introduced SRCNN, the first convolutional network for SR [3]. Kim *et al.* showed that predicting the residual between the interpolated input and the target allows deeper networks to be trained [6], building on residual learning [4]. Shi *et al.* proposed sub-pixel convolution (pixel shuffle), which performs upsampling at the end of the network and keeps most computation at low resolution [5]. Lim *et al.* removed batch normalization from residual blocks in EDSR and obtained better reconstruction accuracy [7]. Networks trained with a pixel-wise loss maximize PSNR but tend to produce smooth output; adversarial and perceptual losses, as in SRGAN [8] and ESRGAN [9], yield sharper textures at the cost of lower fidelity, a trade-off analysed in [20]."),
  P("For Sentinel-2, Lanaras *et al.* trained a network to sharpen the 20 m and 60 m bands to 10 m, using reduced-scale training pairs under the assumption that the learned mapping transfers across scales [10]; this follows the reduced-resolution protocol of Wald *et al.* [11]. Other work has targeted resolutions finer than 10 m, using generative adversarial networks and imagery from other sensors as reference [12]. The present work addresses the same goal without any external reference, and therefore relies on the reduced-scale strategy."),

  H1("Data and Preprocessing"),
  H2("Study Regions and Acquisition"),
  P("Sentinel-2 Level-2A surface reflectance data were obtained from the harmonized collection in Google Earth Engine [2]. Eight regions of roughly 10 km × 10 km were selected across India to cover different land-cover types (Table I, Fig. 1). Images acquired between January and March 2026, the dry season over most of the country, with less than 20% scene cloud cover were used. Bands B2 (blue), B3 (green), B4 (red) and B8 (near-infrared) were retained because they are the bands acquired natively at 10 m."),
  figure("2_region_collage.png", 3.45, "data/figures/2_region_collage.png"),
  caption("Fig. 1.  True-colour composites of the eight study regions (contrast stretched for display). The Punjab tile covers Ludhiana and is mostly built-up, with some cropland at its edges."),
  H2("Cloud Masking and Compositing"),
  P("Within each retained image, pixels were masked using the Scene Classification Layer, keeping only the classes vegetation, bare soil, water and unclassified. This removes clouds, cloud shadows, cirrus and snow. A per-pixel median over all remaining observations was then computed to give one composite per region, which was exported at 10 m as a four-band GeoTIFF. Reflectance values were divided by 10,000 and clipped to the range [0, 1]. No per-band standardization was applied, so that the ratios between bands are preserved."),
  ...tableTitle("I", "Study Regions and Number of Patches per Split"),
  simpleTable([1500, 1280, 760, 750, 750], ["Region", "Land cover", "Train", "Val.", "Test"], [
    ["Bengaluru", "Urban", "72", "18", "18"],
    ["Delhi", "Urban", "108", "18", "18"],
    ["Mumbai", "Urban, coast", "108", "18", "18"],
    ["Mandya", "Farmland", "198", "36", "36"],
    ["Punjab", "Farm/urban", "108", "18", "18"],
    ["Jaisalmer", "Desert", "108", "18", "18"],
    ["Corbett", "Forest", "144", "36", "36"],
    ["Chilika Lake", "Water", "144", "36", "36"],
    ["Total", "", "990", "198", "198"],
  ], { boldLast: true }),
  spacer(),
  H2("Patch Extraction and Spatial Block Split"),
  P("Patches from the same tile are spatially correlated, and overlapping patches share pixels. A random split of patches would therefore place near-duplicates of training data in the test set and inflate the measured accuracy, a known issue for spatially structured data [19]. To avoid this, each tile was divided into non-overlapping blocks of 256 × 256 pixels, and whole blocks were assigned at random, with a fixed seed, to the training, validation or test set in an approximate 70/15/15 ratio (Fig. 2). High-resolution (HR) patches of 128 × 128 pixels were then extracted inside each block with a stride of 64 pixels, giving nine patches per block. Patches with more than 1% missing pixels were discarded. This yields 1,386 patches: 990 for training, 198 for validation and 198 for testing. Every region is represented in every set, and no pixel is shared between sets."),
  figure("3_patch_grid_overlay.png", 3.45, "data/figures/3_patch_grid_overlay.png"),
  caption("Fig. 2.  Spatial block split. Each 256 × 256 block is assigned entirely to one set, and patches are extracted only inside a block."),
  H2("Synthetic Low-Resolution Images"),
  P("For each HR patch a low-resolution (LR) counterpart of 32 × 32 pixels was generated by 4× area averaging, so that each LR pixel is the mean of a 4 × 4 group of HR pixels. This approximates a sensor with a 40 m ground sampling distance, whose pixels integrate radiance over a larger footprint. The network is thus trained and evaluated on the task 40 m → 10 m (Fig. 3)."),
  figure("4_lr_hr_pairs.png", 2.9, "data/figures/4_lr_hr_pairs.png"),
  caption("Fig. 3.  Examples of training pairs: synthetic LR input, its bicubic upsampling, and the HR target."),

  H1("Method"),
  H2("Network Architecture"),
  P("The network follows the EDSR design [7] at a reduced size. A 3 × 3 convolution maps the four input bands to 64 feature maps. Eight residual blocks follow, each consisting of two 3 × 3 convolutions with a ReLU between them and an identity skip connection; batch normalization is not used. A further convolution and a long skip connection close the body. Upsampling is performed by two sub-pixel convolution stages [5], each doubling the spatial size, and a final 3 × 3 convolution maps the features back to four bands."),
  P("The output of this branch is added to the bicubic upsampling of the input, so that the network predicts only the residual detail [6]. The weights of the final convolution are initialized to zero, which makes the untrained network identical to bicubic interpolation; any change in accuracy during training is therefore measured directly against the baseline. The network has approximately 0.93 million parameters and is fully convolutional, so it can be applied to inputs of any size."),
  H2("Training"),
  P("The network was trained with the L1 loss, which has been found to give sharper reconstructions than the L2 loss [15]:"),
  EQ("*L* = (1/*N*) Σ | *f*(*x*) − *y* |", 1),
  P("where *x* is the LR input, *y* the HR target, *f* the network and *N* the number of pixel values. Optimization used Adam [16] with a learning rate decayed from 2 × 10⁻⁴ to 10⁻⁶ by cosine annealing [17]. Each training batch was randomly rotated by a multiple of 90° and randomly flipped, applying the same transform to input and target. No radiometric augmentation was used. The model with the lowest validation loss was retained. The implementation uses PyTorch [18]; settings are listed in Table II."),
  ...tableTitle("II", "Training Configuration"),
  simpleTable([2300, 2740], ["Setting", "Value"], [
    ["Scale factor", "4× (32 × 32 → 128 × 128)"],
    ["Feature maps / residual blocks", "64 / 8"],
    ["Parameters", "≈ 0.93 million"],
    ["Loss", "L1"],
    ["Optimizer", "Adam"],
    ["Learning rate", "2 × 10⁻⁴ → 10⁻⁶, cosine"],
    ["Batch size", "16"],
    ["Epochs", "100 (62 iterations each)"],
    ["Augmentation", "90° rotations, horizontal flip"],
    ["Hardware", "Apple GPU (MPS), ≈ 9 s per epoch"],
  ]),
  spacer(),
  H2("Evaluation Metrics"),
  P("Three metrics were computed per test patch and averaged. The peak signal-to-noise ratio measures pixel-wise fidelity:"),
  EQ("PSNR = 10 log₁₀ (1 / MSE)", 2),
  P("where MSE is the mean squared error and reflectance is on a [0, 1] scale. The structural similarity index (SSIM) [13] compares local luminance, contrast and structure; it was computed per band with an 11 × 11 Gaussian window and averaged over bands. The spectral angle mapper (SAM) [14] measures the angle between the predicted and reference spectral vectors at each pixel:"),
  EQ("SAM = arccos ( ⟨**p**, **t**⟩ / (‖**p**‖ ‖**t**‖) )", 3),
  P("and is reported in degrees. SAM is insensitive to brightness and indicates whether the relationships between bands, on which spectral indices depend, are preserved. Bicubic interpolation of the LR patch is used as the baseline."),

  H1("Results"),
  H2("Training Behaviour"),
  P("Fig. 4 shows the training and validation curves. Before training, the network reproduces bicubic interpolation, with a validation PSNR of 37.83 dB. The validation loss decreased throughout training and stabilized after about 80 epochs; the best model, at epoch 79, reached a validation PSNR of 38.25 dB. Training and validation losses decreased together, with no sign of overfitting."),
  figure("training_curve.png", 3.45, "results/training_curve.png"),
  caption("Fig. 4.  Training and validation L1 loss (left) and validation PSNR against the bicubic baseline (right)."),
  H2("Test-Set Accuracy"),
  P("Table III compares the network with bicubic interpolation on the 198 test patches. The network improves all three metrics in all eight regions. Mean PSNR increases by 0.45 dB, from 37.45 dB to 37.90 dB; SSIM increases from 0.8485 to 0.8654; and SAM decreases from 2.748° to 2.544°, a reduction of about 7%. The network outperforms bicubic interpolation in PSNR on 98% of the test patches."),
  ...tableTitle("III", "Test-Set Results: Bicubic Interpolation (Bic.) and Proposed CNN"),
  (() => {
    const w = [900, 520, 520, 500, 540, 540, 520, 520];
    const total = w.reduce((a, b) => a + b, 0);
    const S = 15;
    const head1 = new TableRow({ children: [
      cell("", w[0], { top: true, size: S }),
      cell("PSNR (dB)", w[1] + w[2] + w[3], { span: 3, top: true, bold: true, size: S }),
      cell("SSIM", w[4] + w[5], { span: 2, top: true, bold: true, size: S }),
      cell("SAM (°)", w[6] + w[7], { span: 2, top: true, bold: true, size: S }),
    ] });
    const head2 = new TableRow({ children: ["Region", "Bic.", "CNN", "Gain", "Bic.", "CNN", "Bic.", "CNN"]
      .map((t, c) => cell(t, w[c], { left: c === 0, bold: true, bottom: true, size: S })) });
    const data = [
      ["Bengaluru", "30.99", "31.42", "+0.43", "0.7000", "0.7325", "4.159", "3.901"],
      ["Delhi", "31.88", "32.24", "+0.36", "0.7303", "0.7584", "4.624", "4.397"],
      ["Mumbai", "32.18", "32.58", "+0.39", "0.7483", "0.7768", "4.168", "3.891"],
      ["Mandya", "36.02", "36.59", "+0.57", "0.8889", "0.9034", "2.832", "2.542"],
      ["Punjab", "34.29", "34.69", "+0.40", "0.7892", "0.8073", "3.389", "3.110"],
      ["Jaisalmer", "35.67", "36.08", "+0.41", "0.8408", "0.8567", "1.511", "1.453"],
      ["Corbett", "35.77", "36.26", "+0.50", "0.8855", "0.8999", "2.134", "1.914"],
      ["Chilika", "51.71", "52.09", "+0.39", "0.9881", "0.9906", "1.222", "1.163"],
      ["All", "37.45", "37.90", "+0.45", "0.8485", "0.8654", "2.748", "2.544"],
    ];
    const rows = data.map((r, i) => new TableRow({ children: r.map((t, c) => cell(t, w[c], {
      left: c === 0, size: S, bold: i === data.length - 1, top: i === data.length - 1, bottom: i === data.length - 1 })) }));
    return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: w,
      alignment: AlignmentType.CENTER, rows: [head1, head2, ...rows] });
  })(),
  caption("Gain values are computed from unrounded PSNR and may differ from the difference of the rounded columns by 0.01 dB.", AlignmentType.CENTER),
  P("The baseline accuracy varies strongly with land cover. Bicubic interpolation reaches 51.71 dB over the water of Chilika Lake, where little fine structure exists, but only 31–32 dB in the three urban regions, where structure is dense. The PSNR gain of the network is comparatively uniform, between 0.36 dB and 0.57 dB (Fig. 5). It is largest for the Mandya farmland (+0.57 dB) and the Corbett forest (+0.50 dB). The urban regions show the largest gains in SSIM, about +0.03, which suggests that edges are better localized there even though the PSNR gain is moderate. SAM decreases in every region, by up to 0.29° (Mandya)."),
  figure("5_psnr_by_region.png", 3.45, "results/5_psnr_by_region.png"),
  caption("Fig. 5.  PSNR gain of the CNN over bicubic interpolation on the test set, by region."),
];

const partWide = [
  figure("6_examples_A.png", 7.0, "results/6_examples_A.png"),
  caption("Fig. 6.  Test patches from four regions. From left: LR input, bicubic interpolation, CNN output, HR reference, and absolute error maps for bicubic and CNN on a common colour scale. Examples were drawn at random with a fixed seed.", AlignmentType.CENTER),
  figure("7_demo_bengaluru_urban.png", 5.6, "results/7_demo_bengaluru_urban.png"),
  caption("Fig. 7.  Application to native 10 m imagery: input, bicubic 4× and CNN 4× on a 2.5 m grid. No reference exists at this resolution; the comparison is visual only.", AlignmentType.CENTER),
];

const partB = [
  H2("Visual Comparison"),
  P("Fig. 6 shows one randomly selected test patch from each of four regions, with error maps on a common scale. In all four examples the CNN output is slightly sharper than bicubic; for instance, the narrow tracks in the Corbett forest and the building edges in Delhi are somewhat better defined. The error maps agree with the metrics: errors concentrate at edges and in high-contrast urban texture, and the CNN reduces them only moderately (PSNR gains of 0.36 to 0.67 dB for these four patches). Over homogeneous water the error is already close to noise level for both methods, and what remains lies along the shoreline. Fine structure that is absent from the LR input, such as individual buildings in Bengaluru, is not recovered."),
  H2("Application to Native 10 m Imagery"),
  P("The trained network was applied directly to native 10 m crops of 160 × 160 pixels, producing output of 640 × 640 pixels on a 2.5 m grid (Fig. 7). This use assumes that the mapping learned between 40 m and 10 m also holds between 10 m and 2.5 m. No reference image exists at 2.5 m, so no accuracy figures can be given for this step. In the Bengaluru crop the CNN output shows somewhat crisper roof and road edges than bicubic, but its overall appearance stays close to the bicubic result and no new building-scale structure appears. Because there is no 2.5 m reference, the sharpening cannot be verified as correct detail, and the crop comes from the middle of the tile, which may include ground used in training."),

  H1("Discussion"),
  P("The improvement over bicubic interpolation is consistent across regions and metrics but modest in size. Several factors plausibly contribute. First, the training budget was small: 100 epochs correspond to about 6,200 parameter updates, far fewer than is usual for SR networks, and the loss curve flattened as the learning rate decayed. Second, the training set of 990 patches is small. Third, the composites are smooth: median compositing and the reprojection to geographic coordinates applied at export both attenuate fine detail, which limits how much high-frequency content there is to recover at 10 m."),
  P("The approach has four main limitations. (i) Quantitative results apply to the 40 m → 10 m task only. The output on a 2.5 m grid rests on a scale-invariance assumption that is reasonable for natural edges and textures but does not hold for objects smaller than a 10 m pixel, which are absent from the training data and cannot be recovered. The output should therefore not be described as having a true resolution of 2.5 m. (ii) The degradation model is idealized. A real sensor has its own point spread function and noise, so a network trained on area-averaged images may transfer imperfectly. (iii) The test blocks adjoin training blocks within the same tiles. The split prevents pixel leakage but does not measure generalization to unseen geography or seasons. (iv) Results come from a single training run, PSNR and SSIM are computed on a [0, 1] reflectance scale on which most values lie below 0.3, and absolute values should be interpreted with this in mind; the differences between methods are the meaningful quantity."),

  H1("Planned Improvements"),
  P("This paper reports a first experiment. The following steps are planned, in order of priority, and their results will be added in a later version."),
  P("*1) Longer training:* increasing the number of iterations by a factor of four or more, since the present schedule is short for this class of network."),
  P("*2) More data:* adding regions and a second season, exporting in the native UTM projection to avoid resampling, and applying augmentation per sample rather than per batch."),
  P("*3) Realistic degradation:* blurring with an approximation of the sensor point spread function and adding noise before downsampling, so that the synthetic inputs resemble real coarse imagery more closely."),
  P("*4) Stricter evaluation:* holding out entire regions for testing, repeating training with several random seeds to obtain confidence intervals, and comparing with further baselines."),
  P("*5) Perceptual refinement:* adding an adversarial stage in the manner of SRGAN [8] and ESRGAN [9], and comparing it with the present network in both fidelity and spectral consistency, given the known trade-off between the two [20]."),
  P("*6) External validation:* where higher-resolution reference imagery can be obtained, comparing the 2.5 m output against it, as done in [12]."),

  H1("Conclusion"),
  P("A compact residual CNN was trained to super-resolve the four 10 m bands of Sentinel-2 by a factor of four, using only Sentinel-2 data and synthetically degraded training pairs. With a leakage-free spatial block split over eight regions of India, the network improved on bicubic interpolation in every region, by 0.45 dB in PSNR on average, with gains in SSIM and a lower spectral angle. The improvement is modest, and the application to native 10 m imagery remains unvalidated. The pipeline is nevertheless complete and reproducible, and provides a measured baseline against which the planned improvements can be assessed."),

  H1("References", false),
  ...[
    "M. Drusch *et al.*, “Sentinel-2: ESA’s optical high-resolution mission for GMES operational services,” *Remote Sens. Environ.*, vol. 120, pp. 25–36, 2012.",
    "N. Gorelick, M. Hancher, M. Dixon, S. Ilyushchenko, D. Thau, and R. Moore, “Google Earth Engine: Planetary-scale geospatial analysis for everyone,” *Remote Sens. Environ.*, vol. 202, pp. 18–27, 2017.",
    "C. Dong, C. C. Loy, K. He, and X. Tang, “Image super-resolution using deep convolutional networks,” *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 38, no. 2, pp. 295–307, 2016.",
    "K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.",
    "W. Shi *et al.*, “Real-time single image and video super-resolution using an efficient sub-pixel convolutional neural network,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 1874–1883.",
    "J. Kim, J. K. Lee, and K. M. Lee, “Accurate image super-resolution using very deep convolutional networks,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 1646–1654.",
    "B. Lim, S. Son, H. Kim, S. Nah, and K. M. Lee, “Enhanced deep residual networks for single image super-resolution,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, 2017, pp. 136–144.",
    "C. Ledig *et al.*, “Photo-realistic single image super-resolution using a generative adversarial network,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2017, pp. 4681–4690.",
    "X. Wang *et al.*, “ESRGAN: Enhanced super-resolution generative adversarial networks,” in *Proc. Eur. Conf. Comput. Vis. (ECCV) Workshops*, 2018.",
    "C. Lanaras, J. Bioucas-Dias, S. Galliani, E. Baltsavias, and K. Schindler, “Super-resolution of Sentinel-2 images: Learning a globally applicable deep neural network,” *ISPRS J. Photogramm. Remote Sens.*, vol. 146, pp. 305–319, 2018.",
    "L. Wald, T. Ranchin, and M. Mangolini, “Fusion of satellite images of different spatial resolutions: Assessing the quality of resulting images,” *Photogramm. Eng. Remote Sens.*, vol. 63, no. 6, pp. 691–699, 1997.",
    "L. Salgueiro Romero, J. Marcello, and V. Vilaplana, “Super-resolution of Sentinel-2 imagery using generative adversarial networks,” *Remote Sens.*, vol. 12, no. 15, Art. no. 2424, 2020.",
    "Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, “Image quality assessment: From error visibility to structural similarity,” *IEEE Trans. Image Process.*, vol. 13, no. 4, pp. 600–612, 2004.",
    "F. A. Kruse *et al.*, “The spectral image processing system (SIPS)—Interactive visualization and analysis of imaging spectrometer data,” *Remote Sens. Environ.*, vol. 44, no. 2–3, pp. 145–163, 1993.",
    "H. Zhao, O. Gallo, I. Frosio, and J. Kautz, “Loss functions for image restoration with neural networks,” *IEEE Trans. Comput. Imaging*, vol. 3, no. 1, pp. 47–57, 2017.",
    "D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015.",
    "I. Loshchilov and F. Hutter, “SGDR: Stochastic gradient descent with warm restarts,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2017.",
    "A. Paszke *et al.*, “PyTorch: An imperative style, high-performance deep learning library,” in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, 2019, pp. 8024–8035.",
    "D. R. Roberts *et al.*, “Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure,” *Ecography*, vol. 40, no. 8, pp. 913–929, 2017.",
    "Y. Blau and T. Michaeli, “The perception-distortion tradeoff,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 6228–6237.",
  ].map((t, i) => new Paragraph({
    alignment: AlignmentType.JUSTIFIED, indent: { left: 360, hanging: 360 }, spacing: { after: 20 },
    children: [new TextRun({ text: "[" + (i + 1) + "]\t", font: FONT, size: 16 }), ...runs(t, { size: 16 })],
    tabStops: [{ type: "left", position: 360 }],
  })),
];

// =====================================================================
const page = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1440, left: 900, right: 900 } };
const twoCol = { count: 2, space: 360, equalWidth: true };
const doc = new Document({
  creator: "Sara Chhabra",
  title: "Super-Resolution of Sentinel-2 Imagery Using a Residual CNN",
  styles: { default: { document: { run: { font: FONT, size: 20 } } } },
  sections: [
    { properties: { page }, children: title },
    { properties: { page, type: SectionType.CONTINUOUS, column: twoCol }, children: partA },
    { properties: { page, type: SectionType.CONTINUOUS }, children: partWide },
    { properties: { page, type: SectionType.CONTINUOUS, column: twoCol }, children: partB },
  ],
});
Packer.toBuffer(doc).then((buf) => {
  const out = path.join(__dirname, "Sentinel2_SuperResolution_IEEE_Draft.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out);
});
