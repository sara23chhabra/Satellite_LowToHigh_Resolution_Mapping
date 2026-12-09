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
// CONTENT (version of 8 December 2026: dataset v2, limit tests, real-reference
// validation and fine-tuning on real pairs)
// =====================================================================
const title = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 },
    children: [new TextRun({ text: "Super-Resolution Mapping of Sentinel-2 Imagery from 10 m to 2.5 m: From Synthetic Training Pairs to Real Cross-Sensor Pairs", font: FONT, size: 44 })] }),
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

// table with a two-row header is built by hand where needed
function gridTable(widths, headRows, data, o = {}) {
  const S = o.size || 15;
  const total = widths.reduce((a, b) => a + b, 0);
  const rows = [];
  headRows.forEach((hr, k) => rows.push(new TableRow({ children: hr.map((h) => {
    const [t, c0, span] = h;
    const w = widths.slice(c0, c0 + span).reduce((a, b) => a + b, 0);
    return cell(t, w, { span: span > 1 ? span : undefined, left: c0 === 0, bold: true, size: S,
      top: k === 0, bottom: k === headRows.length - 1 });
  }) })));
  data.forEach((r, i) => rows.push(new TableRow({ children: r.map((t, c) => cell(t, widths[c], {
    left: c === 0, size: S, bold: o.boldLast && i === data.length - 1,
    top: o.boldLast && i === data.length - 1, bottom: i === data.length - 1 })) })));
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    alignment: AlignmentType.CENTER, rows });
}

const partA = [
  abs("Abstract—", "Sentinel-2 provides free, global multispectral imagery, but its finest spatial resolution is 10 m. We study 4× super-resolution of its four 10 m bands with a residual convolutional network, and ask whether the common practice of training on synthetically degraded copies of the imagery survives a test against real finer imagery. First, a network is trained to rebuild 10 m composites of 26 regions of India from 40 m averages of the same images. With a leakage-free spatial split it beats bicubic interpolation on every one of 419 test patches (39.13 dB against 38.25 dB PSNR), and four experiments show that this result is limited neither by the amount of data, nor by model size, nor by land-cover specialization, and that 91% of the gain is retained on regions never used in training. Second, the same network is applied to real 10 m images and scored against real 2.5 m references from an independent benchmark. There its gain disappears (−0.05 to +0.15 dB), although it still works on the benchmark images at the scale it was trained on. Third, the network is fine-tuned on 8,000 real Sentinel-2/aerial pairs with a loss that tolerates small misregistration. The fine-tuned network beats bicubic interpolation on all four benchmark sets (+0.33 to +0.78 dB), including sets from a country and a sensor absent from training, improves the spectral angle, and adds more correct than false detail. It is in turn worse than bicubic on the synthetic task. The synthetic and the real task are therefore different problems, and real paired data is necessary for super-resolution below 10 m. An adversarial stage added on top of the fine-tuned network raised the fine contrast of the output from 35% to 68% of that of the reference, but made it less accurate than interpolation on the validation data and on the benchmark and doubled the share of invented detail; it is reported as a negative result."),
  abs("Index Terms—", "super-resolution, Sentinel-2, convolutional neural network, cross-sensor validation, domain gap, remote sensing, multispectral imagery."),

  H1("Introduction"),
  P("The Sentinel-2 mission of the European Space Agency acquires multispectral imagery of the land surface every few days and distributes it free of charge [1]. Its finest spatial resolution is 10 m, in the blue, green, red and near-infrared bands. This is sufficient for regional monitoring, but small buildings, narrow roads and field boundaries are not resolved. Imagery at metre-scale resolution exists, but it is commercial or acquired only occasionally. The need to obtain finer products from medium-resolution imagery is stated, for example, in problem statement SIH26142 of the Smart India Hackathon 2026, which asks for 10 m Sentinel-2 imagery to be enhanced to better than 4 m with preserved geospatial and spectral consistency, training on paired data, validation against high-resolution references and explicit treatment of error [23]."),
  P("Single-image super-resolution (SR) estimates a finer image from a coarser one, and deep convolutional networks are the standard approach [3], [7]. Supervised SR needs pairs of low- and high-resolution images. For Sentinel-2 no co-registered finer reference is produced by the mission, so a common solution is to train at a reduced scale: the available image is degraded to form the input and the original serves as the target, on the assumption that the learned mapping transfers to the finer scale [10], [11]. The accuracy of such a model can be measured only at the reduced scale, and whether the gain carries over to real finer imagery usually remains untested."),
  P("This paper tests that assumption directly. The contributions are: (i) a reproducible pipeline that produces cloud-free four-band composites of 26 regions of India and a spatial block split without pixel overlap between training and test data; (ii) a residual network evaluated against bicubic interpolation with PSNR, SSIM and the spectral angle, together with four experiments on what limits its accuracy (data amount, model size, land-cover specialization and unseen regions); (iii) a validation of the 10 m → 2.5 m step against real 2.5 m references, which shows that the gain measured on synthetic pairs does not transfer; and (iv) fine-tuning on real cross-sensor pairs, which restores the gain on an independent benchmark, with a control experiment showing that the synthetic and the real task require different mappings."),

  H1("Related Work"),
  P("Dong *et al.* introduced SRCNN, the first convolutional network for SR [3]. Kim *et al.* showed that predicting the residual between the interpolated input and the target allows deeper networks to be trained [6], building on residual learning [4]. Shi *et al.* proposed sub-pixel convolution, which upsamples at the end of the network and keeps most computation at low resolution [5]. Lim *et al.* removed batch normalization from the residual blocks in EDSR and obtained better reconstruction accuracy [7]. Networks trained with a pixel-wise loss maximize PSNR but produce smooth output; adversarial and perceptual losses, as in SRGAN [8] and ESRGAN [9], give sharper textures at the cost of fidelity, a trade-off analysed in [20]."),
  P("For Sentinel-2, Lanaras *et al.* trained a network to sharpen the 20 m and 60 m bands to 10 m with reduced-scale training pairs, assuming that the mapping transfers across scales [10]; this follows the reduced-resolution protocol of Wald *et al.* [11]. Work that targets resolutions finer than 10 m has used imagery from other sensors as reference, together with adversarial training [12]. Two recent resources make such cross-sensor work reproducible: SEN2NAIP, a large set of Sentinel-2 images paired with 2.5 m aerial images [22], and OpenSR-test, a benchmark of real Sentinel-2/high-resolution pairs with measures of how much of the added detail is correct or invented [21]. We use the first for training and the second as an independent test."),

  H1("Data"),
  H2("Study Regions and Acquisition"),
  P("Sentinel-2 Level-2A surface reflectance was obtained from the harmonized collection in Google Earth Engine [2]. Twenty-six regions were selected across India to cover five land-cover types (Table I). Images acquired between January and March 2026, the dry season over most of the country, with less than 20% scene cloud cover were used. Bands B2 (blue), B3 (green), B4 (red) and B8 (near-infrared) were retained because they are acquired natively at 10 m. Within each image, pixels were masked with the Scene Classification Layer, keeping the classes vegetation, bare soil, water and unclassified, and a per-pixel median over the remaining observations gave one composite per region. Composites were exported at 10 m in the native UTM projection of each region, which avoids resampling. Reflectance was divided by 10,000 and clipped to [0, 1]; no per-band standardization was applied, so that the ratios between bands are preserved."),
  ...tableTitle("I", "Study Regions and Number of Patches per Split"),
  simpleTable([900, 2370, 590, 590, 590], ["Land cover", "Regions", "Train", "Val.", "Test"], [
    ["Urban", "Ahmedabad, Bengaluru, Chennai, Delhi, Hyderabad, Jaipur, Ludhiana, Mumbai", "559", "108", "108"],
    ["Farmland", "Godavari, Haryana, Mandya, Punjab, Uttar Pradesh", "456", "84", "84"],
    ["Desert", "Barmer, Bikaner, Jaisalmer", "208", "40", "40"],
    ["Forest", "Corbett, Kanha, Melghat, Nagarhole, Western Ghats", "469", "92", "92"],
    ["Water", "Chilika, Nagarjuna Sagar, Pulicat, Sundarbans, Vembanad", "478", "96", "95"],
    ["Total", "26 regions", "2,170", "420", "419"],
  ], { boldLast: true, size: 15 }),
  caption("Melghat and Nagarhole are dry, partly leafless forest in this season.", AlignmentType.CENTER),
  H2("Patch Extraction and Spatial Block Split"),
  P("Patches from one tile are spatially correlated, and overlapping patches share pixels, so a random split of patches would place near-duplicates of training data in the test set and inflate the measured accuracy [19]. Each tile was therefore divided into non-overlapping blocks of 256 × 256 pixels, and whole blocks were assigned at random, with a fixed seed, to the training, validation or test set in an approximate 70/15/15 ratio. High-resolution (HR) patches of 128 × 128 pixels were extracted inside each block without overlap, four per block, and patches with more than 1% missing pixels were discarded. This gives 2,170 training, 420 validation and 419 test patches. Every region is represented in every set and no pixel is shared between sets."),
  H2("Synthetic Low-Resolution Images"),
  P("For each HR patch a low-resolution (LR) counterpart of 32 × 32 pixels was generated by 4× area averaging, so that each LR pixel is the mean of a 4 × 4 group of HR pixels. This approximates a sensor with a 40 m ground sampling distance. The network of Section IV-B is trained and evaluated on this task, 40 m → 10 m."),
  H2("Real Cross-Sensor Pairs"),
  P("Two external datasets provide real pairs for the 10 m → 2.5 m step. For training we use the cross-sensor subset of SEN2NAIP version 2 [22]: 8,000 pairs of a single-date Sentinel-2 Level-2A image (130 × 130 pixels at 10 m) and an aerial image of the United States National Agriculture Imagery Program (520 × 520 pixels at 2.5 m) acquired within one day of each other, with the same four bands and with the aerial reflectance harmonized to Sentinel-2. Pairs with a reported correlation below 0.80 were discarded, images were trimmed to 128 × 128 and 512 × 512 pixels, and all pairs from a random set of whole states were held out for validation."),
  P("For testing we use the four 4× subsets of the OpenSR-test benchmark [21], none of which is used for training: NAIP (62 image pairs, United States, aerial), Spain crops (28) and Spain urban (20), both aerial, and SPOT (9, satellite). Each pair consists of a real Sentinel-2 Level-2A image at 10 m and a harmonized reference at 2.5 m. The NAIP subset is of the same kind as the training pairs, and geographic overlap with them cannot be excluded; the Spanish and SPOT subsets come from a country and from sensors that do not occur in the training pairs and are the stricter test. The two sensors are not identical even at 10 m: the reference averaged to 10 m agrees with the Sentinel-2 image to 40.4, 36.0, 32.3 and 35.9 dB PSNR on the four subsets, so part of every error measured against the reference is sensor mismatch and not missing detail."),

  H1("Method"),
  H2("Network Architecture"),
  P("The network follows the EDSR design [7]. A 3 × 3 convolution maps the four input bands to *F* feature maps. *B* residual blocks follow, each with two 3 × 3 convolutions, a ReLU between them and an identity skip connection; batch normalization is not used. A further convolution and a long skip connection close the body. Upsampling is performed by two sub-pixel convolution stages [5], each doubling the spatial size, and a final 3 × 3 convolution maps the features to four bands. The output of this branch is added to the bicubic upsampling of the input, so the network predicts only the residual detail [6]. The final convolution is initialized to zero, which makes the untrained network identical to bicubic interpolation, so that any change during training is measured directly against the baseline. Two sizes are used: a small network (*B* = 8, *F* = 64, 0.93 million parameters) for the experiments of Section V-B and V-C, and a larger one (*B* = 16, *F* = 96, 3.41 million parameters) as the final model. The network is fully convolutional and accepts inputs of any size."),
  H2("Training on Synthetic Pairs"),
  P("The network was trained with the L1 loss, which gives sharper reconstructions than the L2 loss [15]:"),
  EQ("*L* = (1/*N*) Σ | *f*(*x*) − *y* |", 1),
  P("where *x* is the LR input, *y* the HR target, *f* the network and *N* the number of pixel values. Optimization used Adam [16] with the learning rate decayed from 2 × 10⁻⁴ to 10⁻⁶ by cosine annealing [17], for 100 epochs. Each batch was randomly rotated by a multiple of 90° and flipped, with the same transform for input and target; no radiometric augmentation was used. The model with the lowest validation loss was kept. The implementation uses PyTorch [18]; settings are listed in Table II."),
  H2("Fine-Tuning on Real Pairs"),
  P("The final synthetic-trained network was trained further on the real pairs of Section III-D. Images from two sensors are never registered exactly, and a pixel-wise loss then rewards blurred output. We therefore use a loss that tolerates a small shift: the L1 error is computed for every integer displacement (*u*, *v*) of the target of up to two HR pixels in each direction, and the smallest value is taken, separately for each image:"),
  EQ("*L*shift = min (1/*N*) Σ | *f*(*x*)[*i*, *j*] − *y*[*i*+*u*, *j*+*v*] |", 2),
  P("where the minimum is taken over |*u*| ≤ 2 and |*v*| ≤ 2."),
  P("Validation PSNR on real pairs is computed in the same shift-tolerant way for all methods, including bicubic interpolation. Training ran for 20,000 iterations on random 48 × 48 LR crops (192 × 192 at 2.5 m) with the settings of Table II."),
  ...tableTitle("II", "Training Configuration"),
  simpleTable([1500, 1770, 1770], ["Setting", "Synthetic pairs", "Real pairs"], [
    ["Task", "40 m → 10 m", "10 m → 2.5 m"],
    ["Training pairs", "2,170 patches", "SEN2NAIP v2 [22]"],
    ["Start", "bicubic (zero init)", "synthetic model"],
    ["Loss", "L1", "shift-tolerant L1"],
    ["Optimizer", "Adam", "Adam"],
    ["Learning rate", "2 × 10⁻⁴ → 10⁻⁶", "10⁻⁴ → 10⁻⁶"],
    ["Batch / LR crop", "16 / 32 × 32", "16 / 48 × 48"],
    ["Iterations", "13,600 (100 epochs)", "20,000"],
    ["Hardware", "Apple GPU (MPS)", "NVIDIA T4"],
  ], { size: 15 }),
  spacer(),
  H2("Adversarial Stage"),
  P("To test whether sharper texture can be obtained, the fine-tuned network was trained further against a discriminator, in the manner of SRGAN [8] and ESRGAN [9]. The discriminator sees only 2.5 m images, real or generated. It has eight convolutions with spectral normalization [24] and leaky ReLU activations, four of them with stride two, and outputs a 12 × 12 map of scores for a 192 × 192 crop; it is trained with the hinge loss. The generator loss is the shift-tolerant L1 loss of (2) plus the adversarial term with a weight of 3 × 10⁻³; no perceptual loss is used. The discriminator was trained alone for the first 300 iterations, and both networks then for 6,000 iterations in total on 3,000 of the real pairs, with learning rates of 5 × 10⁻⁵ (generator) and 10⁻⁴ (discriminator). Because the fine-tuned and the adversarial network have identical layers, intermediate behaviour can be obtained by linear interpolation of their weights [9], which we use as a setting between 0% (fine-tuned network) and 100% (adversarial network)."),
  H2("Evaluation Metrics"),
  P("Three metrics are computed per image and averaged. The peak signal-to-noise ratio measures pixel-wise fidelity:"),
  EQ("PSNR = 10 log₁₀ (1 / MSE)", 3),
  P("where MSE is the mean squared error on the [0, 1] reflectance scale. The structural similarity index (SSIM) [13] compares local luminance, contrast and structure; it is computed per band with an 11 × 11 Gaussian window and averaged over bands. The spectral angle mapper (SAM) [14] is the angle between the predicted and reference spectral vectors at each pixel, in degrees; it is insensitive to brightness and indicates whether the relationships between bands are preserved. Bicubic interpolation of the input is the baseline throughout. Most reflectance values lie below 0.3, so absolute PSNR values are high and the difference from the baseline is the meaningful quantity."),
  P("On the real-reference benchmark we additionally report the correctness scores of OpenSR-test [21]. They divide the fine detail by which an output differs from the input into three shares that sum to one: *improvement*, detail that moves the image towards the reference; *hallucination*, detail that is not in the reference; and *omission*, detail of the reference that the output lacks. For the adversarial stage we also report a simple *sharpness* value: the mean absolute difference between neighbouring pixels of the output, as a percentage of the same quantity in the 2.5 m reference."),

  H1("Results on the Synthetic Task (40 m → 10 m)"),
  H2("Test-Set Accuracy"),
  P("Before training the network reproduces bicubic interpolation, with a validation PSNR of 38.47 dB. The final model reached 39.30 dB at epoch 73; the validation loss stopped improving after about epoch 57 without rising again. Table III gives the results on the 419 test patches. The final model raises PSNR from 38.25 dB to 39.13 dB, a gain of 0.88 dB that corresponds to about 18% lower squared error, raises SSIM from 0.8708 to 0.8900 and lowers SAM from 2.304° to 2.027°. It outperforms bicubic interpolation on every test patch."),
  ...tableTitle("III", "Test-Set Results, 40 m → 10 m (419 Patches)"),
  simpleTable([2040, 1000, 1000, 1000], ["Method", "PSNR (dB)", "SSIM", "SAM (°)"], [
    ["Bicubic", "38.25", "0.8708", "2.304"],
    ["CNN, 0.93 M parameters", "39.05", "0.8884", "2.051"],
    ["CNN, 3.41 M parameters", "39.13", "0.8900", "2.027"],
  ], { size: 15 }),
  spacer(),
  P("The gain depends on land cover (Fig. 1). It is largest for water and farmland (mean +1.33 dB each), where shorelines, tidal channels and field boundaries form long, regular, high-contrast edges, and smallest in the cities (+0.45 dB), where most structure is smaller than a 40 m pixel and is lost in the input. Within a land-cover type the gain varies by a factor of up to eight (Chilika +0.26 dB, Sundarbans +2.28 dB); regions with eight to twelve test patches have noisy individual values. A preliminary experiment with eight regions gave a mean gain of 0.45 dB with the small network."),
  figure("gain_by_region_v2.png", 3.4, "paper/figs/gain_by_region_v2.png"),
  caption("Fig. 1.  PSNR gain of the final CNN over bicubic interpolation on the 40 m → 10 m test set, by region and land cover."),
  H2("What Limits the Accuracy"),
  P("Three experiments examine why the gain is not larger (Fig. 2a–c). All use the validation set. *Data amount:* the small network was trained for 2,500 iterations on 25%, 50% and 100% of the training patches. The gain over bicubic was 0.535, 0.553 and 0.552 dB, so four times the data adds about 0.02 dB. *Model size:* three networks of 0.93, 1.52 and 3.41 million parameters, trained for 2,500 iterations each, gained 0.552, 0.584 and 0.647 dB; after full training the largest gains only 0.08 dB more than the smallest on the test set (Table III), for 3.7 times the parameters. *Specialization:* a copy of the trained small network was trained further on the patches of one land-cover type only (800 iterations, learning rate 5 × 10⁻⁵) and compared with the general network on that type. The five specialists differ from the general network by +0.001 to +0.035 dB, which is within the noise of the experiment. A system that first classifies land cover and then applies a specialist network would therefore bring no benefit at this scale, even with a perfect classifier."),
  figure("limit_tests.png", 3.4, "paper/figs/limit_tests.png"),
  caption("Fig. 2.  Experiments on what limits the synthetic-task accuracy (validation or test gain over bicubic). (a) Fraction of training data. (b) Model size. (c) Land-cover specialists compared with the general network. (d) Five regions when included in training and when held out entirely."),
  H2("Regions Never Seen in Training"),
  P("In the block split, test blocks adjoin training blocks of the same tile. To measure generalization to new geography, five whole regions, one per land-cover type, were removed from training (488 patches), and a small network was trained on the remaining 21 regions for the same number of iterations. Table IV compares it, on the test patches of the five held-out regions, with the network trained on all regions. The held-out network gains 0.70 dB over bicubic against 0.76 dB, that is, it keeps 91% of the gain; SSIM (0.9118 against 0.9126) and SAM (1.566° against 1.554°) are nearly unchanged. Only the farmland region loses a visible amount (0.23 dB). The network has thus learned a general sharpening of edges and textures and not the appearance of particular places. The experiment is a single run on 92 patches, and all regions lie in India in one season."),
  ...tableTitle("IV", "Held-Out Regions: PSNR (dB) on Their Test Patches"),
  simpleTable([1500, 420, 780, 780, 780, 780], ["Region", "n", "Bicubic", "Seen", "Unseen", "Kept"], [
    ["Hyderabad (urban)", "20", "32.65", "33.08", "33.07", "+0.41"],
    ["Haryana (farmland)", "16", "36.58", "38.17", "37.95", "+1.37"],
    ["Bikaner (desert)", "16", "40.59", "41.29", "41.22", "+0.63"],
    ["Kanha (forest)", "20", "39.22", "39.64", "39.63", "+0.41"],
    ["Pulicat (water)", "20", "54.11", "54.96", "54.91", "+0.79"],
    ["All five", "92", "40.81", "41.57", "41.51", "+0.70"],
  ], { boldLast: true, size: 15 }),
  caption("Seen: trained on all 26 regions. Unseen: trained without these five. Kept: gain of the unseen model over bicubic.", AlignmentType.CENTER),
  P("Together the four experiments indicate that the small network is already close to what the synthetic task allows: more data, a larger model, specialization and prior exposure to the test regions each change the result by less than 0.1 dB."),

  H1("Validation Against Real 2.5 m References"),
  H2("The Synthetic-Trained Network Does Not Transfer"),
  P("The final network of Section V was applied without change to the real 10 m Sentinel-2 images of the OpenSR-test benchmark, and its output on the 2.5 m grid was compared with the real 2.5 m references (Table V). Against these references it is level with bicubic interpolation: the PSNR gain lies between −0.05 and +0.15 dB, and the network is closer to the reference than bicubic on only 44% to 84% of the images. SSIM is marginally higher on all four subsets, while SAM is worse on three. The only clear gain is on the NAIP subset, where the two sensors agree best. The gain of 0.88 dB measured on synthetic pairs therefore does not carry over to the step for which the method is intended."),
  H2("Control: The Loss Is Not Due to Geography"),
  P("The benchmark images differ from the training data in country, in sensor and in being single-date images and not composites. To separate these factors from the change of scale, the same benchmark Sentinel-2 images were averaged to 40 m and the network was asked to rebuild the 10 m image, the task on which it was trained. There it gains 0.75, 1.15, 0.66 and 0.43 dB on the four subsets and beats bicubic on 98% to 100% of the images (Fig. 3a, blue), in line with the Indian test set and with the same ordering of farmland above urban. The network thus works on new countries and on single-date imagery. The gain is lost in the real 10 m → 2.5 m step itself."),
  figure("two_tasks.png", 3.4, "paper/figs/two_tasks.png"),
  caption("Fig. 3.  The same two networks on the same benchmark locations. (a) Synthetic task: Sentinel-2 averaged to 40 m, rebuilt at 10 m. (b) Real task: Sentinel-2 at 10 m, scored against real 2.5 m references. Each network succeeds on the task it was trained for and fails on the other."),
  H2("Fine-Tuning on Real Pairs Restores the Gain"),
  P("On the held-out validation states of SEN2NAIP the synthetic-trained network is again level with bicubic (+0.04 dB, better on 57% of 300 images). During fine-tuning the gain rose to +0.63 dB within 10,000 iterations and settled at +0.65 dB (better on 98% of the images), with the validation loss decreasing monotonically."),
  P("Table V gives the result on the independent benchmark. The fine-tuned network beats bicubic interpolation on all four subsets, by 0.78, 0.33, 0.43 and 0.64 dB, and on 79% to 100% of the images. The two Spanish subsets and the SPOT subset contain neither the country nor the reference sensor of the training pairs, so the improvement is not specific to the aerial camera used for training. SSIM increases on all subsets and SAM is now lower than for bicubic on all four, so the spectral relationships are better preserved than by interpolation."),
  ...tableTitle("V", "Real-Reference Test, 10 m → 2.5 m (OpenSR-Test [21])"),
  gridTable([930, 330, 660, 660, 660, 600, 600, 600], [
    [["", 0, 2], ["PSNR (dB)", 2, 3], ["SAM (°)", 5, 3]],
    [["Subset", 0, 1], ["n", 1, 1], ["Bic.", 2, 1], ["Syn.", 3, 1], ["Real", 4, 1], ["Bic.", 5, 1], ["Syn.", 6, 1], ["Real", 7, 1]],
  ], [
    ["NAIP", "62", "36.56", "36.72", "37.34", "1.737", "1.724", "1.595"],
    ["Spain crops", "28", "32.83", "32.80", "33.16", "2.262", "2.278", "2.112"],
    ["Spain urban", "20", "29.27", "29.21", "29.70", "4.041", "4.087", "3.727"],
    ["SPOT", "9", "33.11", "33.12", "33.75", "1.894", "2.102", "1.722"],
  ], { size: 15 }),
  caption("Bic.: bicubic. Syn.: CNN trained on synthetic pairs. Real: the same CNN fine-tuned on real pairs.", AlignmentType.CENTER),
  P("The correctness scores (Table VI) describe what kind of detail is added. Bicubic interpolation adds none, and its values of 0.03 to 0.08 mark the noise floor of the measure. The synthetic-trained network raises the improvement share to 0.07–0.13, and fine-tuning raises it further to 0.11–0.18. Hallucination rises as well, to 0.08–0.11, but remains below improvement on every subset. Omission falls from 0.86–0.93 for bicubic to 0.71–0.81. Most of the fine detail of the reference, between 71% and 81%, is still missing after fine-tuning."),
  ...tableTitle("VI", "Correctness Scores on the Real-Reference Test"),
  gridTable([930, 460, 460, 460, 460, 460, 460, 450, 450, 450], [
    [["", 0, 1], ["Improvement", 1, 3], ["Hallucination", 4, 3], ["Omission", 7, 3]],
    [["Subset", 0, 1], ["Bic.", 1, 1], ["Syn.", 2, 1], ["Real", 3, 1], ["Bic.", 4, 1], ["Syn.", 5, 1], ["Real", 6, 1], ["Bic.", 7, 1], ["Syn.", 8, 1], ["Real", 9, 1]],
  ], [
    ["NAIP", ".040", ".078", ".132", ".037", ".060", ".086", ".922", ".862", ".782"],
    ["Spain crops", ".076", ".119", ".169", ".064", ".088", ".105", ".860", ".793", ".726"],
    ["Spain urban", ".079", ".125", ".182", ".065", ".084", ".106", ".857", ".791", ".712"],
    ["SPOT", ".038", ".073", ".113", ".034", ".059", ".081", ".928", ".868", ".806"],
  ], { size: 14 }),
  spacer(),
  H2("The Two Tasks Require Different Mappings"),
  P("When the fine-tuned network is given the synthetic task of the control experiment, it is worse than bicubic interpolation by 0.69 to 0.81 dB on all four subsets (Fig. 3a, orange). Each network is thus good at the task it was trained for and poor at the other. This two-way result shows that a real 10 m Sentinel-2 image is not related to the 2.5 m scene in the way a 4 × 4 average is related to its source. A plausible reason is the point spread function of the sensor: a real 10 m pixel collects light from a wider area than its nominal footprint, so the real step needs stronger sharpening, which over-sharpens plain averages. We have not measured the point spread function, and the explanation remains a hypothesis."),
];

const partWide = [
  figure("realpairs_examples.png", 7.0, "paper/figs/realpairs_examples.png"),
  caption("Fig. 4.  Validation images from states not used in fine-tuning (400 m × 400 m each). From left: real Sentinel-2 at 10 m, bicubic 4×, the CNN trained on synthetic pairs, the same CNN after fine-tuning on real pairs, and the real 2.5 m aerial image. The value at the left of each row is the PSNR change due to fine-tuning.", AlignmentType.CENTER),
];

const partB = [
  H2("Visual Comparison"),
  P("Fig. 4 shows three validation images. The synthetic-trained network renders the double track in the first row and the road in the second with zig-zag artefacts along the lines. After fine-tuning the same lines are clean, thinner and close to their real width. Edges of fields and of shadows are better defined. Texture that has no trace in the 10 m input, such as single trees, rocks or houses, is not reconstructed by either network."),
  H2("Consistency With the Input"),
  P("An output averaged back to 10 m should resemble the Sentinel-2 input. With plain 4 × 4 averaging this agreement is 57.9 dB PSNR for bicubic, 66.2 dB for the synthetic-trained network and 48.4 dB for the fine-tuned network on the validation images. The fine-tuned network is the least consistent by this measure, but the measure assumes exactly the averaging model that Section VI-D shows to be inadequate for real data. The spectral angle against the real references, which does not rely on that model, improves (Table V). A consistency measure based on a realistic sensor model is left for future work."),
  H2("Adversarial Stage"),
  P("Table VII gives the result of the adversarial stage on 200 held-out validation images, for five settings of the weight interpolation. The outcome is a trade-off and not an improvement. The full adversarial network doubles the sharpness value, from 35% to 68% of that of the reference, but its PSNR falls 0.48 dB below bicubic interpolation and it is closer to the reference than bicubic on only 29% of the images. Intermediate settings give up accuracy for little sharpness: at 50% the gain over bicubic is 0.48 dB instead of 0.67 dB, for a sharpness of 40% instead of 35%."),
  ...tableTitle("VII", "Adversarial Stage: Weight Interpolation Between the Fine-Tuned Network (0%) and the Adversarial Network (100%)"),
  simpleTable([1180, 780, 780, 760, 760, 780], ["Setting", "PSNR", "Gain", "Better", "Sharp.", "Consist."], [
    ["Bicubic", "37.85", "", "", "31%", "57.9"],
    ["0%", "38.53", "+0.67", "98%", "35%", "48.4"],
    ["25%", "38.48", "+0.62", "98%", "36%", "48.8"],
    ["50%", "38.33", "+0.48", "88%", "40%", "48.7"],
    ["75%", "38.03", "+0.18", "63%", "48%", "47.9"],
    ["100%", "37.37", "−0.48", "29%", "68%", "45.9"],
  ], { size: 15 }),
  caption("PSNR (shift-tolerant) and consistency in dB. Gain: over bicubic. Better: share of images closer to the reference than bicubic. Sharp.: sharpness as a percentage of the reference.", AlignmentType.CENTER),
  P("The training was also unstable. Between checkpoints 500 iterations apart the sharpness value of the generator ranged from 36% to 118% and its gain over bicubic from +0.41 to −2.74 dB; the last checkpoint was used without selection. In the output of the full adversarial network (Fig. 5) the additional contrast takes the form of regular line and hatch patterns that are not present in the reference, that is, of invented texture."),
  P("The independent benchmark confirms this (Table VIII). The full adversarial network is 0.37 to 0.65 dB below bicubic interpolation on the four subsets and closer to the reference than bicubic on only 15% to 25% of the images; SSIM and SAM are worse than for bicubic on all four. Its improvement share is the highest of all methods, 0.17–0.22, and omission falls to 0.61–0.64, so it does add real detail. But hallucination doubles, to 0.17–0.21, and exceeds improvement on the NAIP and SPOT subsets. With these settings the adversarial stage therefore does not yield a better product, and the fine-tuned network without it remains our final model."),
  ...tableTitle("VIII", "Fine-Tuned (FT) and Full Adversarial (Adv.) Network on the Real-Reference Test"),
  gridTable([930, 640, 640, 640, 640, 640, 640], [
    [["", 0, 1], ["Gain (dB)", 1, 2], ["Improvement", 3, 2], ["Hallucination", 5, 2]],
    [["Subset", 0, 1], ["FT", 1, 1], ["Adv.", 2, 1], ["FT", 3, 1], ["Adv.", 4, 1], ["FT", 5, 1], ["Adv.", 6, 1]],
  ], [
    ["NAIP", "+0.78", "−0.51", ".132", ".180", ".086", ".211"],
    ["Spain crops", "+0.33", "−0.65", ".169", ".205", ".105", ".170"],
    ["Spain urban", "+0.43", "−0.37", ".182", ".219", ".106", ".167"],
    ["SPOT", "+0.64", "−0.41", ".113", ".166", ".081", ".190"],
  ], { size: 15 }),
  caption("Gain: PSNR over bicubic interpolation.", AlignmentType.CENTER),

];

const partWide2 = [
  figure("gan_examples.png", 7.0, "paper/figs/gan_examples.png"),
  caption("Fig. 5.  Adversarial stage on three validation images (400 m × 400 m each). From left: real Sentinel-2 at 10 m, bicubic 4×, the fine-tuned CNN (setting 0%), setting 50%, the full adversarial network (100%), and the real 2.5 m image. The full adversarial network adds line and hatch patterns that the reference does not contain.", AlignmentType.CENTER),
];

const partC = [
  H1("Discussion"),
  P("The study gives a measured answer to the scale-invariance assumption for this kind of data. A network trained on synthetic 40 m → 10 m pairs is accurate, robust to new regions, countries and acquisition dates, and close to the limit of its task, and yet it gives no measurable benefit over interpolation against real 2.5 m imagery. The decisive factor is not the amount of data or the size of the model but the kind of training pair. With real pairs, the same architecture gains 0.3 to 0.8 dB against independent references and adds more correct than false detail."),
  P("Measured against the requirements of [23], the present system takes 10 m Sentinel-2 imagery to a 2.5 m grid, includes pre-processing, is trained on paired data, is assessed for accuracy and validated against high-resolution references, and preserves spectral relationships better than interpolation. Three requirements are not yet met: the outputs are not written as georeferenced products, no per-pixel uncertainty is reported, and no downstream application has been evaluated."),
  P("The limitations are as follows. (i) The gains at 2.5 m are modest, and 71% to 81% of the reference detail is still missing; the fine-tuned network sharpens lines and edges but does not create texture. (ii) The real training pairs come from one country and one aerial programme. The benchmark shows transfer to Spain and to SPOT, but no real reference was available for India, so the accuracy over the 26 study regions at 2.5 m is not measured. (iii) Reference and input come from different sensors and dates, and their mismatch is part of every error; small differences between methods on nine SPOT images should not be over-interpreted. (iv) Each result comes from a single training run, without confidence intervals. (v) The output should not be described as having a true resolution of 2.5 m; it is an estimate on a 2.5 m grid whose fidelity is quantified in Tables V and VI."),
  P("The adversarial stage illustrates the difference between a sharper and a more accurate image [20]. Its output has twice the fine contrast of the fine-tuned network, but about half of the added detail is not that of the scene, and PSNR, SSIM and the spectral angle all become worse than for plain interpolation. For a product that is meant to support mapping and measurement, and for which the requirement is explicitly not to make the image merely visually clearer [23], this is the wrong direction at the settings tried. A weaker adversarial weight, a perceptual loss, averaging of the generator weights and a discriminator conditioned on the input are the usual remedies and remain to be tested. Further planned steps are a per-pixel uncertainty map obtained from the disagreement between outputs for rotated and flipped inputs, checked against the true error; the use of several acquisition dates as input, which adds observed and not inferred information; georeferenced output; and the evaluation of one downstream task."),

  H1("Conclusion"),
  P("A residual CNN was trained to super-resolve the four 10 m bands of Sentinel-2 by a factor of four in two ways. Trained on synthetically degraded composites of 26 Indian regions, it improved on bicubic interpolation by 0.88 dB at the training scale, and experiments on data amount, model size, specialization and unseen regions showed this result to be stable and close to the limit of the task. Against real 2.5 m references the same network was no better than interpolation. Fine-tuned on real Sentinel-2/aerial pairs with a shift-tolerant loss, it gained 0.33 to 0.78 dB on an independent benchmark, including data from a country and a sensor absent from training, with a lower spectral angle and more correct than invented detail, while becoming worse than interpolation on the synthetic task. An adversarial stage made the output visibly sharper but less accurate than interpolation, with invented texture, and was not adopted. Reduced-scale training is therefore not a substitute for real paired data when the target is finer than the sensor's native resolution, and accuracy measured on synthetic pairs should not be reported as accuracy of the final product."),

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
    "C. Aybar *et al.*, “A comprehensive benchmark for optical remote sensing image super-resolution,” *IEEE Geosci. Remote Sens. Lett.*, vol. 21, 2024, doi: 10.1109/LGRS.2024.3401394.",
    "C. Aybar *et al.*, “SEN2NAIP: A large-scale dataset for Sentinel-2 image super-resolution,” *Sci. Data*, vol. 11, 2024, doi: 10.1038/s41597-024-04214-y.",
    "National Technical Research Organisation, “Deep learning based super resolution mapping (SRM) from medium resolution satellite imageries,” Problem Statement SIH26142, Smart India Hackathon 2026. [Online]. Available: https://sih.gov.in",
    "T. Miyato, T. Kataoka, M. Koyama, and Y. Yoshida, “Spectral normalization for generative adversarial networks,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2018.",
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
  title: "Super-Resolution Mapping of Sentinel-2 Imagery from 10 m to 2.5 m",
  styles: { default: { document: { run: { font: FONT, size: 20 } } } },
  sections: [
    { properties: { page }, children: title },
    { properties: { page, type: SectionType.CONTINUOUS, column: twoCol }, children: partA },
    { properties: { page, type: SectionType.CONTINUOUS }, children: partWide },
    { properties: { page, type: SectionType.CONTINUOUS, column: twoCol }, children: partB },
    { properties: { page, type: SectionType.CONTINUOUS }, children: partWide2 },
    { properties: { page, type: SectionType.CONTINUOUS, column: twoCol }, children: partC },
  ],
});
Packer.toBuffer(doc).then((buf) => {
  const out = path.join(__dirname, "Sentinel2_SuperResolution_IEEE_Draft.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out);
});
