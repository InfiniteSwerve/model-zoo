# nGA and LHyperT Detection and Lesion Localization on Retinal OCT

### **Authors**
John Strand, Yuka Kihara, Yelena Bagdasarova, Erin E. Gee, Robyn H. Guymer, Aaron Y. Lee, Zhichao Wu

### **Tags**
Classification, Segmentation, OCT, Retina, ViT, Geographic Atrophy, Hypertransmission

## **Model Description**
This bundle detects **nascent geographic atrophy (nGA)** and **large choroidal signal
hypertransmission (LHyperT)** in Heidelberg Spectralis OCT volume scans, and produces per-class
lesion localization maps. It finetunes the OCTCube ViT-L foundation model into a dual-task
framework: a linear classification head on the encoder's class token emits two independent binary
logits (sigmoid per class, not softmax), and a linear segmentation decoder over the encoder's patch
tokens produces per-class maps that are trilinearly upsampled to the volume resolution.

During finetuning the decoder head was random-initialized and received no optimizer updates (the
segmentation loss acted as an auxiliary training signal on the shared encoder through the
weight-fixed head). The shipped checkpoints carry per-fold segmentation heads that were **refit
after training** by deterministic ridge least squares against each fold's frozen encoder tokens,
then merged into `decoder.head.*`. The decoder in the released checkpoints is therefore not the
training-time head.

Two checkpoint variants were developed, trained identically except for the hypertransmission
label definition used by the auxiliary segmentation task and the volume preprocessing at training
and inference:

- **model_250** (primary; `configs/inference.json`): segmentation labels use hypertransmission
  lesions >=250 um wide; volumes are sampled to 48 B-scans and bilinearly resized to 256 x 256 per
  slice. Its five fold checkpoints are listed in `large_files.yml` and included in the model-zoo
  bundle/release.
- **model_125** (secondary; `configs/model_125.json` override fragment): segmentation labels use all
  hypertransmission lesions >=125 um; volumes are resized as a whole with monai trilinear
  interpolation to (48, 256, 256). Its checkpoints are hosted separately on the same Hugging Face
  repository (`models/model_125/fold{0..4}.pth`, under
  https://huggingface.co/InfiniteSwerve/retina_oct_nga_lht_classification_segmentation/tree/main/models/model_125)
  and are not listed in `large_files.yml`, keeping the bundle download within the model-zoo CI
  limit.

Both variants are 5-fold cross-validation ensembles: the classification decision is a majority
vote (>=3/5 folds, sigmoid threshold 0.5), and for a class with a majority yes vote the
segmentation output averages the raw decoder outputs of the folds that voted positive, clipped to
[0, 1] (classes below majority produce an all-zero map). The decoder outputs are least-squares
occupancy estimates already on a 0-1 scale; no sigmoid is applied to them.

## **Data**
The training dataset was the NascentGA dataset: patient-derived Heidelberg Spectralis OCT
volumes (one volume scan per eye) from 719 eyes of 398 individuals with non-neovascular AMD seen
at the Centre for Eye Research Australia, with volume-level binary labels and B-scan-level
bounding-box annotations for nGA and hypertransmission, produced by separate graders for each
feature. The training dataset was split at the person level into five folds for training and
internal validation.

The held-out test dataset was the LEAD cohort: OCT scans from 280 eyes of 140 individuals with
bilateral large drusen at baseline from the sham treatment arm of the Laser Intervention in the
Early Stages of AMD (LEAD) Study (five sites in Australia and one site in Northern Ireland),
followed six-monthly for up to 5 years and graded for nGA and LHyperT on OCT and for geographic
atrophy on color fundus photographs. The LEAD cohort did not overlap the training dataset and
was used in the paper to evaluate the 5-fold ensemble model.

The classification and localization metrics reported below are out-of-fold metrics on the
NascentGA training dataset: each volume is scored by the single fold that did not train on it,
and the per-fold predictions are pooled (n=719). They therefore characterize the cross-validated
single-fold models; test-set results on the held-out LEAD cohort are reported in the paper. The
localization metrics were computed with the shipped refit segmentation heads; the paper does not
report localization AUC.

#### **Preprocessing**
The bundle's `.vol` reader (`scripts/OCTtoNumpy.py`) first zeroes out-of-bounds pixels, applies
`log(10000 * x + 1)`, and scales each B-scan by its own maximum to 8 bits. Volumes from any other
reader need the same steps to match the training input. The volume is then min-max normalized to
[0, 1] as a whole. model_250: depth handled to 48 B-scans (the final
slice is dropped for 49-slice volumes, volumes with more slices are subsampled at evenly spaced
indices, volumes with fewer slices are padded by repeating the final B-scan), then each B-scan is
bilinearly resized to 256 x 256. model_125: the whole volume is resized with monai trilinear
interpolation to (48, 256, 256). Random en-face horizontal and vertical flips were applied during
training only.

## **Performance**
Classification (out-of-fold pooled predictions, n=719 volumes; model_250): nGA AUC 0.987
(AUPRC 0.958); LHyperT AUC 0.948 (AUPRC 0.926).

Localization (per-slice AUC against GT-positive B-scans, mean over folds, same out-of-fold
protocol): model_250 nGA 0.980 / LHyperT 0.967; model_125 nGA 0.975 / LHyperT 0.964.

## INSTALL
Tested with python 3.10+, torch 2.9.0, monai 1.5.1 and timm 1.0.20 (see `configs/metadata.json` for
the full dependency list). The model_250 fold checkpoints are downloaded per `large_files.yml` into
`models/model_250/` (model-zoo CI and the released bundle provide them alongside the code); no
runtime download is performed. The model_125 checkpoints are hosted separately on the Hugging Face
repository and must be downloaded into `models/model_125/` to run the model_125 override fragment
(`configs/model_125.json`). Their SHA-256 checksums are:

```
bd1e1cf93612cbdb33f4c484ad9afd9126f2b59449d341b1ed3c01b6624cc7d5  fold0.pth
18a1f30deffc19db8f14363e6a68eb55696b2d697da84dc68e7ac7d01e0a42f8  fold1.pth
60dd2e3e795965841a16e2c92dd712bbfc73c2e11312c6803e6047ca9f0394ce  fold2.pth
e39e94fbff862501bbf2e4195fcbdce587f63152fc2fc8840ed19ce7dec9397f  fold3.pth
34e3b0812e310c272cf343e83908950af51ef1d75027b0dc8e507c013f27e349  fold4.pth
```

TorchScript/TensorRT bundle export is not configured because the bundle provides per-fold
checkpoints rather than a single `models/model.pt`.

## USAGE
Run from the bundle directory (`models/retina_oct_nga_lht_classification_segmentation/`, or pass
`--bundle_root` to the run command) and provide the input volume as a config override:

```bash
python -m monai.bundle run --config_file configs/inference.json --input_vol_path /path/to/volume.vol
python -m monai.bundle run --config_file "['configs/inference.json','configs/model_125.json']" \
    --input_vol_path /path/to/volume.vol
```

The first runs model_250 (shipped weights); the second applies the model_125 override fragment
(weights hosted separately). Each config writes under its own `eval/<variant>/` directory, so the
two variants never overwrite each other's outputs. The run writes two things:

- **Classification**: per-fold sigmoid probabilities (one per fold) and the majority decision for
  each class (`nga`, `lht`), printed to stdout and saved to `eval/<variant>/<volume>_cls.json`. The
  decision rule is a majority vote: at least 3 of the 5 folds voting positive at threshold 0.5.
- **Localization maps**: a multi-page TIFF at `eval/<variant>/<volume>_seg.tiff` with two channels
  (`nga`, `lht`) of one page per B-scan -- 96 TIFF pages in total (2 x 48 pages of 256 x 256) --
  holding the ensemble decoder maps (clipped raw outputs, not sigmoid probabilities) as uint8.
  Binarize at the display cutoffs (model_250: 0.222 nGA / 0.217 LHyperT; model_125: 0.219 nGA /
  0.209 LHyperT); values below the cutoff are display-level noise, not absences.

### VISUALIZATION
`scripts/visualize.py` renders the localization output for every B-scan whose decoder map meets
the display cutoff (no GPU, no weights, no annotations required):

```bash
python scripts/visualize.py --vol /path/to/volume.vol [--variant model_125] \
    [--bundle_root /path/to/bundle] [--tiff /path/to/<volume>_seg.tiff]
```

`--bundle_root` defaults to the script's bundle directory and is used to resolve the default seg
TIFF (`<bundle_root>/eval/<variant>/<volume>_seg.tiff`) and default output
(`<bundle_root>/visualizations/`), so the script works from any working directory. `--variant`
selects the inference variant's `eval/` directory; `--tiff` / `--out` override the paths (relative
paths are taken from the current directory). The
displayed B-scans must come from the same preprocessing used at inference: `--preprocess` follows
`--variant` by default (bilinear for model_250, trilinear for model_125, the latter requires
`monai`); override it with `--preprocess bilinear` or `--preprocess trilinear` when pointing at
custom outputs. `--threshold-nga` / `--threshold-lht` likewise default to the variant's configured
display cutoffs and can be overridden. It writes `visualizations/<volume>/`:
- `<mode>/bscan_<source>_slice_<model>.png` for each qualifying slice, where `<source>` is the
  0-based B-scan index in the input volume, `<model>` is the slice (TIFF page) index, and `<mode>` is `bbox` for the default
  rendering or `heatmap` with `--heatmap`: the B-scan on the left, the localization on the
  right -- nGA in green, LHyperT in red -- as bounding boxes generated from the thresholded decoder
  maps (largest connected component at the display cutoff), or score heatmaps in heatmap mode.
  The two modes write to separate subdirectories, so they never overwrite each
  other; `--grid` additionally writes `<mode>/grid.png`, a multi-panel overview in the current
  mode's style.
- `localization.csv`: the bounding boxes behind the overlays -- one row per class with a detected
  region on a qualifying slice, with `source_bscan` and `model_slice` indices (0-based), pixel
  coordinates, `approx_width_um` (from the scan scale in the .vol header), and `max_score`, the
  class's max decoder score on that slice. The width is approximate: one decoder token covers 1/16
  of the scan width, and the box also grows with the score, so do not use it as a lesion measurement.
- `profile.png`: the per-B-scan segmentation score for both classes with their cutoffs -- the
  B-scans above a cutoff are the ones that get an overlay.

The 48 model slices are the source B-scans only for 48- and 49-slice volumes with model_250. For
other depths, model_250 slices map exactly to `source_bscan`, and padding slices are not reported.
model_125 resamples the depth axis, so its slices blend neighboring B-scans: `source_bscan` is then
the nearest one and `interpolated` is `True`.

Requires `matplotlib` and `scipy`.

### THRESHOLDS
Classification uses a majority vote of the per-fold sigmoid probabilities at the standard 0.5
threshold. The segmentation display cutoffs apply directly to the clipped raw ensemble decoder
maps and are the sensitivity/specificity crossover points on out-of-fold validation volumes:
model_250 0.222 nGA / 0.217 LHyperT (pooled across all five held-out folds); model_125 0.219 nGA /
0.209 LHyperT (held-out fold 0).

## **System Configuration**
Inference runs on a single GPU (tested on an NVIDIA B300 with torch 2.9.0); the 5-fold ensemble
forward uses about 12 GB of GPU memory at batch size 1. CPU inference works but takes minutes per
volume.

## **Limitations**
Research use only; patient-derived data. Not cleared or approved by FDA or any regulatory agency;
not for clinical use. Trained on a single private cohort imaged on one device (Spectralis
HRA+OCT); generalization to other devices is not established. The segmentation maps localize
lesions but overestimate horizontal extent relative to the bounding-box annotations, and the
display cutoffs were derived on internal validation data only.

## **License**
The bundle code is Apache-2.0 (`LICENSE`), with portions derived from OCTCube-M under BSD-2-Clause.
The model weights are finetuned from OCTCube-M and are distributed under BSD-2-Clause
(`docs/OCTCubeM_LICENSE`). The training and test data are not distributed.

## **Citation Info**
```
(citation to be added with the paper; preprint reference will be placed here)
```

## **References**
OCTCube base model: Zixuan Liu et al., OCTCube-M (BSD-2-Clause), https://huggingface.co/zucksliu/OCTCubeM
