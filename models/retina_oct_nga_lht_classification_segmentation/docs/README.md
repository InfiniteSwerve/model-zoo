# nGA and LHyperT Detection and Lesion Localization on Retinal OCT

### **Authors**
Jack Strand; base model OCTCube by Zixuan Liu, Hanwen Xu, Addie Woicik, Linda G. Shapiro, Marian Blazes, Yue Wu, Verena Steffen, Catherine Cukras, Cecilia S. Lee, Miao Zhang, Aaron Y. Lee, Sheng Wang

### **Tags**
Classification, Segmentation, OCT, Retina, ViT, Geographic Atrophy, Hypertransmission

## **Model Description**
This bundle detects **nascent geographic atrophy (nGA)** and **large choroidal signal
hypertransmission (LHyperT)** in Heidelberg Spectralis OCT volume scans, and produces per-class
lesion localization maps. It finetunes the OCTCube ViT-L foundation model into a dual-task
framework: a linear classification head on the encoder's class token emits two independent binary
logits (sigmoid per class, not softmax), and a linear segmentation decoder over the encoder's patch
tokens emits per-class logits that are trilinearly upsampled to the volume resolution.

Two checkpoint variants are provided, trained identically except for the hypertransmission label
definition used by the auxiliary segmentation task and the volume preprocessing at training and
inference:

- **model_250** (primary; `configs/inference.json`): segmentation labels use hypertransmission
  lesions >=250 um wide; volumes are handled to 48 B-scans and bilinearly resized to 256 x 256 per
  slice.
- **model_125** (secondary; `configs/inference_model_125.json`): segmentation labels use all
  hypertransmission lesions >=125 um; volumes are resized as a whole with monai trilinear
  interpolation to (48, 256, 256).

Both variants are 5-fold cross-validation ensembles: the classification decision is a majority
vote (>=3/5 folds, sigmoid threshold 0.5), and the segmentation output averages the logits of the
folds that voted positive, followed by a sigmoid.

## **Data**
The models were trained on the NascentGA dataset: patient-derived Heidelberg Spectralis OCT
volumes from individuals with non-neovascular AMD seen at the Centre for Eye Research Australia,
with volume-level binary labels and B-scan-level bounding-box annotations for nGA and
hypertransmission, produced by separate graders for each feature. Training used 719 volumes
under 5-fold patient-level cross-validation. Reported metrics are out-of-fold: each volume is
scored by the single fold that did not train on it, and the per-fold predictions are pooled
(n=719). They therefore characterize the cross-validated single-fold models, not the shipped
5-fold ensembles, which have not been evaluated on held-out volumes (an ensemble typically
performs at least as well as its members, but that has not been measured here).

#### **Preprocessing**
Per-volume min-max normalization to [0, 1]. model_250: depth handled to 48 B-scans (the final
slice is dropped for 49-slice volumes, volumes with more slices are subsampled at evenly spaced
indices, volumes with fewer slices are padded by repeating the final B-scan), then each B-scan is
bilinearly resized to 256 x 256. model_125: the whole volume is resized with monai trilinear
interpolation to (48, 256, 256). Random en-face horizontal and vertical flips were applied during
training only.

## **Performance**
Classification (out-of-fold pooled predictions, n=719 volumes; model_250): nGA AUC 0.987
(AUPRC 0.958); LHyperT AUC 0.948 (AUPRC 0.926).

Localization (per-slice AUC against GT-positive B-scans, mean over folds, same out-of-fold
protocol): model_250 nGA 0.980 / LHT 0.967; model_125 nGA 0.975 / LHT 0.964.

## INSTALL
Tested with python 3.11, torch 2.9.0, monai 1.5.1 and timm 1.0.20 (see `configs/metadata.json` for
the full dependency list). The fold checkpoints are downloaded automatically from this repository's
Hugging Face hosting on first use (requires `pip install huggingface_hub`), or pre-download them per
`large_files.yml` into `models/model_250/` and `models/model_125/`.

## USAGE
Run from the bundle directory (`models/retina_oct_nga_lht_classification_segmentation/`) and set the
input volume, then run the ensemble through either config:

```bash
export INPUT_VOL=/path/to/volume.vol
python -m monai.bundle run --config_file configs/inference.json           # model_250
python -m monai.bundle run --config_file configs/inference_model_125.json # model_125
```

Each config writes under its own `eval/<variant>/` directory, so the two variants never overwrite
each other's outputs. The run writes two things:

- **Classification**: per-fold sigmoid probabilities (one per fold) and the majority decision for
  each class (`nga`, `lht`), printed to stdout and saved to `eval/<variant>/<volume>_cls.json`. The
  decision rule is a majority vote: at least 3 of the 5 folds voting positive at threshold 0.5.
- **Localization maps**: a multi-page TIFF at `eval/<variant>/<volume>_seg.tiff` with two channels
  (`nga`, `lht`) of one page per B-scan -- 96 TIFF pages in total (2 x 48 pages of 256 x 256) --
  holding the ensemble segmentation probability maps as uint8. Binarize at the display cutoffs
  (0.55 for both classes); values below the cutoff are display-level noise, not absences.

### VISUALIZATION
`scripts/visualize.py` renders the localization output for every B-scan whose probability meets
the display cutoff (no GPU, no weights, no annotations required):

```bash
python scripts/visualize.py --vol /path/to/volume.vol [--variant model_125] [--tiff eval/model_250/<volume>_seg.tiff]
```

By default it reads the seg TIFF from the bundle's `eval/model_250/` directory (`--variant
model_125` selects `eval/model_125/`) and writes to `visualizations/` under the bundle root (pass
`--tiff` / `--out` to point elsewhere). The displayed B-scans must come
from the same preprocessing used at inference: `--preprocess bilinear` (default) matches model_250;
pass `--preprocess trilinear` when visualizing model_125 outputs (requires `monai`). It writes
`visualizations/<volume>/`:
- `<mode>/bscan_<index>.png` for each qualifying B-scan, where `<mode>` is `bbox` for the default
  rendering or `heatmap` with `--heatmap`: the B-scan on the left, the localization on the
  right -- nGA in green, LHT in red -- as bounding boxes generated from the thresholded
  probability maps (largest connected component at the display cutoff), or probability heatmaps
  in heatmap mode. The two modes write to separate subdirectories, so they never overwrite each
  other; `--grid` additionally writes `<mode>/grid.png`, a multi-panel overview in the current
  mode's style.
- `localization.csv`: the bounding boxes behind the overlays -- one row per class with a detected
  region on a qualifying B-scan, with pixel coordinates, the lateral width in um (computed from the
  scan scale recorded in the .vol header), and the class's max probability on that B-scan.
- `profile.png`: the per-B-scan segmentation confidence for both classes with their cutoffs -- the
  B-scans above a cutoff are the ones that get an overlay.

Requires `matplotlib` and `scipy`.

### THRESHOLDS
Classification uses a majority vote of the per-fold sigmoid probabilities at the standard 0.5
threshold. The segmentation display cutoffs (0.55 for both classes) are the
sensitivity/specificity crossover points of the ensemble segmentation maps on the out-of-fold
validation volumes.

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
The bundle code is Apache-2.0 (`LICENSE`); `scripts/vit_encoder.py` is partly derived from OCTCube
and remains BSD-2-Clause, as are the encoder weights, which are finetuned from the OCTCube base
model (both covered by `docs/OCTCubeM_LICENSE`). The NascentGA data is not redistributed (see
`docs/data_license.txt`).

## **Citation Info**
```
(citation to be added with the paper; preprint reference will be placed here)
```

## **References**
- OCTCube base model: Zixuan Liu et al., OCTCube-M (BSD-2-Clause), https://huggingface.co/zucksliu/OCTCubeM
- NascentGA dataset and paper: citation to be added