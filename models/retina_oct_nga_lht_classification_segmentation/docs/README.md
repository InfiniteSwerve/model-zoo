# Retinal OCT nGA / LHyperT Classification and Lesion Localization

### **Authors**
Jack Strand (lab); base model OCTCube by Zixuan Liu, Hanwen Xu, Addie Woicik, Linda G. Shapiro, Marian Blazes, Yue Wu, Verena Steffen, Catherine Cukras, Cecilia S. Lee, Miao Zhang, Aaron Y. Lee, Sheng Wang

### **Tags**
Classification, Segmentation, OCT, Retina, ViT, Geographic Atrophy, Hypertransmission

## **Model Description**
This bundle is a 5-fold cross-validation ensemble of OCTCube ViT-L multitask models finetuned for
(a) binary classification of **nascent geographic atrophy (nGA)** and **large hypertransmission
(LHyperT)** in Heidelberg Spectralis OCT volumes, and (b) per-class lesion localization maps from a
linear decoder over encoder patch embeddings. Classification emits two independent binary logits
(sigmoid per class, not softmax); the ensemble decision is a majority vote (>=3/5 folds at
threshold 0.5). Segmentation maps are localization aids, not pixel-accurate delineations.

Two checkpoint variants are provided (same architecture, different training/eval pipeline):
- **model_a** (primary; `configs/inference.json`): per-slice bilinear preprocessing; LHT labels
  width-filtered at >=250 um.
- **model_b** (secondary; `configs/inference_model_b.json`): monai Resized trilinear
  whole-volume preprocessing; LHT labels width-filtered at >=125 um.

The distributed checkpoints carry per-fold segmentation head weights fitted on the training-set
annotations, already merged into their decoder (the training-time heads were random-initialized).
A fixed per-class bias offset is included so the display thresholds (NGA 0.20 / LHT 0.17) apply
directly to the ensemble seg maps.

## **Data**
NascentGA (nGA/LHyperT) patient-derived Heidelberg Spectralis OCT volumes with volume-level binary
labels and per-slice lesion annotations. Private dataset under a data-sharing agreement; **not
redistributed**. 5-fold patient-level cross-validation; pooled validation n=719 volumes.

#### **Preprocessing**
Per-volume min-max normalization to [0,1]; model_a: slice handling to 48 frames (drop-last for D=49,
linspace subsample for D>48, repeat-last pad for D<48) then per-slice bilinear resize to 256x256;
model_b: monai Resized trilinear of the whole volume to (48, 256, 256).

## **Performance**
Classification (model_a, pooled 5-fold validation, n=719): nGA AUC 0.987 / AUPRC 0.958; LHyperT AUC
0.948 / AUPRC 0.926. These reproduce the paper's reported numbers from the shipped trunk checkpoints.
Localization (fitted heads, per-slice AUC vs GT-positive slices, mean over folds): model_a nGA 0.980 /
LHT 0.967; model_b nGA 0.975 / LHT 0.964. Segmentation maps are used only for localization and visual outputs.

## **Additional Usage Steps**
Weights are hosted on Hugging Face: https://huggingface.co/InfiniteSwerve/retina_oct_nga_lht_classification_segmentation

Missing fold weights are fetched automatically from this Hugging Face repo on first use
(requires `pip install huggingface_hub`), or pre-download them per `large_files.yml`.

```bash
export INPUT_VOL=/path/to/volume.vol
python -m monai.bundle run --config_file configs/inference.json              # model_a
python -m monai.bundle run --config_file configs/inference_model_b.json      # model_b
```

## **System Configuration**
Single GPU (tested on NVIDIA B300, torch 2.9.0, monai 1.5.1); ~12 GB GPU memory for the 5-fold
ensemble forward (batch size 1). CPU inference works but is slow (~minutes per volume).

## **Limitations**
Research use only; patient-derived data. Not cleared or approved by FDA or any regulatory agency; not
for clinical use. Trained on a single private cohort (NascentGA); no external validation is bundled.
Segmentation maps localize lesions but overestimate horizontal extent relative to annotations;
thresholds (NGA 0.20 / LHT 0.17) are display cutoffs derived on validation data.

## **Citation Info**
```
(citation to be added with the paper; preprint reference will be placed here)
```

## **References**
- OCTCube base model: Zixuan Liu et al., OCTCube-M (BSD-2-Clause), https://huggingface.co/zucksliu/OCTCubeM
- NascentGA dataset and paper: citation to be added
