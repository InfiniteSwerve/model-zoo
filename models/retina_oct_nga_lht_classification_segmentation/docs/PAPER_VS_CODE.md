# Paper vs code — consolidated cross-check

Compared: **`nga_paper.docx`** (uploaded 2026-11-30; the authoritative
draft — supersedes `2026-02-25_nGA_LHyperT_DL.docx`, which was an older
revision) against the verified code/checkpoint findings in this repo
(see also `docs/FINETUNE_SCOPE.md`, `../../nga_bbox_examples/README.md`).

## Version status

The new draft has the DL methods written (main text "Deep Learning Model
Development" + Supplementary "Deep Learning Model Development"), a full
Discussion, LEAD named explicitly (sham-treatment arm), and Figure 1
specified (green nGA boxes, red LHyperT boxes). Survival-R2 P-values:
nGA 0.272, LHyperT 0.060 (matching what README item 0 originally recorded;
a mid-analysis revert based on the old docx was wrong and has been
reverted).

## Discrepancies and confirmations (Supplementary DL section vs code)

| # | Paper claim | Code reality | Verdict |
|---|-------------|--------------|---------|
| 1 | "A **linear transformer decoder** was used to generate **both** volume-level classification outputs and voxel-wise segmentation outputs" (Suppl.) | Decoder is `DecoderLinear3D` = a single `nn.Linear(1024, 2)` on patch tokens + trilinear upsample — no transformer blocks. Classification does NOT come from the decoder: it is the **encoder's** cls-token head (`nn.Linear(1024,2)`) | **Wrong on both counts** — needs rewording (this was the old draft's "transformer decoder" issue, now confirmed present) |
| 2 | "...features from the encoder that were directly aggregated and passed through a dedicated **multilayer perceptron** classification head" (Suppl.) | cls token (no aggregation/pooling) -> **single Linear layer** (not an MLP) | Wording inaccurate |
| 3 | Ensemble voting "based on a **softmax** output > 0.5" (Suppl.) | Sigmoid per class on independent binary logits (verified in code, ensemble.py, and the 99-100% vote parity) — softmax>0.5 would mean logit_nGA > logit_LHT, a different rule | **Real behavioral discrepancy** — fix paper wording |
| 4 | Preprocessing: "bilinear interpolation ... down to 256x256 pixels, and **then** evenly spaced sampling of 48 B-scans" | Order reversed in code: 48-slice selection first (D==49 drop-last; D>48 floor(linspace); D<48 repeat-last-frame), then bilinear 256x256 | Order swap + missing details: min-max [0,1] normalization, drop-last-49, repeat-pad-<48 quirks |
| 5 | Pseudo-labelling: "if segmentation logits ... higher than an epoch-determined threshold, those voxels are treated as positive ...; threshold lowers over time, starting at 0.95 and backing down to **0.55** by epoch 50" | Active in the v2 runs (multi_label branch of `train_one_epoch_multi_pseudo`), but: threshold = per-class **quantile of sigmoid probs within annotated-foreground voxels** via `get_epoch_threshold` (sigmoid schedule 0.95 -> **0.5**, not 0.55); pseudo-labels fill **only ignore(-1) voxels**, both positive (>thr) and negative (<1-thr) | Partially accurate — fix final value (0.5), and ideally describe quantile calibration + negative fill |
| 6 | "Random en face horizontal and vertical flipping (along A-scans and B-scans)" | `RandFlipd` spatial_axis 0 and 2, prob 0.5 (util/PatientDataset.py create_3d_transforms) — depth (B-scan) + width (A-scan) axes | Consistent |
| 7 | "divided into 16x16x3 patches" | t_patch_size=3, 16x16 spatial | Consistent |
| 8 | Seg ensemble = "averaging the segmentation logits of all positively voting models" | `ensemble_seg = mean of yes-voters' logits` (ensemble.py, verbatim from 5_fold_segmentation.py) | Consistent |
| 9 | Aux seg task uses "only the LHyperT (>=250 um) bounding box labels" among HT annotations | 2-channel multi-label seg GT: nGA masks + LHT-250 masks (`NGADataset3DDirectLabels`, th_lht=250) | Consistent (phrasing could mislead — nGA seg labels ARE used too) |
| 10 | GT "based on bounding box annotations for nGA and LHyperT ... trained directly to segment these bounding boxes" | nGA GT = rasterized binary mask TIFFs; LHT = masks derived from COCO bboxes (>=250 um filter); unannotated slices = -1 ignore | Consistent once rasterization stated |
| 11 | Person-level 5-fold split | fold_0..4 splits, patient-level iteration | Consistent |
| 12 | CV AUC/AUPRC nGA 0.99/0.96, LHyperT 0.95/0.93 (main) | Not reproduced locally; local per-fold/volume CSVs are a stale model state | Unverified |
| 13 | Test set = LEAD sham arm, 280 eyes / 140 individuals | Local `ensemble_results.csv` eval set = 148 volumes | Reconcile |
| 14 | Training set 719 eyes / 398 individuals | `nga_lht_full787_bilinear.csv` = 787 volumes | Reconcile |
| 15 | Width/threshold methodology (critical threshold, >=250 um) | `ensemble_results*.csv` width columns do NOT reproduce from the shipped checkpoints (2026-11-30 finding) | **Open** — retrieve original outputs or re-run and re-derive thresholds |
| 16 | Additional model: aux seg on all hypertransmission >=125 um (Suppl. Table 1) | Not among shipped v2 checkpoints (candidate: commented `bg_weight500` path or `multi_True` runs) | Map before zoo submission |
| 17 | "made publicly available (model-zoo .../retinalOCT_RPD_segmentation [placeholder])" | Bundle in progress; licensing chain open (README item 6) | Open |
| 18 | Discussion: LEAD test AUC 0.97 (all visits) / 0.97 at first nGA development, AUPRC 0.73/0.48 "(data not shown)" | No local artifact verifies these | Note for records |

## Draft-material status

The paper no longer needs methods text drafted from scratch — but items
1-5 above are in the *written* text and should be corrected to match the
code (or the code changed to match, which is not advisable post-hoc).
FINETUNE_SCOPE.md's frozen-seg-head finding is compatible with the paper's
framing ("segmentation as auxiliary task to enhance classification") but
the methods never state that the seg head weights were held fixed; decide
whether to add one honest sentence.
