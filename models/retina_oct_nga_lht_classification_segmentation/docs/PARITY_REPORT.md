# OCTCubeNGA Bundle Parity Report

**Date:** 2026-11-24
**Scope:** verify that the arrived 5-fold checkpoints (bg_weight100_pseudo_bce, `_v2` family) reproduce
the reference model outputs through the self-contained bundle code path, on the transferred training set.

## 1. What arrived

| Item | Location | Notes |
|---|---|---|
| 5 checkpoints | `checkpoints/finetune_octcube_nga_set_bg_weight100_pseudo_bce_fold{0..4}_linear_256_multi_False_v2/checkpoint_0_best.pth` | best-epoch checkpoints only (epochs 19, 31, 23, 38, 13); no last-epoch checkpoints |
| Training set | `data/base_oct_scans/<case>/<vol_id>.vol` | 787 `.vol` files, 788 case dirs; 719/720 vol_ids match `nGA_HyperT_Dataset_20240830.xlsx` (769 rows → 720 unique vol_ids) |
| Labels | `util/volume_labels.csv` (148) + `util/volume_labels_train.csv` (571) | 719 case names with nga/lht labels |
| Reference CSVs | project root (see §3) | mixed provenance |
| LEAD external set | **not transferred** | 5992 volumes, `OCT_NIR`-style names |

## 2. Data integrity

- All 142 reference (case_dir, vol_id) pairs from `inference_results_fold_.csv` resolve locally at the
  exact path the reference used.
- All 148 vols referenced by `ensemble_results*.csv` exist locally.
- **One corrupt file:** `data/base_oct_scans/12535_OD_2021-02-05_HR/23852.vol` — header claims
  496×1024 B-scans but the payload is ~295×512 (49.5 MB vs 52–207 MB peers). The Heidelberg reader
  fails on reshape; the original pipeline would have hit the same error. Skipped in all runs.
  A replacement copy from the source machine is needed if this volume matters.

## 3. Reference-CSV forensics

### 3.1 The four LEAD-universe CSVs — invalid parity targets

`nga_lht_LEAD_inference.csv`, `nga_lht_final_predictions_1.csv`,
`nga_lht_final_predictions_lt_250_train.csv`, `test_nga_acc.csv` all share one identical
5992-volume universe, keyed by `<6-digit-pid>_<L|R>_<date>_OCT_NIR.vol` names (3986), bare
numerics (678), and `<pid>_<num>.vol` (1328). Patient/eye/date triples of the OCT_NIR names
match **zero** local case dirs — a different dataset (LEAD). The 5 numeric filenames that
appear in both universes are coincidental ID collisions, verified by contradiction:
e.g. ref `19910.vol` is strongly NGA/LHT-positive, while the local `19910.vol`
(case `10555_OD_2021-10-22_HR`, label 0,0) is predicted ~0 by all folds and its label agrees.

### 3.2 The two fold CSVs

- `inference_results_fold_.csv` — 142 vols (one fold's held-out test split; 5 folds × ~142 ≈ 719
  total, per `check_train_test_split.py` which points at the v2 output dirs). Real spread
  (std 0.42/0.47), label accuracy **94.4% nga / 88.7% lht**. Format: full paths + fp16-exact
  (dyadic) values — matches no CSV writer in this repo, so the writer was a repo version not
  transferred.
- `inference_results_fold.csv` — same 142 vols, degenerate near-constant predictions
  (nga 0.4955±0.0055, lht 0.5583±0.0016; 64.8%/46.5% acc). A broken eval, not a parity target.

### 3.3 The ensemble CSVs — the code-matched reference

`ensemble_results.csv` (7915 B-scan rows / 148 vols), `ensemble_results_fold_0.csv` and
`ensemble_results_fold0.csv` (7104 rows each, 148 vols) were produced by
`5_fold_segmentation.py`, which:
- loads exactly the arrived checkpoint family (`CHECKPOINT_PATHS` = weight100_…_v2),
- uses `NGADataset3DDirectLabels(train=False)` + `create_3d_transforms(interp_mode='bilinear')`
  → `FilterReshapeLargerSlices`,
- runs volume-level forward on all 5 folds, votes ≥3/5 at threshold 0.5,
- stores per-volume per-fold vote counts (`nga_num_yes`, `lht_num_yes`) and majority votes.

The 148-vol ensemble set and the 142-vol fold-test set are **disjoint** (different folds' splits).

## 4. Verification chain (what was checked, in order)

Every layer was tested for equivalence between the bundle path and the reference path:

| Layer | Check | Result |
|---|---|---|
| `.vol` reader | bundle `util_shim/OCTtoNumpy` vs repo `util/OCTtoNumpy` on the same file | byte-identical (md5 match of decoded arrays) |
| Preprocessing | bundle `nga_preprocess` mirrors `NGADataset3DDirectLabels.__getitem__` + `FilterReshapeLargerSlices` verbatim (min-max normalize → 49→48/linspace/pad logic → bilinear 256×256) | structurally identical; no normalization (`normalize_dataset` absent from ckpt args) in either path |
| Attention | bundle `video_vit.Attention` vs `OCTCubeM/OCTCube/util` vs `OCTCubeM/Pre-training/custom_util` | full diff = imports/prints only; `use_flash_attn` is hardcoded `False` even in `models_multitask.py`, so the flash fallback is moot |
| Model classes | bundle `nga_models.ViT3DSegmentation`/`DecoderLinear3D` vs `models_multitask.py` | identical (cls logits come from the **encoder** head in both; `decoder_cls_embed=True` is inert for the linear decoder) |
| Weights | every model tensor vs remapped checkpoint tensor | **396/396 bit-exact** after flash-key remap (`mixer.Wqkv` → `attn.{q,k,v}`) + pos-embed interpolate (no-op at matching grids) |
| Precision | fp32 vs `torch.amp.autocast` fp16 on divergent + matched vols | outputs identical to 4 decimals — precision is not a factor |

Import-path note: the bundle only works with `bundle/code` **ahead of** the project root on
`sys.path` (the root's `vit_encoder_multitask.py` needs `custom_util`, which lives outside the
project). `parity_run.py` sets this order.

## 5. Parity results

### 5.1 vs `ensemble_results*.csv` — PASSED

Our bundle pipeline (5 folds, bilinear mode) on the 148 ensemble volumes, comparing per-fold
vote counts and majority votes:

| Reference | nga votes exact | \|Δvotes\|≤1 | nga majority | lht votes exact | \|Δvotes\|≤1 | lht majority |
|---|---|---|---|---|---|---|
| `ensemble_results.csv` | 95.9% | 100% | 100% | 93.9% | 99.3% | 98.0% |
| `ensemble_results_fold_0.csv` | 98.0% | 100% | 99.3% | 97.3% | 99.3% | 100% |
| `ensemble_results_fold0.csv` | 98.0% | 100% | 99.3% | 97.3% | 99.3% | 100% |

One volume total (`16922.vol`) moves an lht majority vote (ref 4/5 yes, ours 2/5). The two
reference variants themselves disagree slightly with each other — exact per-value parity was
never a stable bar across eval runs; **vote-level parity is the meaningful bar and it holds**.

### 5.2 vs `inference_results_fold_.csv` — partial, provenance-limited

Per-fold confidence comparison (bilinear, all 5 of our folds vs the single-model reference):

- 110/142 volumes match within |Δ| ≈ 0.02 (consistent with fp16 rounding + kernel noise).
- 32 volumes diverge, 18 by >0.5. The divergences are concentrated in **lht-positive cases**
  (e.g. `21069_OS_2021-10-26_HR/45840.vol`: ref lht 0.959, all our folds ≤0.0024) where the
  reference is right per labels and our folds miss.
- Key evidence: the reference's label accuracy (94.4% nga / **88.7% lht**) **exceeds every
  arrived checkpoint** (nga 93.7–100%, lht 83.1–87.3%). A same-weights eval cannot beat its own
  weights. Conclusion: this CSV was produced by a **different model state** — most plausibly a
  different epoch (e.g. final rather than best), an EMA snapshot, or a variant eval — that did
  not arrive with the transfer.

Hypotheses tested and ruled out for this gap: preprocessing divergence (ruled out structurally),
duplicated vol_ids (none locally, none in the ref), (case, vol) path mismatches (0/142),
file dimensions (outliers and matches share the same shape distribution), fp16 precision,
input normalization, decoder-vs-encoder cls head, flash-attention fallback.

### 5.3 vs the four LEAD-universe CSVs — not applicable

Different dataset; only name collisions (§3.1). Dropped from the runner's default targets.

## 6. Production run

- Full training set through the bundle, 5 folds, bilinear mode, on job 4675130
  (`srun --overlap --jobid=4675130 --cpu-bind=none`):
  **786/787 volumes inferred** (`23852.vol` corrupt, skipped).
- Outputs:
  - `nga_lht_full787_bilinear.csv` — per-vol per-fold confidences + 3/5 votes
  - `nga_lht_final_predictions_local787.csv` — reference-style summary (per-fold columns,
    `nga_avg`, `lht_avg`, `nga_vote`, `lht_vote`); **172 nga-positive, 233 lht-positive**;
    mean confidence nga 0.2233, lht 0.3044
  - `parity_ours_ensemble148_bilinear.csv`, `parity_ours_fold_*.csv` — verification artifacts

## 7. Open items

1. Pull `/data/jack/OCTCube/outputs/finetune_…_weight100_…_v2/inference_results_fold{0..4}.csv`
   (all five) to settle the fold-CSV provenance gap and enable per-confidence bit-parity.
2. Replace or re-transfer `23852.vol` (`12535_OD_2021-02-05_HR`).
3. If exact per-value parity on the 32 divergent vols matters, request the producing script
   version (writer of full-path + fp16-exact CSVs) or the last-epoch checkpoints.

## 8. Reproduce

```bash
# on the GPU node (via the inference job):
srun --overlap --jobid=4675130 --cpu-bind=none bash -c \
  'cd ~/Active/jstrand/projects/OCTCubeNGA && \
   ~/Active/jstrand/projects/OCTCubeM/OCTCube/.venv/bin/python bundle/tools/parity_run.py \
   --data-dir data --mode bilinear --out <out.csv>'
```

`parity_run.py` flags: `--vols a.vol,b.vol` (subset), `--limit N`, `--normalize` (x·4−1 variant,
tested and rejected), `--mode trilinear` (tested; clearly worse than bilinear against all refs).
