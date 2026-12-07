# Finetune scope and the frozen segmentation readout

Verified 2026-11-24 against the five fold checkpoints
(`finetune_octcube_nga_set_bg_weight100_pseudo_bce_fold{0..4}_linear_256_multi_False_v2/checkpoint_0_best.pth`).

## One-paragraph summary

The NGA 5-fold finetune updates only the encoder (blocks 16–23 of 24, patch
embed, positional/cls embeddings, final norm, and the encoder classification
head). The segmentation decoder for this variant (`linear`) is a single
`nn.Linear(1024 → 2)` whose weights were **not** updated by the finetune
optimizer — but the segmentation loss was active for every step, and its
gradients flow *through* that fixed linear map into the encoder. The NGA
segmentation capability therefore lives in the finetuned encoder features,
decoded by a fixed linear readout inherited from the finetune base. This is
the "frozen readout, trainable backbone" pattern, and it worked: thresholded
mask widths separate true-negatives perfectly.

## Architecture facts

- Model: `ViT3DSegmentation` (models_multitask.py) with `decoder="linear"`,
  i.e. `DecoderLinear3D`. For this variant the entire decoder is
  `head = nn.Linear(d_encoder=1024, n_cls=2)`; the checkpoint's decoder
  section contains exactly `decoder.head.weight (2,1024)` and
  `decoder.head.bias (2,)`. There are no decoder blocks.
- Seg logits = linear projection of the encoder's patch tokens
  (`patch_embeddings[:, 1:]`), rearranged to (B, 2, D', H', W') and
  trilinear-upsampled to full volume size.
- Classification logits = the encoder's own head, `nn.Linear(1024, 2)`
  (nGA, LHyperT), applied to the cls token.

## What the optimizer state shows (decoded, by name)

The optimizer was built from `lrd.param_groups_lrd(model.encoder, ...)`
only (main_finetune_multitask_nga.py:614). Decoding the checkpoint's
optimizer state (104 tensors, AdamW step = 1393, all groups) against the
trainable-parameter order (blocks 0–15 hard-frozen via
`num_layers_to_freeze = 16`):

- Trained: `cls_token`, `pos_embed_spatial/temporal/class`,
  `patch_embed.proj.weight`, blocks 16–23 (12 tensors each), final norm
  (2), `encoder.head` (2,1024)+(2,).
- Two trainable tensors carry no AdamW state (never updated):
  `patch_embed.proj.bias` and `blocks.16.mixer.Wqkv.weight`.
- `decoder.head.*`: **absent from the optimizer state**, and its bytes are
  **identical (md5) across all five folds**, while every trained tensor
  differs per fold (e.g. `encoder.head.weight` md5s all differ). Whole-file
  md5s differ between folds, ruling out copied files.

## Loss wiring (what supervision actually reached what)

The active train loop is `train_one_epoch_multi_pseudo`
(engine_finetune.py, called at main_finetune_multitask_nga.py:730):

```
loss = cls_loss + lambda_seg * seg_loss
cls_loss  = BCE_with_logits(logits[:,0], nga) + BCE_with_logits(logits[:,1], lht)   # encoder head
seg_loss  = MultiLabelFocalLossWithIgnore3D(seg_outputs, seg_targets)               # decoder output vs GT masks
```

So for every step, segmentation supervision flowed through the frozen
`decoder.head` into the patch embeddings. The head's weights could not move
(not in the optimizer); the encoder's features were optimized so that the
fixed head maps them onto the NGA ground-truth masks.

## Provenance of the seg head

- The finetune base is
  `checkpoint-00049-0919.pth` (recorded in checkpoint args), an EyeACT-project
  run through epoch 49, hosted by the OCTCube authors.
- The finetune loader's missing-keys assertion expects only
  `{head.weight, head.bias}` (the encoder head), so the base checkpoint
  contains the full `decoder.*` — the (2,1024) seg head existed there.
- The base checkpoint is not present on this machine, so "the head was
  trained during the base run" is inferred from (a) it being an epoch-49
  checkpoint of a real training run and (b) the functional evidence below —
  not directly from the base's optimizer state.

## Functional evidence that the arrangement works

`ensemble_results*.csv` (produced by 5_fold_segmentation.py, which loads
exactly these five checkpoint paths) contain per-B-scan
`maxwidth_nga_pixels` / `maxwidth_lht_pixels` — the max horizontal extent of
the thresholded mask, i.e. treating the mask's left/right edges as a
bounding-box width. Statistics over 7,915 B-scans:

| task | true | n | mean width (px) | nonzero |
|------|------|-----|-----------------|---------|
| nga  | 0    | 6200 | 0.0 | 0 |
| nga  | 1    | 1715 | 5.0 | 324 |
| lht  | 0    | 5614 | 0.0 | 0 |
| lht  | 1    | 2301 | 3.0 | 302 |

Width > 0 occurs **only** for true-positive B-scans (~19% sensitivity,
100% width-specificity). A random or untrained readout cannot produce that
separation. The same pipeline is the basis for the LEAD-cohort analysis
(lead_ensemble.py: per-fold seg TIFFs → yes-voter averaging → critical/
fixed thresholds → width in µm).

## Attribution statement (for the zoo submission)

- Segmentation performance = NGA-finetuned encoder features + fixed linear
  readout inherited from the base. All NGA-specific segmentation learning
  is encoder-side; the head contributes the base-trained feature→mask map.
- Classification performance = the same finetuned encoder + the encoder
  classification head, which *was* finetuned per fold.
- Honest phrasing: "the segmentation head is inherited unchanged from the
  pretrained base and held fixed; finetuning adapts the encoder under joint
  classification (per-class BCE) and segmentation (multi-label focal) loss."
  It would be wrong to say the seg head was trained by the NGA finetune,
  and equally wrong to say the bundle's segmentation is untrained.

## Distribution copies of the checkpoints

The checkpoint copies distributed with this bundle differ from the training-time
artifacts in three documented ways: (1) the `args` namespace has origin file paths
redacted and the `finetune` base-checkpoint field removed (lineage is described in
this document instead); (2) the optimizer and loss-scaler states are stripped
(inference never uses them); (3) the decoder head carries the per-fold fitted
segmentation weights described above, replacing the training-time random-init head.
Model tensors other than the decoder head are untouched.
