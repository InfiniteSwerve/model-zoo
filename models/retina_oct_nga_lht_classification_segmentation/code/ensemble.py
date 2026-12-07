# Bundle ensemble: 5-fold CV protocol, verbatim from 5_fold_segmentation.py
# ensemble_volume() (lines 236-280):
#   - Per class (nga=ch0, lht=ch1, N_CLS=2): prob = sigmoid(cls_logit) per fold
#     (independent binary logits, NOT softmax); vote = prob > 0.5;
#     majority = >=3/5 yes.
#   - Segmentation: per-class channel logits averaged over THAT class's
#     yes-voting models only; None when no majority.
# Per-fold confidences are kept so parity can be checked fold-by-fold
# against nga_lht_final_predictions_1.csv.

import torch

VOTE_THRESHOLD = 3  # of 5
CLS_THRESHOLD = 0.5  # per-model binary vote threshold
CLASS_NAMES = ("nga", "lht")


class FoldEnsemble:
    def __init__(self, models: list):
        assert len(models) == 5, f"expected 5 fold models, got {len(models)}"
        self.models = models

    @torch.no_grad()
    def forward_vol(self, x: torch.Tensor):
        """x: (1, 1, num_frames, H, W). Returns per-fold + ensemble outputs."""
        per_fold_logits, seg_logits = [], []
        for m in self.models:
            m.eval()
            cls_logits, _cls_emb, seg = m(x)
            per_fold_logits.append(cls_logits[0])  # (2,)
            seg_logits.append(seg[0])  # (2, D, H, W)

        out = {"has_positive": False}
        for cls_idx, name in enumerate(CLASS_NAMES):
            probs = [torch.sigmoid(l[cls_idx]).item() for l in per_fold_logits]
            votes = [p > CLS_THRESHOLD for p in probs]
            majority = sum(votes) >= VOTE_THRESHOLD
            ens_seg = None
            if majority:
                out["has_positive"] = True
                yes_idx = [i for i, v in enumerate(votes) if v]
                ens_seg = torch.stack([seg_logits[i][cls_idx] for i in yes_idx]).mean(dim=0)

            out[name] = {
                "cls_probs": probs,  # [5] per-fold sigmoid probs
                "votes": votes,  # [5] bool
                "majority_yes": majority,
                "ensemble_seg": ens_seg,  # (D, H, W) averaged logits, or None
                "per_model_seg": [s[cls_idx] for s in seg_logits],
            }
        return out
