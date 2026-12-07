"""5-fold ensemble over the bundle's fold models.

Per class (nga = channel 0, lht = channel 1): the classification probability
is sigmoid(cls_logit) per fold (independent binary logits, not softmax), the
vote is prob > 0.5, and the majority decision is >= 3/5 yes. Segmentation:
per-class channel logits averaged over that class's yes-voting folds only;
None when no majority. Per-fold probabilities are kept in the output so
results can be inspected fold by fold.
"""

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
        """Run all fold models on one volume and combine their outputs.

        Args:
            x (torch.Tensor): Input volume of shape (1, 1, num_frames, H, W).

        Returns:
            dict: A top-level ``has_positive`` bool plus, per class (``nga``,
            ``lht``): ``cls_probs`` (list of 5 per-fold sigmoid probabilities),
            ``votes`` (list of 5 bools), ``majority_yes`` (bool),
            ``ensemble_seg`` ((D, H, W) tensor of averaged logits, or None when
            no majority), and ``per_model_seg`` (list of per-fold (D, H, W)
            tensors).
        """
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
