import torch
from monai.inferers import Inferer

VOTE_THRESHOLD = 3  # of 5
CLS_THRESHOLD = 0.5  # per-model binary vote threshold
CLASS_NAMES = ("nga", "lht")


class FoldEnsemble(Inferer):
    def __init__(self, models: list):
        assert len(models) == 5, f"expected 5 fold models, got {len(models)}"
        self.models = models

    def __call__(self, inputs: torch.Tensor, network=None, *args, **kwargs):
        """Run the fold ensemble on one volume (MONAI Inferer interface)."""
        return self.forward_vol(inputs)

    @torch.no_grad()
    def forward_vol(self, x: torch.Tensor):
        """Run all fold models on one volume and combine their outputs.

        Args:
            x (torch.Tensor): Input volume of shape (1, 1, num_frames, H, W).

        Returns:
            dict: A top-level ``has_positive`` bool plus, per class (``nga``,
            ``lht``): ``cls_probs`` (list of 5 per-fold sigmoid probabilities),
            ``votes`` (list of 5 bools), ``majority_yes`` (bool),
            ``ensemble_seg`` ((D, H, W) tensor of per-pixel lower-median
            yes-voter sigmoid probabilities, or None when no majority), and ``per_model_seg``
            (list of per-fold (D, H, W) sigmoid probability tensors). ``shape``
            records the input's (D, H, W) volume shape.
        """
        per_fold_logits, seg_probs = [], []
        for m in self.models:
            m.eval()
            cls_logits, _cls_emb, seg = m(x)
            per_fold_logits.append(cls_logits[0])  # (2,)
            seg_probs.append(torch.sigmoid(seg[0]))  # (2, D, H, W) probabilities

        out = {"has_positive": False, "shape": tuple(x.shape[-3:])}
        for cls_idx, name in enumerate(CLASS_NAMES):
            probs = [torch.sigmoid(l[cls_idx]).item() for l in per_fold_logits]
            votes = [p > CLS_THRESHOLD for p in probs]
            majority = sum(votes) >= VOTE_THRESHOLD
            ens_seg = None
            if majority:
                out["has_positive"] = True
                yes_idx = [i for i, v in enumerate(votes) if v]
                # torch.median returns the lower median, which exceeds a cutoff exactly
                # when a strict majority of the yes-voting folds does. The display
                # cutoffs are calibrated on single-fold maps, so they carry over; a
                # mean would let one dissenting fold pull a pixel below them.
                ens_seg = torch.stack([seg_probs[i][cls_idx] for i in yes_idx]).median(dim=0).values

            out[name] = {
                "cls_probs": probs,  # [5] per-fold sigmoid probs
                "votes": votes,  # [5] bool
                "majority_yes": majority,
                "ensemble_seg": ens_seg,  # (D, H, W) lower-median yes-voter probabilities, or None
                "per_model_seg": [s[cls_idx] for s in seg_probs],
            }
        return out
