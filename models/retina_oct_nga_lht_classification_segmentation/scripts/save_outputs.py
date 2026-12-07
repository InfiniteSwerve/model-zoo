"""Inference driver for the bundle: run the 5-fold ensemble on one input
volume, save the per-class segmentation probability maps as a multi-page TIFF,
and print the classification summary."""

import json
import os

import numpy as np
import tifffile
from scipy.special import expit as sigmoid


def run_inference_and_save(ensemble, input_tensor, output_dir, input_vol_path):
    """Run FoldEnsemble.forward_vol on the preprocessed input tensor, write
    the ensemble segmentation probability maps to <output_dir>/<volume>_seg.tiff
    (multi-page TIFF, channels = [nga, lht], pages = B-scans, uint8), and
    return the ensemble output dict."""
    os.makedirs(output_dir, exist_ok=True)
    out = ensemble.forward_vol(input_tensor)
    vol_id = os.path.splitext(os.path.basename(input_vol_path))[0] if input_vol_path else "volume"
    shape = tuple(input_tensor.shape[-3:])
    seg = np.stack(
        [
            (
                sigmoid(out[name]["ensemble_seg"].float().cpu().numpy())
                if out[name]["ensemble_seg"] is not None
                else np.zeros(shape, dtype=np.float32)
            )
            for name in ("nga", "lht")
        ]
    )
    seg_u8 = (np.clip(seg, 0.0, 1.0) * 255).astype(np.uint8)
    tifffile.imwrite(
        os.path.join(output_dir, f"{vol_id}_seg.tiff"), seg_u8, metadata={"axes": "CZYX"}, compression="deflate"
    )
    cls_summary = {
        name: {
            "per_fold_probs": [round(float(p), 4) for p in out[name]["cls_probs"]],
            "majority_yes": bool(out[name]["majority_yes"]),
        }
        for name in ("nga", "lht")
    }
    cls_path = os.path.join(output_dir, f"{vol_id}_cls.json")
    with open(cls_path, "w") as f:
        json.dump(cls_summary, f, indent=2)
    for name in ("nga", "lht"):
        probs = [round(float(p), 4) for p in out[name]["cls_probs"]]
        print(f"{name}: per-fold probs {probs}, majority " f"{'yes' if out[name]['majority_yes'] else 'no'}")
    print(
        f"segmentation maps saved to {os.path.join(output_dir, f'{vol_id}_seg.tiff')} "
        f"(channels [nga, lht], display cutoffs nGA 0.20 / LHT 0.17)"
    )
    print(f"classification summary saved to {cls_path}")
    return out
