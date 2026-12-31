import json
import os

import numpy as np
import tifffile


def run_inference_and_save(out, output_dir, input_vol_path, display_cutoffs):
    """Save the outputs of a 5-fold ensemble run.

    Writes the ensemble segmentation maps to ``<output_dir>/<volume>_seg.tiff``
    (multi-page TIFF, channels = [nga, lht], pages = B-scans, uint8) and the
    classification summary (per-fold probabilities and majority decision per
    class) to ``<output_dir>/<volume>_cls.json``; the same summary is printed to
    stdout. The ensemble segmentation maps are already probability maps (each
    fold's decoder logits passed through sigmoid and combined by a per-pixel lower
    median over the yes-voting folds), so clipping to [0, 1] is only a safeguard before uint8 conversion.

    Args:
        out (dict): Ensemble output dict from ``FoldEnsemble.forward_vol``.
        output_dir (str): Directory for the saved artifacts; created if missing.
        input_vol_path (str): Path of the source .vol file, used for the output
            file names; may be empty, in which case "volume" is used.
        display_cutoffs (dict): Per-class display cutoffs, ``{"nga": float,
            "lht": float}``, printed with the saved output paths.

    Returns:
        dict: The ensemble output dict that was saved.
    """
    os.makedirs(output_dir, exist_ok=True)
    vol_id = os.path.splitext(os.path.basename(input_vol_path))[0] if input_vol_path else "volume"
    if "shape" in out:
        shape = tuple(out["shape"])
    else:
        ref = next(
            (out[name]["ensemble_seg"] for name in ("nga", "lht") if out[name]["ensemble_seg"] is not None), None
        )
        shape = tuple(ref.shape) if ref is not None else (48, 256, 256)
    seg = np.stack(
        [
            (
                np.clip(out[name]["ensemble_seg"].float().cpu().numpy(), 0.0, 1.0)
                if out[name]["ensemble_seg"] is not None
                else np.zeros(shape, dtype=np.float32)
            )
            for name in ("nga", "lht")
        ]
    )
    seg_u8 = (seg * 255).astype(np.uint8)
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
    seg_path = os.path.join(output_dir, f"{vol_id}_seg.tiff")
    print(
        f"segmentation maps saved to {seg_path} "
        f"(channels [nga, lht], display cutoffs nGA {display_cutoffs['nga']:.3f} / "
        f"LHyperT {display_cutoffs['lht']:.3f})"
    )
    print(f"classification summary saved to {cls_path}")
    return out
