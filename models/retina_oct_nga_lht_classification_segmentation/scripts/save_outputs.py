import json
import os

import numpy as np
import tifffile


def run_inference_and_save(ensemble, input_tensor, output_dir, input_vol_path):
    """Run the 5-fold ensemble on one input volume and save its outputs.

    Writes the ensemble segmentation maps to
    ``<output_dir>/<volume>_seg.tiff`` (multi-page TIFF, channels = [nga, lht],
    pages = B-scans, uint8) and the classification summary (per-fold
    probabilities and majority decision per class) to
    ``<output_dir>/<volume>_cls.json``; the same summary is printed to stdout.
    The segmentation decoder outputs are least-squares occupancy fits already on
    a 0-1 scale, so they are clipped (not passed through a sigmoid) before
    uint8 conversion.

    Args:
        ensemble (scripts.ensemble.FoldEnsemble): The loaded 5-fold ensemble.
        input_tensor (torch.Tensor): Preprocessed input of shape
            (1, 1, num_frames, H, W).
        output_dir (str): Directory for the saved artifacts; created if missing.
        input_vol_path (str): Path of the source .vol file, used for the output
            file names; may be empty, in which case "volume" is used.

    Returns:
        dict: The ensemble output dict as returned by
            FoldEnsemble.forward_vol.
    """
    os.makedirs(output_dir, exist_ok=True)
    out = ensemble.forward_vol(input_tensor)
    vol_id = os.path.splitext(os.path.basename(input_vol_path))[0] if input_vol_path else "volume"
    shape = tuple(input_tensor.shape[-3:])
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
    print(
        f"segmentation maps saved to {os.path.join(output_dir, f'{vol_id}_seg.tiff')} "
        f"(channels [nga, lht], display cutoffs nGA 0.222 / LHT 0.217)"
    )
    print(f"classification summary saved to {cls_path}")
    return out
