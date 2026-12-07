"""Standalone visualization for the bundle's localization output.

Reads the ensemble segmentation TIFF written by the inference config
(``eval/<volume>_seg.tiff``: channels [nga, lht], pages = B-scans) plus the
input ``.vol`` file, and renders overlay PNGs: for each class, the predicted
bounding rectangle (largest connected component of the thresholded probability
map, at the paper's display cutoffs) drawn on the B-scan the model saw.

Usage:
    python scripts/visualize.py --vol /path/to/volume.vol \
        [--tiff eval/volume_seg.tiff] [--out eval] \
        [--threshold-nga 0.20] [--threshold-lht 0.17] [--slices 4]

Only matplotlib, numpy and tifffile are required (no GPU, no model weights).
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from scipy import ndimage  # noqa: E402

DISPLAY_CUTOFFS = {"nga": 0.20, "lht": 0.17}
CLASS_NAMES = ("nga", "lht")


def largest_component_bbox(mask):
    """Horizontal extent + row extent of the largest connected component."""
    if not mask.any():
        return None
    labels, n = ndimage.label(mask)
    best, best_span = 0, None
    for cid in range(1, n + 1):
        ys, xs = np.where(labels == cid)
        span = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
        if span > best:
            best = span
            best_span = (xs.min(), xs.max(), ys.min(), ys.max())
    return best_span


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vol", required=True, help="input .vol used for inference")
    ap.add_argument("--tiff", default=None,
                    help="ensemble seg TIFF (default: eval/<vol-stem>_seg.tiff)")
    ap.add_argument("--out", default="eval", help="output directory for the overlay PNG")
    ap.add_argument("--threshold-nga", type=float, default=DISPLAY_CUTOFFS["nga"])
    ap.add_argument("--threshold-lht", type=float, default=DISPLAY_CUTOFFS["lht"])
    ap.add_argument("--slices", type=int, default=4,
                    help="B-scans to render per class (highest predicted area)")
    args = ap.parse_args()

    import nga_preprocess

    stem = os.path.splitext(os.path.basename(args.vol))[0]
    tiff = args.tiff or os.path.join("eval", f"{stem}_seg.tiff")
    probs = tifffile.imread(tiff).astype(np.float32) / 255.0  # (2, D, H, W)
    assert probs.shape[0] == 2, f"expected 2 channels [nga, lht], got {probs.shape}"
    thresholds = (args.threshold_nga, args.threshold_lht)

    bscans = nga_preprocess.preprocess_vol(args.vol)[0].numpy()  # (48, H, W) in [0, 1]

    out_png = os.path.join(args.out, f"{stem}_overlay.png")
    os.makedirs(args.out, exist_ok=True)

    fig, axes = plt.subplots(len(CLASS_NAMES), args.slices + 1,
                             figsize=(3.2 * (args.slices + 1), 3.2 * len(CLASS_NAMES)))
    for c, name in enumerate(CLASS_NAMES):
        prob_c = probs[c]
        mask_c = prob_c > thresholds[c]
        areas = mask_c.reshape(mask_c.shape[0], -1).sum(axis=1)
        top = np.argsort(-areas)[:args.slices]
        ax_heat = axes[c][0]
        ax_heat.plot(np.arange(prob_c.shape[0]), prob_c.max(axis=(1, 2)), color="tab:orange")
        ax_heat.axhline(thresholds[c], color="gray", linestyle="--", linewidth=0.8)
        ax_heat.set_title(f"{name} max prob per B-scan", fontsize=9)
        ax_heat.set_xlabel("B-scan")
        ax_heat.set_ylabel("max prob")
        ax_heat.set_ylim(0, 1)
        for k, sl in enumerate(sorted(top)):
            ax = axes[c][k + 1]
            ax.imshow(bscans[sl], cmap="gray", vmin=0, vmax=1)
            span = largest_component_bbox(mask_c[sl])
            if span:
                x0, x1, y0, y1 = span
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0 + 1, y1 - y0 + 1,
                                           fill=False, edgecolor="lime", linewidth=1.6))
                w_um = (x1 - x0 + 1) * 22.5
                ax.set_title(f"{name} sl {sl}: {w_um:.0f} um", fontsize=9)
            else:
                ax.set_title(f"{name} sl {sl}: below cutoff", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    print(f"overlay saved to {out_png}")


if __name__ == "__main__":
    main()
