"""Standalone visualization for the bundle's localization output.

Reads the ensemble segmentation TIFF written by the inference config
(``eval/<volume>_seg.tiff``: channels [nga, lht], pages = B-scans) plus the
input ``.vol`` file, and renders overlay panels: for each selected B-scan, the
nGA (green) and LHT (red) localizations drawn on the B-scan the model saw --
as bounding boxes generated from the thresholded probability maps and/or as
probability heatmaps.

Usage:
    python scripts/visualize.py --vol /path/to/volume.vol \
        [--tiff eval/volume_seg.tiff] [--out eval] \
        [--threshold-nga 0.20] [--threshold-lht 0.17] [--slices 4] \
        [--heatmap] [--no-bbox]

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
CLASS_COLORS = {"nga": "lime", "lht": "red"}


def largest_component_bbox(mask):
    """Bounding box (x0, x1, y0, y1) of the largest connected component."""
    if not mask.any():
        return None
    labels, n = ndimage.label(mask)
    best, best_box = 0, None
    for cid in range(1, n + 1):
        ys, xs = np.where(labels == cid)
        area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
        if area > best:
            best = area
            best_box = (xs.min(), xs.max(), ys.min(), ys.max())
    return best_box


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vol", required=True, help="input .vol used for inference")
    ap.add_argument("--tiff", default=None,
                    help="ensemble seg TIFF (default: eval/<vol-stem>_seg.tiff)")
    ap.add_argument("--out", default="eval", help="output directory for the overlay PNG")
    ap.add_argument("--threshold-nga", type=float, default=DISPLAY_CUTOFFS["nga"])
    ap.add_argument("--threshold-lht", type=float, default=DISPLAY_CUTOFFS["lht"])
    ap.add_argument("--slices", type=int, default=4,
                    help="B-scans to render (spread across the above-cutoff span)")
    ap.add_argument("--heatmap", action="store_true",
                    help="overlay the class probability heatmaps on the B-scans")
    ap.add_argument("--no-bbox", action="store_true",
                    help="hide the bounding boxes generated from the segmentation")
    args = ap.parse_args()

    import nga_preprocess

    stem = os.path.splitext(os.path.basename(args.vol))[0]
    tiff = args.tiff or os.path.join("eval", f"{stem}_seg.tiff")
    probs = tifffile.imread(tiff).astype(np.float32) / 255.0  # (2, D, H, W)
    assert probs.shape[0] == 2, f"expected 2 channels [nga, lht], got {probs.shape}"
    thresholds = (args.threshold_nga, args.threshold_lht)
    masks = [probs[c] > thresholds[c] for c in range(2)]

    bscans = nga_preprocess.preprocess_vol(args.vol)[0].numpy()  # (48, H, W) in [0, 1]

    # spread the panels across the union of both classes' above-cutoff spans
    above = set()
    for mask_c in masks:
        above.update(np.where(mask_c.reshape(mask_c.shape[0], -1).sum(axis=1) > 0)[0])
    if above:
        above = sorted(above)
        slices = list(np.unique(np.linspace(above[0], above[-1], args.slices).astype(int)))
    else:
        areas = np.stack([m.reshape(m.shape[0], -1).sum(axis=1) for m in masks]).sum(axis=0)
        slices = list(np.argsort(-areas)[:args.slices])

    out_png = os.path.join(args.out, f"{stem}_overlay.png")
    os.makedirs(args.out, exist_ok=True)

    fig, axes = plt.subplots(1, len(slices) + 1,
                             figsize=(3.4 * (len(slices) + 1), 3.4))
    ax_prof = axes[0]
    for c, name in enumerate(CLASS_NAMES):
        ax_prof.plot(np.arange(probs.shape[1]), probs[c].max(axis=(1, 2)),
                     color="lime" if c == 0 else "red", label=name)
    ax_prof.axhline(thresholds[0], color="gray", linestyle="--", linewidth=0.8)
    ax_prof.axhline(thresholds[1], color="gray", linestyle=":", linewidth=0.8)
    ax_prof.set_title("max prob per B-scan", fontsize=9)
    ax_prof.set_xlabel("B-scan")
    ax_prof.set_ylabel("max prob")
    ax_prof.set_ylim(0, 1)
    ax_prof.legend(fontsize=7)

    for k, sl in enumerate(slices):
        ax = axes[k + 1]
        ax.imshow(bscans[sl], cmap="gray", vmin=0, vmax=1)
        title_bits = []
        for c, name in enumerate(CLASS_NAMES):
            color = "lime" if c == 0 else "red"
            if args.heatmap:
                heat = np.ma.masked_less(probs[c][sl], thresholds[c])
                ax.imshow(heat, cmap="Greens" if c == 0 else "Reds", alpha=0.45)
            if not args.no_bbox:
                box = largest_component_bbox(masks[c][sl])
                if box:
                    x0, x1, y0, y1 = box
                    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0 + 1, y1 - y0 + 1,
                                               fill=False, edgecolor=color, linewidth=1.6))
                    w_um = (x1 - x0 + 1) * 22.5
                    title_bits.append(f"{name} {w_um:.0f} um")
        ax.set_title(f"B-scan {sl}" + (": " + ", ".join(title_bits) if title_bits else ""),
                     fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    print(f"overlay saved to {out_png}")


if __name__ == "__main__":
    main()
