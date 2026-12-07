"""Standalone visualization for the bundle's localization output.

Reads the ensemble segmentation TIFF written by the inference config
(``eval/<volume>_seg.tiff``: channels [nga, lht], pages = B-scans) plus the
input ``.vol`` file. For every B-scan whose probability meets the display
cutoff, writes an overlay PNG to ``outputs/<volume>/<mode>/bscan_<index>.png``
(``<mode>`` is ``bbox`` or ``heatmap``, so the two modes never overwrite each
other): both classes drawn on the same B-scan -- nGA in green, LHT in red --
as bounding boxes generated from the thresholded probability maps.

The mode-independent confidence profile is always written to
``outputs/<volume>/profile.png``; the computed bounding boxes are also
written in machine-readable form to ``outputs/<volume>/localization.csv``.
When the inference run's ``<volume>_cls.json`` sits next to the seg TIFF,
the classification verdict is added to the profile title.

Options: ``--heatmap`` renders probability heatmaps instead of bounding boxes
(no boxes drawn); ``--grid`` additionally renders one multi-panel overview in
the current mode's style (``<mode>/grid.png``); ``--no-bbox`` hides the boxes
in bbox mode.

Only matplotlib, numpy, tifffile and scipy are required (no GPU, no model
weights). By default the seg TIFF is read from ``<bundle-root>/eval`` and
outputs are written under ``<bundle-root>/visualizations``; ``--tiff`` and
``--out`` override.
"""

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from scipy import ndimage  # noqa: E402

DISPLAY_CUTOFFS = {"nga": 0.20, "lht": 0.17}
CLASS_NAMES = ("nga", "lht")
CLASS_COLORS = ("lime", "red")
LATERAL_UM_PER_PIXEL = 22.5
BUNDLE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def largest_component_bbox(mask):
    """Find the bounding box of the largest connected component in a mask.

    Args:
        mask (np.ndarray): Boolean mask of shape (H, W).

    Returns:
        tuple: (x0, x1, y0, y1) pixel coordinates, or None when the mask is
            empty.
    """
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


def render_slice(ax, bscan, class_probs, thresholds, args, overlay=True, boxes=None):
    """Draw one B-scan panel: grayscale image plus the enabled overlays.

    Overlays are probability heatmaps in heatmap mode, or bounding boxes in
    bbox mode, and are drawn only when ``overlay`` is True.

    Args:
        ax (matplotlib.axes.Axes): Target axes.
        bscan (np.ndarray): Preprocessed B-scan image of shape (H, W) in [0, 1].
        class_probs (tuple): Per-class probability maps (nga, lht), each (H, W).
        thresholds (tuple): Per-class display thresholds (nga, lht).
        args (argparse.Namespace): Parsed CLI options (uses the heatmap and
            no_bbox flags).
        overlay (bool): Whether to draw overlays. Defaults to True.
        boxes (dict): Optional precomputed per-class bounding boxes keyed by
            class name, so callers that already computed them avoid the work;
            computed from the thresholded probability maps when None.
            Defaults to None.
    """
    ax.imshow(bscan, cmap="gray", vmin=0, vmax=1)
    if not overlay:
        ax.set_xticks([])
        ax.set_yticks([])
        return
    title_bits = []
    for c, name in enumerate(CLASS_NAMES):
        color = CLASS_COLORS[c]
        prob_sl = class_probs[c]
        threshold = thresholds[c]
        if args.heatmap:
            heat = np.ma.masked_less(prob_sl, threshold)
            ax.imshow(heat, cmap="Greens" if c == 0 else "Reds", alpha=0.45)
        if not args.heatmap and not args.no_bbox:
            box = boxes.get(name) if boxes is not None else largest_component_bbox(prob_sl > threshold)
            if box:
                x0, x1, y0, y1 = box
                ax.add_patch(
                    plt.Rectangle((x0, y0), x1 - x0 + 1, y1 - y0 + 1, fill=False, edgecolor=color, linewidth=1.6)
                )
                title_bits.append(f"{name} {(x1 - x0 + 1) * LATERAL_UM_PER_PIXEL:.0f} um")
    if title_bits:
        ax.set_title(", ".join(title_bits), fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vol", required=True, help="input .vol used for inference")
    ap.add_argument("--tiff", default=None, help="ensemble seg TIFF (default: <bundle-root>/eval/<vol-stem>_seg.tiff)")
    ap.add_argument(
        "--cls",
        default=None,
        help="classification summary JSON written by the inference run "
        "(default: <tiff-dir>/<vol-stem>_cls.json; the verdict is omitted when absent)",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="base output directory (default: <bundle-root>/visualizations); overlays land in "
        "<out>/<vol-stem>/<mode>/, the profile in <out>/<vol-stem>/",
    )
    ap.add_argument("--threshold-nga", type=float, default=DISPLAY_CUTOFFS["nga"])
    ap.add_argument("--threshold-lht", type=float, default=DISPLAY_CUTOFFS["lht"])
    ap.add_argument("--heatmap", action="store_true", help="render probability heatmaps instead of bounding boxes")
    ap.add_argument("--no-bbox", action="store_true", help="hide the bounding boxes in bbox mode")
    ap.add_argument("--grid", action="store_true", help="also render one multi-panel overview figure")
    ap.add_argument("--slices", type=int, default=4, help="panels in the overview figure (default 4)")
    args = ap.parse_args()

    import nga_preprocess

    stem = os.path.splitext(os.path.basename(args.vol))[0]
    tiff = args.tiff or os.path.join(BUNDLE_ROOT, "eval", f"{stem}_seg.tiff")
    probs = tifffile.imread(tiff).astype(np.float32) / 255.0  # (2, D, H, W)
    assert probs.shape[0] == 2, f"expected 2 channels [nga, lht], got {probs.shape}"
    thresholds = (args.threshold_nga, args.threshold_lht)
    masks = [probs[c] > thresholds[c] for c in range(2)]
    bscans = nga_preprocess.preprocess_vol(args.vol)[0].numpy()  # (48, H, W) in [0, 1]

    meets = masks[0].reshape(masks[0].shape[0], -1).any(axis=1) | masks[1].reshape(masks[1].shape[0], -1).any(axis=1)
    qualifying = np.where(meets)[0]

    out_dir = args.out or os.path.join(BUNDLE_ROOT, "visualizations")
    vol_dir = os.path.join(out_dir, stem)
    mode_dir = os.path.join(vol_dir, "heatmap" if args.heatmap else "bbox")
    os.makedirs(mode_dir, exist_ok=True)
    boxes_by_slice = {}
    csv_rows = []
    for sl in qualifying:
        slice_boxes = {}
        for c, name in enumerate(CLASS_NAMES):
            box = largest_component_bbox(masks[c][sl])
            slice_boxes[name] = box
            if box:
                x0, x1, y0, y1 = box
                csv_rows.append(
                    [
                        stem,
                        int(sl),
                        name,
                        x0,
                        x1,
                        y0,
                        y1,
                        x1 - x0 + 1,
                        round((x1 - x0 + 1) * LATERAL_UM_PER_PIXEL, 1),
                        round(float(probs[c][sl].max()), 4),
                    ]
                )
        boxes_by_slice[sl] = slice_boxes
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8))
        render_slice(axes[0], bscans[sl], (probs[0][sl], probs[1][sl]), thresholds, args, overlay=False)
        axes[0].set_title("B-scan", fontsize=9)
        render_slice(axes[1], bscans[sl], (probs[0][sl], probs[1][sl]), thresholds, args, boxes=slice_boxes)
        axes[1].set_title("localization", fontsize=9)
        fig.tight_layout()
        out_png = os.path.join(mode_dir, f"bscan_{sl:02d}.png")
        fig.savefig(out_png, dpi=110)
        plt.close(fig)
    print(f"{len(qualifying)} B-scans meet the threshold; overlays in {mode_dir}")

    csv_path = os.path.join(vol_dir, "localization.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["volume", "bscan", "class", "x0_px", "x1_px", "y0_px", "y1_px", "width_px", "width_um", "max_prob"]
        )
        writer.writerows(csv_rows)
    print(f"{len(csv_rows)} bounding boxes written to {csv_path}")

    cls_path = args.cls or os.path.join(os.path.dirname(tiff), f"{stem}_cls.json")
    cls_summary = {}
    verdict_bits = []
    if os.path.isfile(cls_path):
        with open(cls_path) as f:
            cls_summary = json.load(f)
    for name in CLASS_NAMES:
        entry = cls_summary.get(name) if isinstance(cls_summary, dict) else None
        if not entry:
            continue
        fold_probs = entry.get("per_fold_probs") or []
        if fold_probs:
            mean_p = sum(fold_probs) / len(fold_probs)
            verdict_bits.append(f"{name} {'yes' if entry.get('majority_yes') else 'no'} (mean {mean_p:.2f})")
    if verdict_bits:
        print("classification (majority vote): " + "; ".join(verdict_bits))

    # per-B-scan confidence profile for both classes
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for c, name in enumerate(CLASS_NAMES):
        color = "limegreen" if c == 0 else "red"
        ax.plot(
            np.arange(probs.shape[1]),
            probs[c].max(axis=(1, 2)),
            color=color,
            label=f"{name} (cutoff {thresholds[c]:.2f})",
        )
        ax.axhline(thresholds[c], color=color, linestyle="--", linewidth=0.8)
    ax.set_xlabel("B-scan")
    ax.set_ylabel("max prob")
    ax.set_ylim(0, 1)
    profile_title = "per-B-scan segmentation confidence (above cutoff = overlay written)"
    if verdict_bits:
        profile_title += "\n" + "; ".join(verdict_bits)
    ax.set_title(profile_title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(vol_dir, "profile.png"), dpi=110)
    plt.close(fig)
    print(f"profile saved to {os.path.join(vol_dir, 'profile.png')}")

    if args.grid:
        above = np.where(meets)[0]
        if len(above):
            picks = np.unique(np.linspace(above[0], above[-1], min(args.slices, len(above))).astype(int))
        else:
            picks = []
        fig, axes = plt.subplots(1, max(len(picks), 1), figsize=(4.0 * max(len(picks), 1), 4.2))
        axes = np.atleast_1d(axes)
        for ax, sl in zip(axes, picks):
            render_slice(ax, bscans[sl], (probs[0][sl], probs[1][sl]), thresholds, args, boxes=boxes_by_slice.get(sl))
        fig.tight_layout()
        grid_png = os.path.join(mode_dir, "grid.png")
        fig.savefig(grid_png, dpi=110)
        plt.close(fig)
        print(f"overview: {grid_png}")


if __name__ == "__main__":
    main()
