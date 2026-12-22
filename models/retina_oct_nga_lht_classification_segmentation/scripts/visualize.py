import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from scipy import ndimage  # noqa: E402

VARIANT_CUTOFFS = {
    "model_250": {"nga": 0.222, "lht": 0.217},
    "model_125": {"nga": 0.219, "lht": 0.209},
}
CLASS_NAMES = ("nga", "lht")
CLASS_COLORS = ("lime", "red")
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
    if n == 0:
        return None
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    cid = int(counts.argmax())
    y_slice, x_slice = ndimage.find_objects(labels)[cid - 1]
    return (x_slice.start, x_slice.stop - 1, y_slice.start, y_slice.stop - 1)


def render_slice(ax, bscan, class_probs, thresholds, args, overlay=True, boxes=None):
    """Draw one B-scan panel: grayscale image plus the enabled overlays.

    Overlays are score heatmaps in heatmap mode, or bounding boxes in bbox
    mode, and are drawn only when ``overlay`` is True.

    Args:
        ax (matplotlib.axes.Axes): Target axes.
        bscan (np.ndarray): Preprocessed B-scan image of shape (H, W) in [0, 1].
        class_probs (tuple): Per-class decoder maps (nga, lht), each (H, W).
        thresholds (tuple): Per-class display thresholds (nga, lht).
        args (argparse.Namespace): Parsed CLI options (uses the heatmap and
            no_bbox flags).
        overlay (bool): Whether to draw overlays. Defaults to True.
        boxes (dict): Optional precomputed per-class bounding boxes keyed by
            class name, computed from the thresholded decoder maps when None. Defaults to None.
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
                title_bits.append(f"{name} {(x1 - x0 + 1) * args.um_per_px:.0f} um")
    if title_bits:
        ax.set_title(", ".join(title_bits), fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser(description="Render the bundle's localization output overlays for one volume.")
    ap.add_argument("--vol", required=True, help="input .vol used for inference")
    ap.add_argument(
        "--bundle_root",
        default=BUNDLE_ROOT,
        help="bundle directory used to resolve default eval/ TIFF and visualization paths "
        "(default: the bundle directory containing this script)",
    )
    ap.add_argument(
        "--tiff", default=None, help="ensemble seg TIFF (default: <bundle_root>/eval/<variant>/<vol-stem>_seg.tiff)"
    )
    ap.add_argument(
        "--variant",
        choices=("model_250", "model_125"),
        default="model_250",
        help="which inference variant's eval output to read (default: model_250)",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="base output directory (default: <bundle_root>/visualizations); overlays land in "
        "<out>/<vol-stem>/<mode>/, the profile in <out>/<vol-stem>/",
    )
    ap.add_argument(
        "--preprocess",
        choices=("bilinear", "trilinear"),
        default=None,
        help="override the preprocessing used for the displayed B-scans; by "
        "default it follows --variant (model_250: bilinear slice handling, "
        "model_125: trilinear whole-volume resize)",
    )
    ap.add_argument(
        "--threshold-nga",
        type=float,
        default=None,
        help="display cutoff for nGA overlays (default follows --variant: 0.222 for model_250, 0.219 for model_125)",
    )
    ap.add_argument(
        "--threshold-lht",
        type=float,
        default=None,
        help="display cutoff for LHyperT overlays (default follows --variant: 0.217 for model_250, 0.209 for model_125)",
    )
    ap.add_argument("--heatmap", action="store_true", help="render score heatmaps instead of bounding boxes")
    ap.add_argument("--no-bbox", action="store_true", help="hide the bounding boxes in bbox mode")
    ap.add_argument("--grid", action="store_true", help="also render one multi-panel overview figure")
    ap.add_argument("--slices", type=int, default=4, help="panels in the overview figure (default 4)")
    args = ap.parse_args()

    bundle_root = os.path.abspath(args.bundle_root)
    if __package__ in (None, ""):
        import sys

        if bundle_root not in sys.path:
            sys.path.insert(0, bundle_root)
    from scripts import nga_preprocess

    stem = os.path.splitext(os.path.basename(args.vol))[0]
    if args.tiff:
        tiff = args.tiff if os.path.isabs(args.tiff) else os.path.join(bundle_root, args.tiff)
    else:
        tiff = os.path.join(bundle_root, "eval", args.variant, f"{stem}_seg.tiff")
    probs = tifffile.imread(tiff).astype(np.float32) / 255.0  # (2, D, H, W)
    assert probs.shape[0] == 2, f"expected 2 channels [nga, lht], got {probs.shape}"
    cutoffs = VARIANT_CUTOFFS[args.variant]
    threshold_nga = cutoffs["nga"] if args.threshold_nga is None else args.threshold_nga
    threshold_lht = cutoffs["lht"] if args.threshold_lht is None else args.threshold_lht
    thresholds = (threshold_nga, threshold_lht)
    masks = [probs[c] > thresholds[c] for c in range(2)]
    preprocess = args.preprocess or ("trilinear" if args.variant == "model_125" else "bilinear")
    vol_file = nga_preprocess.VolFile(args.vol)
    volume = vol_file.oct
    if preprocess == "trilinear":
        bscans = nga_preprocess.preprocess_vol_trilinear(
            args.vol, nga_preprocess.NUM_FRAMES, nga_preprocess.INPUT_SIZE, volume=volume
        )[0].numpy()
    else:
        bscans = nga_preprocess.preprocess_vol(args.vol, volume=volume)[0].numpy()  # (48, H, W) in [0, 1]

    header = vol_file.file_header
    um_per_px = header["scaleX"] * 1000.0 * header["octSizeX"] / bscans.shape[-1]
    args.um_per_px = um_per_px

    meets = masks[0].reshape(masks[0].shape[0], -1).any(axis=1) | masks[1].reshape(masks[1].shape[0], -1).any(axis=1)
    qualifying = np.where(meets)[0]

    out_dir = args.out or os.path.join(bundle_root, "visualizations")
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
                        round((x1 - x0 + 1) * args.um_per_px, 1),
                        round(float(probs[c][sl].max()), 4),
                    ]
                )
        boxes_by_slice[sl] = slice_boxes
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8))
        render_slice(axes[0], bscans[sl], (probs[0][sl], probs[1][sl]), thresholds, args, overlay=False)
        axes[0].set_title("B-scan", fontsize=9)
        render_slice(axes[1], bscans[sl], (probs[0][sl], probs[1][sl]), thresholds, args, boxes=slice_boxes)
        width_title = axes[1].get_title()
        axes[1].set_title("localization" + (", " + width_title if width_title else ""), fontsize=9)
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
    ax.set_title("per-B-scan segmentation confidence (above cutoff = overlay written)")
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
