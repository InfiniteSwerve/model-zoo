# Bundle preprocessing: raw .vol -> model input tensor.
# Mirrors util/NGADataset.py NGAEvalDataset3D.__getitem__ + the eval transform
# used by 5_fold_segmentation.py (INTERP_MODE="bilinear" -> FilterReshapeLargerSlices
# in util/PatientDataset.py), exactly:
#   1. VolFile(path).oct  -> (D, H=496, W=1024) uint8
#   2. per-volume min-max normalize to [0, 1] float
#   3. channel dim -> (1, D, H, W)
#   4. slice handling to num_frames=48 (verbatim FilterReshapeLargerSlices):
#        D == 49        -> drop last slice
#        D > num_frames -> linspace index subsample
#        D < num_frames -> repeat last frame to pad  (NOTE: original hardcodes 48)
#   5. spatial F.interpolate to (input_size, input_size), bilinear
# Parity constants from 5_fold_segmentation.py: NUM_FRAMES=48, INPUT_SIZE=256,
# COLOR_MODE="gray", N_CLS=2. NormalizeIntensityd is NOT in this path.
# If a run's args.txt says trilinear instead, use preprocess_vol_trilinear.

import torch
import torch.nn.functional as F
from util_shim.OCTtoNumpy import VolFile

NUM_FRAMES = 48
INPUT_SIZE = 256


def load_volume(path: str) -> torch.Tensor:
    """(D, H, W) raw uint8 OCT volume from a Heidelberg .vol file."""
    return VolFile(path).oct


def normalize_minmax(volume) -> torch.Tensor:
    volume = (volume - volume.min()) / (volume.max() - volume.min())
    return torch.as_tensor(volume, dtype=torch.float32)


def select_slices(volume: torch.Tensor, num_frames: int = NUM_FRAMES) -> torch.Tensor:
    """Verbatim FilterReshapeLargerSlices slice logic (depth axis only)."""
    d = volume.shape[1]  # (1, D, H, W)
    if d == 49:
        volume = volume[:, :48]
    elif d > num_frames:
        indices = torch.linspace(0, d - 1, num_frames).long()
        volume = volume[:, indices]
    elif d < num_frames:
        rpeats = 48 - d  # original hardcodes 48 here, not self.num_frames
        backend = torch.repeat_interleave(volume[:, -1:], rpeats, dim=1)
        volume = torch.cat([volume, backend], dim=1)
    assert volume.shape[1] == num_frames, f"expected {num_frames} frames, got {volume.shape[1]}"
    return volume


def preprocess_vol(
    path: str, num_frames: int = NUM_FRAMES, input_size: int = INPUT_SIZE, normalize: bool = False
) -> torch.Tensor:
    """Full preprocessing -> (1, num_frames, input_size, input_size) float tensor.

    normalize=True applies MONAI NormalizeIntensityd(subtrahend=0.25, divisor=0.25)
    semantics: (x - 0.25) / 0.25 == x*4 - 1 on the min-max-scaled volume.
    """
    volume = normalize_minmax(load_volume(path)).unsqueeze(0)  # (1, D, H, W)
    volume = select_slices(volume, num_frames)
    if normalize:
        volume = volume * 4.0 - 1.0
    volume = F.interpolate(volume.float(), size=(input_size, input_size), mode="bilinear")
    return volume


def preprocess_vol_trilinear(path: str, num_frames: int, input_size: int) -> torch.Tensor:
    """Alternative used by trilinear-trained runs: monai Resized trilinear
    over the whole volume. Only use if the winning run's args say so."""
    from monai.transforms import Compose, Resized

    volume = normalize_minmax(load_volume(path)).unsqueeze(0)
    out = Compose(
        [Resized(keys=["pixel_values"], spatial_size=(num_frames, input_size, input_size), mode="trilinear")]
    )({"pixel_values": volume})
    return out["pixel_values"]
