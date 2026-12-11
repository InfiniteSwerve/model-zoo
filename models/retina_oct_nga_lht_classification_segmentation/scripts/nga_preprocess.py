"""Preprocessing: raw .vol file -> model input tensor.

1. volFile(path).oct -> (D, H=496, W=1024) uint8
2. per-volume min-max normalize to [0, 1] float
3. channel dim -> (1, D, H, W)
4. slice handling to num_frames=48:
     D == num_frames + 1 -> drop last slice
     D > num_frames      -> linspace index subsample
     D < num_frames      -> repeat last frame to pad
5. spatial F.interpolate to (input_size, input_size), bilinear
"""

import torch
import torch.nn.functional as F
from OCTtoNumpy import volFile

NUM_FRAMES = 48
INPUT_SIZE = 256


def load_volume(path: str) -> torch.Tensor:
    """Load a raw OCT volume from a Heidelberg .vol file.

    Args:
        path (str): Path to the .vol file.

    Returns:
        torch.Tensor: (D, H, W) uint8 OCT volume.
    """
    return volFile(path).oct


def normalize_minmax(volume) -> torch.Tensor:
    volume = (volume - volume.min()) / (volume.max() - volume.min())
    return torch.as_tensor(volume, dtype=torch.float32)


def select_slices(volume: torch.Tensor, num_frames: int = NUM_FRAMES) -> torch.Tensor:
    """Subsample or pad the depth axis to num_frames.

    Args:
        volume (torch.Tensor): Volume of shape (1, D, H, W).
        num_frames (int): Target number of B-scans. Defaults to NUM_FRAMES.

    Returns:
        torch.Tensor: Volume of shape (1, num_frames, H, W).
    """
    d = volume.shape[1]  # (1, D, H, W)
    if d == num_frames + 1:
        volume = volume[:, :num_frames]
    elif d > num_frames:
        indices = torch.linspace(0, d - 1, num_frames).long()
        volume = volume[:, indices]
    elif d < num_frames:
        rpeats = num_frames - d
        backend = torch.repeat_interleave(volume[:, -1:], rpeats, dim=1)
        volume = torch.cat([volume, backend], dim=1)
    assert volume.shape[1] == num_frames, f"expected {num_frames} frames, got {volume.shape[1]}"
    return volume


def preprocess_vol(
    path: str, num_frames: int = NUM_FRAMES, input_size: int = INPUT_SIZE, normalize: bool = False
) -> torch.Tensor:
    """Full preprocessing pipeline for one .vol file.

    Args:
        path (str): Path to the .vol file.
        num_frames (int): Target number of B-scans. Defaults to NUM_FRAMES.
        input_size (int): Target spatial size after interpolation. Defaults to INPUT_SIZE.
        normalize (bool): Rescale to [-1, 1], equivalent to MONAI
            NormalizeIntensityd(subtrahend=0.25, divisor=0.25) semantics:
            (x - 0.25) / 0.25 == x*4 - 1 on the min-max-scaled volume.
            Defaults to False.

    Returns:
        torch.Tensor: (1, num_frames, input_size, input_size) float tensor.
    """
    volume = normalize_minmax(load_volume(path)).unsqueeze(0)  # (1, D, H, W)
    volume = select_slices(volume, num_frames)
    if normalize:
        volume = volume * 4.0 - 1.0
    volume = F.interpolate(volume.float(), size=(input_size, input_size), mode="bilinear")
    return volume


def preprocess_vol_trilinear(path: str, num_frames: int, input_size: int) -> torch.Tensor:
    """Preprocessing used by the model_125 config.

    Args:
        path (str): Path to the .vol file.
        num_frames (int): Target number of B-scans.
        input_size (int): Target spatial size.

    Returns:
        torch.Tensor: (1, num_frames, input_size, input_size) tensor, resampled
            with MONAI Resized in trilinear mode over the whole volume.
    """
    from monai.transforms import Compose, Resized

    volume = normalize_minmax(load_volume(path)).unsqueeze(0)
    out = Compose(
        [Resized(keys=["pixel_values"], spatial_size=(num_frames, input_size, input_size), mode="trilinear")]
    )({"pixel_values": volume})
    return out["pixel_values"]
