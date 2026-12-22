"""Preprocessing: raw .vol file -> model input tensor.

1. VolFile(path).oct -> (D, H=496, W=1024) uint8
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

from .OCTtoNumpy import VolFile

NUM_FRAMES = 48
INPUT_SIZE = 256


def load_volume(path: str) -> torch.Tensor:
    """Load a raw OCT volume from a Heidelberg .vol file.

    Args:
        path (str): Path to the .vol file.

    Returns:
        torch.Tensor: (D, H, W) uint8 OCT volume.
    """
    return VolFile(path).oct


def normalize_minmax(volume) -> torch.Tensor:
    volume = torch.as_tensor(volume, dtype=torch.float32)
    vmin = volume.min()
    vmax = volume.max()
    rng = vmax - vmin
    if rng.item() == 0.0:
        return torch.zeros_like(volume)
    return (volume - vmin) / rng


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


def preprocess_vol(path: str, num_frames: int = NUM_FRAMES, input_size: int = INPUT_SIZE, volume=None) -> torch.Tensor:
    """Full preprocessing pipeline for one .vol file.

    Args:
        path (str): Path to the .vol file (used when volume is None).
        num_frames (int): Target number of B-scans. Defaults to NUM_FRAMES.
        input_size (int): Target spatial size after interpolation. Defaults to INPUT_SIZE.
        volume (torch.Tensor): Optional preloaded (D, H, W) uint8 volume.

    Returns:
        torch.Tensor: (1, num_frames, input_size, input_size) float tensor.
    """
    if volume is None:
        volume = load_volume(path)
    volume = normalize_minmax(volume).unsqueeze(0)  # (1, D, H, W)
    volume = select_slices(volume, num_frames)
    volume = F.interpolate(volume.float(), size=(input_size, input_size), mode="bilinear")
    return volume


def preprocess_vol_trilinear(path: str, num_frames: int, input_size: int, volume=None) -> torch.Tensor:
    """Preprocessing used by the model_125 config.

    Args:
        path (str): Path to the .vol file (used when volume is None).
        num_frames (int): Target number of B-scans.
        input_size (int): Target spatial size.
        volume (torch.Tensor): Optional preloaded (D, H, W) uint8 volume.

    Returns:
        torch.Tensor: (1, num_frames, input_size, input_size) tensor, resampled
            with MONAI Resized in trilinear mode over the whole volume.
    """
    from monai.transforms import Compose, Resized

    if volume is None:
        volume = load_volume(path)
    volume = normalize_minmax(volume).unsqueeze(0)
    out = Compose(
        [Resized(keys=["pixel_values"], spatial_size=(num_frames, input_size, input_size), mode="trilinear")]
    )({"pixel_values": volume})
    return out["pixel_values"]
