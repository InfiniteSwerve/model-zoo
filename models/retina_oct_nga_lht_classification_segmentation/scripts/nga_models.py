from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vit_encoder import VisionTransformer


class ViT3DSegmentation(nn.Module):
    def __init__(self, encoder_config, decoder_config):
        """Assemble the encoder and decoder.

        Args:
            encoder_config (dict): Keyword config for VisionTransformer
                (see config_multitask.py).
            decoder_config (dict): Keyword config for DecoderLinear3D.
        """
        super().__init__()
        self.encoder = VisionTransformer(**encoder_config)  # includes the class token
        self.decoder = DecoderLinear3D(**decoder_config)

    def forward(self, x):
        """Run the encoder and decoder on one volume.

        Args:
            x (torch.Tensor): Input volume of shape (1, 1, D, H, W).

        Returns:
            tuple: (classification logits, class-token embedding,
                segmentation logits at volume resolution).
        """
        vol_size = (x.shape[2], x.shape[3], x.shape[4])
        cls_logits, patch_embeddings = self.encoder(x)
        cls_embeddings = patch_embeddings[:, 0]
        segmentation_output = self.decoder(patch_embeddings[:, 1:], vol_size)
        return cls_logits, cls_embeddings, segmentation_output


class DecoderLinear3D(nn.Module):
    def __init__(self, n_cls, patch_size, t_patch_size, d_encoder):
        """Linear 3D decoder head.

        Args:
            n_cls (int): Number of segmentation classes.
            patch_size (int): Spatial patch size of the encoder.
            t_patch_size (int): Temporal patch size of the encoder.
            d_encoder (int): Encoder embedding dimension.
        """
        super().__init__()
        self.d_encoder = d_encoder
        self.t_patch_size = t_patch_size
        self.patch_size = patch_size
        self.n_cls = n_cls
        self.head = nn.Linear(self.d_encoder, n_cls)
        self.apply(self.init_weights)  # Initialize weights

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor, vol_size: Tuple[int, int, int]) -> torch.Tensor:
        """Map patch embeddings to full-volume segmentation logits.

        Args:
            x (torch.Tensor): Patch embeddings of shape
                (B, num_patches, d_encoder), class token excluded.
            vol_size (tuple): Target volume size (D, H, W).

        Returns:
            torch.Tensor: Per-class logits of shape (B, n_cls, D, H, W).
        """
        d, h, w = vol_size
        grid_size = d // self.t_patch_size, h // self.patch_size, w // self.patch_size

        x = self.head(x)
        x = x.reshape(x.shape[0], grid_size[0], grid_size[1], grid_size[2], x.shape[-1]).permute(0, 4, 1, 2, 3)
        x = F.interpolate(x, size=(d, h, w), mode="trilinear", align_corners=False)

        return x


def build_model():
    """Bundle entry point: encoder/decoder configs from config_multitask with
    the inference overrides num_frames=48 and n_cls=2; flash-named checkpoint
    keys are remapped at load time (see load_weights)."""
    from .config_multitask import decoder_config, encoder_config

    enc = dict(encoder_config)
    dec = dict(decoder_config)
    enc["num_frames"] = 48
    dec["n_cls"] = 2
    return ViT3DSegmentation(encoder_config=enc, decoder_config=dec)


def ensure_fold_weights(models_dir):
    """Check that all five fold checkpoints are present under models_dir.

    Model-zoo CI and the released bundle provide the checkpoints listed in
    ``large_files.yml`` alongside the code, so no runtime download is done.

    Args:
        models_dir (str): Directory that must contain fold0.pth ... fold4.pth.

    Returns:
        str: models_dir, once all five fold checkpoints are present.
    """
    import os

    missing = [f"fold{i}.pth" for i in range(5) if not os.path.exists(os.path.join(models_dir, f"fold{i}.pth"))]
    if missing:
        raise FileNotFoundError(
            f"missing fold checkpoint(s) under {models_dir}: {missing}; "
            "download them per large_files.yml (model-zoo CI/release provides them under models/)."
        )
    return models_dir


def build_fold_models(models_dir):
    """Load the bundle's 5 fold checkpoints (models/fold{0..4}.pth).

    Args:
        models_dir (str): Directory holding the fold checkpoints.

    Returns:
        list: Five eval-mode ViT3DSegmentation models, one per fold, ready for
            ensemble.FoldEnsemble.
    """
    import os

    ensure_fold_weights(models_dir)
    out = []
    for i in range(5):
        m = build_model()
        ckpt = os.path.join(models_dir, f"fold{i}.pth")
        model, _ck, _msg = load_finetuned_shim(m, ckpt)
        model.eval()
        out.append(model)
    return out


def load_finetuned_shim(model, ckpt_path):
    """Load a checkpoint into a bundle model via load_weights.load_finetuned.

    Args:
        model (torch.nn.Module): Model instance matching the bundle architecture.
        ckpt_path (str): Path to the checkpoint (.pth).

    Returns:
        tuple: (model, checkpoint dict, load_state_dict message).
    """
    from .load_weights import load_finetuned

    return load_finetuned(model, ckpt_path)


def build_fold_models_on_device(models_dir, device):
    """build_fold_models + move every fold to `device`.

    Args:
        models_dir (str): Directory holding the fold checkpoints.
        device (str or torch.device): Device the models are moved to.

    Returns:
        list: Five models on `device`.
    """
    return [m.to(device) for m in build_fold_models(models_dir)]
