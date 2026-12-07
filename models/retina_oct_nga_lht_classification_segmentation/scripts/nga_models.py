"""The bundle's model: OCTCube-style video ViT encoder (VisionTransformer)
with a linear 3D decoder head (DecoderLinear3D), self-contained for MONAI
bundling (no flash-attn; flash-named checkpoint keys are remapped at load)."""

import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from vit_encoder_multitask import VisionTransformer


class ViT3DSegmentation(nn.Module):
    def __init__(self, encoder_config, decoder_config, use_convnext=False):
        """Assemble the encoder and decoder.

        Args:
            encoder_config (dict): Keyword config for VisionTransformer
                (see config_multitask.py).
            decoder_config (dict): Keyword config for DecoderLinear3D.
            use_convnext (bool): Unsupported; only the linear decoder ships
                with the bundle. Defaults to False.
        """
        super().__init__()
        self.encoder = VisionTransformer(**encoder_config)  # includes the class token
        if use_convnext:
            raise NotImplementedError("use_convnext=True not bundled (checkpoints use the linear decoder)")
        self.decoder = DecoderLinear3D(**decoder_config)

    def forward(self, x):
        """Run the encoder and decoder on one volume.

        Args:
            x (torch.Tensor): Input volume of shape (1, 1, D, H, W).

        Returns:
            tuple: (classification logits, class-token embedding,
                segmentation logits at volume resolution).
        """
        vol_size = x.shape[2:]
        cls_logits, patch_embeddings = self.encoder(x)
        cls_embeddings = patch_embeddings[:, 0]
        segmentation_output = self.decoder(patch_embeddings[:, 1:], vol_size)
        return cls_logits, cls_embeddings, segmentation_output


class DecoderLinear3D(nn.Module):
    def __init__(self, n_cls, patch_size, t_patch_size, d_encoder, d_decoder, decoder_nheads, decoder_cls_embed):
        """Linear 3D decoder head.

        Args:
            n_cls (int): Number of segmentation classes.
            patch_size (int): Spatial patch size of the encoder.
            t_patch_size (int): Temporal patch size of the encoder.
            d_encoder (int): Encoder embedding dimension.
            d_decoder (int): Accepted for config compatibility; unused by the
                linear head.
            decoder_nheads (int): Accepted for config compatibility; unused by
                the linear head.
            decoder_cls_embed (bool): Whether the encoder prepends a class
                token to the patch sequence.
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

    def forward(self, x, vol_size):
        """Map patch embeddings to full-volume segmentation logits.

        Args:
            x (torch.Tensor): Patch embeddings of shape
                (B, num_patches, d_encoder), class token excluded.
            vol_size (tuple): Target volume size (D, H, W).

        Returns:
            torch.Tensor: Per-class logits of shape (B, n_cls, D, H, W).
        """
        D, H, W = vol_size
        grid_size = D // self.t_patch_size, H // self.patch_size, W // self.patch_size

        x = self.head(x)
        x = rearrange(x, "b (d h w) c -> b c d h w", d=grid_size[0], h=grid_size[1], w=grid_size[2])
        x = F.interpolate(x, size=(D, H, W), mode="trilinear", align_corners=False)

        return x


def build_model():
    """Bundle entry point: encoder/decoder configs from config_multitask with
    the inference overrides num_frames=48, n_cls=2, decoder_cls_embed=True;
    flash-attn forced off (flash-named checkpoint keys are remapped at load)."""
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from config_multitask import decoder_config, encoder_config

    enc = dict(encoder_config)
    dec = dict(decoder_config)
    enc["num_frames"] = 48
    enc["use_flash_attn"] = False
    dec["n_cls"] = 2
    dec["decoder_cls_embed"] = True
    return ViT3DSegmentation(encoder_config=enc, decoder_config=dec)


def ensure_fold_weights(
    models_dir, repo_id="InfiniteSwerve/retina_oct_nga_lht_classification_segmentation", expected_hashes=None
):
    """Fetch this variant's fold checkpoints from the Hugging Face hub when
    they are not present under models_dir.

    Anonymous download of the public repo; huggingface_hub is required only
    when a download is actually needed. Downloaded checkpoints are
    sha256-verified against large_files.yml.

    Args:
        models_dir (str): Directory that must contain fold0.pth ... fold4.pth.
        repo_id (str): Hugging Face repository hosting the weights.
        expected_hashes (dict): Optional {path: sha256} overrides; parsed from
            large_files.yml when None.

    Returns:
        str: models_dir, once all five fold checkpoints are present.
    """
    import hashlib
    import os

    missing = [f"fold{i}.pth" for i in range(5) if not os.path.exists(os.path.join(models_dir, f"fold{i}.pth"))]
    if not missing:
        return models_dir
    variant = os.path.basename(os.path.normpath(models_dir))
    local_dir = os.path.dirname(os.path.dirname(os.path.abspath(models_dir)))
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise RuntimeError(
            f"{len(missing)} fold checkpoint(s) missing under {models_dir} and "
            "huggingface_hub is not installed. Install it (pip install huggingface_hub) "
            "or download the weights manually as listed in large_files.yml."
        ) from e
    snapshot_download(repo_id=repo_id, local_dir=local_dir, allow_patterns=[f"models/{variant}/*"])
    still = [
        f
        for i, f in [(i, f"fold{i}.pth") for i in range(5)]
        if not os.path.exists(os.path.join(models_dir, f"fold{i}.pth"))
    ]
    if still:
        raise RuntimeError(f"download did not produce {still} under {models_dir}")
    expected = expected_hashes or _large_file_hashes(os.path.dirname(os.path.dirname(os.path.abspath(models_dir))))
    for i in range(5):
        rel = f"models/{variant}/fold{i}.pth"
        if rel not in expected:
            continue
        h = hashlib.sha256()
        with open(os.path.join(models_dir, f"fold{i}.pth"), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != expected[rel]:
            raise RuntimeError(
                f"sha256 mismatch for {rel}: downloaded bytes do not match "
                "large_files.yml; delete the file and re-download"
            )
    return models_dir


def _large_file_hashes(bundle_root):
    """Parse large_files.yml into {path: hash_val}."""
    import os
    import re

    path = os.path.join(bundle_root, "large_files.yml")
    text = open(path).read()
    entries = re.findall(r'path:\s*"([^"]+)"\s*|hash_val:\s*"([0-9a-f]{64})"', text)
    paths, hashes, out = [], [], {}
    for p_, h_ in entries:
        if p_:
            paths.append(p_)
        else:
            hashes.append(h_)
    for p_, h_ in zip(paths, hashes):
        out[p_] = h_
    return out


def build_fold_models(models_dir, apply_seg_heads=True):
    """Load the bundle's 5 fold checkpoints (models/fold{0..4}.pth).

    Args:
        models_dir (str): Directory holding the fold checkpoints; fetched from
            Hugging Face when missing (see ensure_fold_weights).
        apply_seg_heads (bool): When True, also load `seg_head_fold{f}.pth`
            files from models_dir when present. Defaults to True.

    Returns:
        list: Five eval-mode ViT3DSegmentation models, one per fold, ready for
            ensemble.FoldEnsemble.
    """
    import glob as _glob
    import os

    ensure_fold_weights(models_dir)
    out = []
    for i in range(5):
        m = build_model()
        ckpt = os.path.join(models_dir, f"fold{i}.pth")
        if not os.path.exists(ckpt):
            hits = _glob.glob(os.path.join(models_dir, "*fold%d*" % i))
            if not hits:
                raise FileNotFoundError(f"no checkpoint for fold {i} in {models_dir}")
            ckpt = hits[0]
        model, _ck, _msg = load_finetuned_shim(m, ckpt)
        model.eval()
        if apply_seg_heads:
            import torch

            head_path = os.path.join(models_dir, f"seg_head_fold{i}.pth")
            if os.path.exists(head_path):
                head_sd = torch.load(head_path, map_location="cpu", weights_only=True)
                missing, unexpected = model.load_state_dict(head_sd, strict=False)
                assert not unexpected, unexpected
                assert all(k.startswith("encoder.") for k in missing), missing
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
    from load_weights import load_finetuned

    return load_finetuned(model, ckpt_path)


def build_fold_models_on_device(models_dir, device, apply_seg_heads=False):
    """build_fold_models + move every fold to `device`.

    Args:
        models_dir (str): Directory holding the fold checkpoints.
        device (str or torch.device): Device the models are moved to.
        apply_seg_heads (bool): Passed through to build_fold_models.
            Defaults to False.

    Returns:
        list: Five models on `device`.
    """

    return [m.to(device) for m in build_fold_models(models_dir, apply_seg_heads=apply_seg_heads)]
