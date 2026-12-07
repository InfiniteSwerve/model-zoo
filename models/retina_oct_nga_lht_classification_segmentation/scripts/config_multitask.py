# config.py
import torch

# Encoder configuration for VisionTransformer
encoder_config = {
    "num_frames": 60,
    "t_patch_size": 3,
    "img_size": 256,
    "patch_size": 16,
    "in_chans": 1,
    "num_classes": 2,  # not used in segmentation, but required in init
    "embed_dim": 1024,
    "depth": 24,
    "num_heads": 16,
    "mlp_ratio": 4.0,
    "no_qkv_bias": False,
    "qk_scale": None,
    "drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.2,
    "norm_layer": torch.nn.LayerNorm,
    "dropout": 0.5,
    "sep_pos_embed": True,
    "cls_embed": True,
    "global_pool": False,
    "use_flash_attn": True,
}

# Decoder configuration for DecoderLinear3D
decoder_config = {
    "n_cls": 3,  # Number of output classes for segmentation
    "patch_size": 16,  # Patch size used in encoder, ensure it matches with encoder
    "t_patch_size": 3,
    "d_encoder": 1024,  # Embedding dimension from encoder
    "d_decoder": 512,  # Embedding dimension from encoder
    "decoder_nheads": 16,
    "decoder_cls_embed": False,
}


# Decoder configuration for DecoderLinear3D
decoder_config_convnext = {
    "n_cls": 3,  # Number of output classes for segmentation
    "patch_size": 16,  # Patch size used in encoder, ensure it matches with encoder
    "t_patch_size": 3,
    "d_encoder": 1024,  # Embedding dimension from encoder
}
