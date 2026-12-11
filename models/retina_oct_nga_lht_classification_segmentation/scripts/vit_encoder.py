# Copyright (c) 2026 Jack Strand.
# Portions of this file are derived from OCTCube, Copyright (c) 2012-2024
# Zixuan Liu, Hanwen Xu, Addie Woicik, et al., and remain under the BSD
# 2-Clause license found in the OCTCubeM_LICENSE file in this bundle's
# docs/ directory. The remainder is licensed under the Apache-2.0 license
# found in the LICENSE file at the bundle root.
"""Video ViT encoder for the bundle: OCTCube-style architecture on timm blocks.

A standard video Vision Transformer: a strided 3D patch embedding, separate
spatial / temporal / class positional embeddings, pre-norm transformer blocks
from ``timm.models.vision_transformer.Block`` (backed by fused-qkv attention
via ``scaled_dot_product_attention``), and a linear classification head. The
wrapper exists because timm's own ``VisionTransformer`` is 2D-only and does
not provide the split positional embeddings the checkpoints use.
"""

import torch
import torch.nn as nn
from timm.layers import to_2tuple
from timm.models.vision_transformer import Block


class PatchEmbed(nn.Module):
    """Embed a video volume into patch tokens with a strided 3D convolution.

    Args:
        img_size (int or tuple): Input (height, width); must be divisible by
            ``patch_size``.
        patch_size (int or tuple): Spatial patch size.
        in_chans (int): Number of input channels.
        embed_dim (int): Output embedding dimension per token.
        frames (int): Number of input frames; must be divisible by
            ``t_patch_size``.
        t_patch_size (int): Temporal patch size.
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, frames=32, t_patch_size=4):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        for size, patch, name in ((img_size[0], patch_size[0], "height"), (img_size[1], patch_size[1], "width")):
            if size % patch != 0:
                raise ValueError(f"input {name} {size} is not divisible by patch size {patch}")
        if frames % t_patch_size != 0:
            raise ValueError(f"frame count {frames} is not divisible by temporal patch size {t_patch_size}")
        self.img_size = img_size
        self.patch_size = patch_size
        self.frames = frames
        self.t_patch_size = t_patch_size
        grid = (frames // t_patch_size, img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.input_size = grid
        self.num_patches = grid[0] * grid[1] * grid[2]
        kernel_size = (t_patch_size,) + patch_size
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=kernel_size, stride=kernel_size)

    def forward(self, x):
        _, _, t, h, w = x.shape
        if (t, h, w) != (self.frames, self.img_size[0], self.img_size[1]):
            raise ValueError(
                f"input ({t}, {h}, {w}) does not match the model input "
                f"({self.frames}, {self.img_size[0]}, {self.img_size[1]})"
            )
        x = self.proj(x).flatten(3).permute(0, 2, 3, 1)
        return x


class VisionTransformer(nn.Module):
    """Video Vision Transformer with separate spatial/temporal/class position
    embeddings and a linear classification head over the class token.

    Note: ``self.norm`` is created because the checkpoints carry its weights,
    but the finetuned training runs never applied it in the forward pass, so
    this wrapper does not either. Do not "fix" this without re-validating
    against the reference outputs.

    Args:
        num_frames (int): Number of input frames.
        t_patch_size (int): Temporal patch size.
        img_size (int): Input spatial size. Defaults to 256.
        patch_size (int): Spatial patch size. Defaults to 16.
        in_chans (int): Number of input channels. Defaults to 1.
        num_classes (int): Classification head output size. Defaults to 400.
        embed_dim (int): Embedding dimension. Defaults to 768.
        depth (int): Number of transformer blocks. Defaults to 12.
        num_heads (int): Attention heads per block. Defaults to 12.
        mlp_ratio (float): MLP hidden dim as a multiple of ``embed_dim``.
            Defaults to 4.0.
        no_qkv_bias (bool): Disable the qkv bias. Defaults to False.
        drop_rate (float): Dropout on the attention/MLP projections and the
            classification head. Defaults to 0.0.
        attn_drop_rate (float): Attention dropout; must stay 0 for inference.
            Defaults to 0.0.
        drop_path_rate (float): Stochastic depth rate. Defaults to 0.0.
        norm_layer (type): Normalization layer factory; pass plain
            ``nn.LayerNorm`` (eps 1e-5) to match the checkpoints -- timm's own
            ViT constructors use eps 1e-6 and would silently change the
            numerics. Defaults to nn.LayerNorm.
        dropout (float): Dropout applied to the classification head input.
            Defaults to 0.5.
        sep_pos_embed (bool): Use separate spatial/temporal/class positional
            embeddings. Defaults to False.
        cls_embed (bool): Prepend a class token. Defaults to True.
        global_pool (bool): Pool tokens instead of using the class token.
            Defaults to False.
    """

    def __init__(
        self,
        num_frames,
        t_patch_size,
        img_size=256,
        patch_size=16,
        in_chans=1,
        num_classes=400,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        no_qkv_bias=False,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        dropout=0.5,
        sep_pos_embed=False,
        cls_embed=True,
        global_pool=False,
    ):
        super().__init__()
        self.global_pool = global_pool
        self.sep_pos_embed = sep_pos_embed
        self.cls_embed = cls_embed

        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim, num_frames, t_patch_size)
        num_patches = self.patch_embed.num_patches
        self.input_size = self.patch_embed.input_size

        if self.cls_embed:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        if sep_pos_embed:
            self.pos_embed_spatial = nn.Parameter(torch.zeros(1, self.input_size[1] * self.input_size[2], embed_dim))
            self.pos_embed_temporal = nn.Parameter(torch.zeros(1, self.input_size[0], embed_dim))
            if self.cls_embed:
                self.pos_embed_class = nn.Parameter(torch.zeros(1, 1, embed_dim))
        else:
            _num_patches = num_patches + 1 if self.cls_embed else num_patches
            self.pos_embed = nn.Parameter(torch.zeros(1, _num_patches, embed_dim))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                Block(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias=not no_qkv_bias,
                    proj_drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, num_classes)
        torch.nn.init.normal_(self.head.weight, std=0.02)

    def forward(self, x):
        """Run the encoder on one volume.

        Args:
            x (torch.Tensor): Input volume of shape (b, c, t, h, w).

        Returns:
            tuple: (classification logits, full token sequence with the class
                token at position 0).
        """
        x = self.patch_embed(x)
        n, t, l, c = x.shape
        x = x.view(n, t * l, c)

        if self.cls_embed:
            cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)

        if self.sep_pos_embed:
            pos_embed = self.pos_embed_spatial.repeat(1, self.input_size[0], 1) + torch.repeat_interleave(
                self.pos_embed_temporal, self.input_size[1] * self.input_size[2], dim=1
            )
            if self.cls_embed:
                pos_embed = torch.cat((self.pos_embed_class.expand(pos_embed.shape[0], -1, -1), pos_embed), 1)
        else:
            pos_embed = self.pos_embed[:, :, :]
        x = x + pos_embed

        for blk in self.blocks:
            x = blk(x)

        if self.global_pool:
            x_ = x[:, 1:, :].mean(dim=1)
        else:
            x_ = x[:, 0]
        x_ = self.dropout(x_)
        x_ = self.head(x_)
        return x_, x
