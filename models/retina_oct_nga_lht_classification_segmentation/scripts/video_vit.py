# Copyright (c) 2026 Jack Strand.
# This source code is licensed under the Apache-2.0 license found in the
# LICENSE file at the bundle root.
"""Video ViT building blocks for the bundle's encoder.

These are plain, standard implementations sized for the checkpoint contract:
a strided 3D patch embedding, an attention block backed by
``torch.nn.functional.scaled_dot_product_attention`` (no attention matrix is
materialized), and a pre-norm transformer block using timm's ``Mlp`` and
``DropPath``.
"""

import torch
import torch.nn as nn
from timm.layers import DropPath, Mlp, to_2tuple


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
        b, _, _, _, _ = x.shape
        x = self.proj(x).flatten(3).permute(0, 2, 3, 1)
        return x


class Attention(nn.Module):
    """Multi-head self-attention with separate q/k/v projections.

    Backed by ``scaled_dot_product_attention``, so the (tokens x tokens)
    attention matrix is never materialized.

    Args:
        dim (int): Token embedding dimension.
        num_heads (int): Number of attention heads; ``dim`` must be divisible.
        qkv_bias (bool): Whether the q/k/v projections learn a bias.
        qk_scale (float or None): Attention scale override; ``1/sqrt(head_dim)``
            when None.
        attn_drop (float): Attention dropout; must stay 0 (inference bundle).
        proj_drop (float): Dropout on the output projection.
        input_size (tuple): Patch grid the attention operates on.
    """

    def __init__(
        self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0, input_size=(4, 14, 14)
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"embedding dim {dim} is not divisible by num_heads {num_heads}")
        if attn_drop != 0.0:
            raise ValueError("attention dropout is not supported in this bundle")
        self.num_heads = num_heads
        self.scale = qk_scale or (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.input_size = input_size

    def forward(self, x):
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)
        k = self.k(x).reshape(b, n, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)
        v = self.v(x).reshape(b, n, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=self.scale)
        x = x.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    """Pre-norm transformer block: attention and MLP with residual connections.

    Args:
        dim (int): Token embedding dimension.
        num_heads (int): Number of attention heads.
        mlp_ratio (float): MLP hidden dim as a multiple of ``dim``.
        qkv_bias (bool): Whether the attention q/k/v projections learn a bias.
        qk_scale (float or None): Attention scale override.
        drop (float): Dropout for the MLP and attention output.
        attn_drop (float): Attention dropout; must stay 0.
        drop_path (float): Stochastic depth rate.
        act_layer (type): MLP activation.
        norm_layer (type): Normalization layer factory.
        attn_func (type): Attention class to instantiate.
    """

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        attn_func=Attention,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = attn_func(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
