# Copyright (c) Zixuan Liu et al,
# All rights reserved.

# This source code is licensed under the BSD 2-Clause license found in the
# OCTCubeM_LICENSE file in this bundle's docs/ directory.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# MAE: https://github.com/facebookresearch/mae/tree/main
# MAE_ST: https://github.com/facebookresearch/mae_st
# --------------------------------------------------------

from functools import partial

import torch
import torch.nn as nn
from video_vit import Attention, Block, PatchEmbed


class VisionTransformer(nn.Module):
    """Vision Transformer with support for global average pooling"""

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
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        dropout=0.5,
        sep_pos_embed=False,
        cls_embed=True,
        global_pool=False,
        **kwargs,
    ):
        super().__init__()
        self.global_pool = global_pool
        self.sep_pos_embed = sep_pos_embed
        # --------------------------------------------------------------------------
        # MAE encoder specifics
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim, num_frames, t_patch_size)
        num_patches = self.patch_embed.num_patches
        input_size = self.patch_embed.input_size
        self.input_size = input_size
        self.cls_embed = cls_embed

        if self.cls_embed:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        if sep_pos_embed:
            self.pos_embed_spatial = nn.Parameter(torch.zeros(1, input_size[1] * input_size[2], embed_dim))
            self.pos_embed_temporal = nn.Parameter(torch.zeros(1, input_size[0], embed_dim))
            if self.cls_embed:
                self.pos_embed_class = nn.Parameter(torch.zeros(1, 1, embed_dim))
        else:
            if self.cls_embed:
                _num_patches = num_patches + 1
            else:
                _num_patches = num_patches

            self.pos_embed = nn.Parameter(torch.zeros(1, _num_patches, embed_dim), requires_grad=True)  # fixed or not?

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule

        self.blocks = nn.ModuleList(
            [
                Block(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias=not no_qkv_bias,
                    qk_scale=None,
                    norm_layer=norm_layer,
                    drop_path=dpr[i],
                    attn_func=partial(Attention, input_size=self.patch_embed.input_size),
                )
                for i in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)

        # --------------------------------------------------------------------------

        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, num_classes)

        torch.nn.init.normal_(self.head.weight, std=0.02)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"cls_token", "pos_embed", "pos_embed_spatial", "pos_embed_temporal", "pos_embed_class"}

    # Segmentation Forward
    def forward(self, x, hidden_states=False, return_embeddings=False):

        # embed patches
        x = self.patch_embed(x)
        n, t, l, c = x.shape  # t: temporal; l: spatial

        x = x.view([n, t * l, c])

        # append cls token
        if self.cls_embed:
            cls_token = self.cls_token
            cls_tokens = cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)

        if self.sep_pos_embed:
            pos_embed = self.pos_embed_spatial.repeat(1, self.input_size[0], 1) + torch.repeat_interleave(
                self.pos_embed_temporal, self.input_size[1] * self.input_size[2], dim=1
            )
            if self.cls_embed:
                pos_embed = torch.cat([self.pos_embed_class.expand(pos_embed.shape[0], -1, -1), pos_embed], 1)
        else:
            pos_embed = self.pos_embed[:, :, :]
        x = x + pos_embed

        # reshape to [n, t, l, c] or [n, t*l, c]
        if hasattr(self.blocks[0], "attn"):
            requires_t_shape = (
                len(self.blocks) > 0  # support empty decoder
                and hasattr(self.blocks[0].attn, "requires_t_shape")
                and self.blocks[0].attn.requires_t_shape
            )
        else:
            requires_t_shape = False

        if requires_t_shape:
            x = x.view([n, t, l, c])

        # apply Transformer blocks
        hidden_states_list = []
        for blk in self.blocks:
            x = blk(x)
            hidden_states_list.append(x)

        if requires_t_shape:
            x = x.view([n, t * l, c])

        if hidden_states:
            return hidden_states_list

        if self.global_pool:
            x_ = x[:, 1:, :].mean(dim=1)  # global pool without cls token
        else:
            x_ = x[:, 0]

        # classifier
        x_ = self.dropout(x_)
        x_ = self.head(x_)

        return x_, x
