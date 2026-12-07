# Bundle load-path helpers: verbatim copies of interpolate_pos_embed and
# interpolate_temporal_pos_embed from the origin's util/misc.py (lines
# 1307-1437, "added by zucks"). The bundle's checkpoint loader mirrors
# 5_fold_segmentation.py load_checkpoint(): interpolate (no-ops when the
# checkpoint grid already matches), then load_state_dict (strict), after
# the flash->non-flash key remap if the checkpoint was flash-saved.

import torch


def interpolate_pos_embed(model, checkpoint_model):
    if "pos_embed" in checkpoint_model:
        pos_embed_checkpoint = checkpoint_model["pos_embed"]
        num_patches = model.patch_embed.num_patches
        num_extra_tokens = model.pos_embed.shape[-2] - num_patches
        orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5)
        new_size = int(num_patches**0.5)
        embedding_size = pos_embed_checkpoint.shape[-1]
        if orig_size != new_size:
            print(f"Position interpolate from {orig_size}x{orig_size} to {new_size}x{new_size}")
            extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
            pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
            pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
            pos_tokens = torch.nn.functional.interpolate(
                pos_tokens, size=(new_size, new_size), mode="bicubic", align_corners=False
            )
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1)
            print("new_pos_embed shape: ", new_pos_embed.shape)
            checkpoint_model["pos_embed"] = new_pos_embed

    if "decoder_pos_embed" in checkpoint_model:
        pos_embed_checkpoint = checkpoint_model["decoder_pos_embed"]
        num_patches = model.patch_embed.num_patches
        num_extra_tokens = model.decoder_pos_embed.shape[-2] - num_patches
        orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5)
        new_size = int(num_patches**0.5)
        embedding_size = pos_embed_checkpoint.shape[-1]
        if orig_size != new_size:
            print(f"Position interpolate from {orig_size}x{orig_size} to {new_size}x{new_size}")
            extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
            pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
            pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
            pos_tokens = torch.nn.functional.interpolate(
                pos_tokens, size=(new_size, new_size), mode="bicubic", align_corners=False
            )
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1)
            print("new_pos_embed shape: ", new_pos_embed.shape)
            checkpoint_model["decoder_pos_embed"] = new_pos_embed


def interpolate_temporal_pos_embed(model, checkpoint_model, smaller_interpolate_type="interp"):
    if "pos_embed_temporal" in checkpoint_model:
        pos_embed_checkpoint = checkpoint_model["pos_embed_temporal"]
        embedding_size = pos_embed_checkpoint.shape[-1]  # noqa: F841 (kept from upstream)
        orig_num_temporal_patches = pos_embed_checkpoint.shape[-2]
        new_num_temporal_patches = model.patch_embed.frames // model.patch_embed.t_patch_size
        if orig_num_temporal_patches != new_num_temporal_patches:
            print(f"Position interpolate from {orig_num_temporal_patches} to {new_num_temporal_patches}")
            pos_tokens = pos_embed_checkpoint.permute(0, 2, 1)
            if orig_num_temporal_patches > new_num_temporal_patches and smaller_interpolate_type == "crop":
                start_idx = (orig_num_temporal_patches - new_num_temporal_patches) // 2
                pos_tokens = pos_tokens[:, :, start_idx : start_idx + new_num_temporal_patches]
                print(f"Crop in the middle, from {start_idx} to {start_idx + new_num_temporal_patches}")
            else:
                pos_tokens = torch.nn.functional.interpolate(
                    pos_tokens, size=new_num_temporal_patches, mode="linear", align_corners=False
                )
            pos_tokens = pos_tokens.permute(0, 2, 1)
            new_pos_embed = pos_tokens
            checkpoint_model["pos_embed_temporal"] = new_pos_embed
