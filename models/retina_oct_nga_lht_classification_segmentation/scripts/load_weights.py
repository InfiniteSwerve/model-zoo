"""Checkpoint loader for the bundle's fold models: remaps flash-attn MHA key
names to the bundle's flash-free video_vit.Attention naming, resizes position
embeddings when the checkpoint grid differs from the model (no-op otherwise),
then strict-loads the state dict."""

import torch
from pos_embed_interp import interpolate_pos_embed, interpolate_temporal_pos_embed


def remap_flash_to_nonflash(state_dict: dict) -> dict:
    """flash-attn Mha naming -> video_vit.Attention naming.
    blocks.N.mixer.Wqkv.{weight,bias} (fused QKV) -> blocks.N.attn.{q,k,v}.{weight,bias}
    blocks.N.mixer.out_proj.{weight,bias}        -> blocks.N.attn.proj.{weight,bias}
    """
    out = {}
    for k, v in state_dict.items():
        if ".mixer.Wqkv." in k:
            qkv = torch.chunk(v, 3, dim=0)
            stem, leaf = k.replace(".mixer.Wqkv.", ".attn.").rsplit(".", 1)
            out[f"{stem}.q.{leaf}"] = qkv[0]
            out[f"{stem}.k.{leaf}"] = qkv[1]
            out[f"{stem}.v.{leaf}"] = qkv[2]
        elif ".mixer.out_proj." in k:
            out[k.replace(".mixer.out_proj.", ".attn.proj.")] = v
        else:
            out[k] = v
    return out


def load_finetuned(model, ckpt_path: str, map_location="cpu"):
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    state = remap_flash_to_nonflash(state)
    interpolate_pos_embed(model, state)
    interpolate_temporal_pos_embed(model, state)
    msg = model.load_state_dict(state, strict=True)
    return model, ckpt, msg
