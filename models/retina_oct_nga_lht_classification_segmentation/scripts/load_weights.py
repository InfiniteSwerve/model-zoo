import torch


def remap_flash_to_nonflash(state_dict: dict) -> dict:
    """Remap flash-attn MHA key names to the bundle's timm-Block naming.

    blocks.N.mixer.Wqkv.{weight,bias} (fused QKV, packed [Q;K;V]) -> blocks.N.attn.qkv.{weight,bias}
    blocks.N.mixer.out_proj.{weight,bias}              -> blocks.N.attn.proj.{weight,bias}

    Args:
        state_dict (dict): Checkpoint state dict using flash-attn MHA naming.

    Returns:
        dict: State dict with keys renamed to the bundle model's naming.
    """
    out = {}
    for k, v in state_dict.items():
        if ".mixer.Wqkv." in k:
            out[k.replace(".mixer.Wqkv.", ".attn.qkv.")] = v
        elif ".mixer.out_proj." in k:
            out[k.replace(".mixer.out_proj.", ".attn.proj.")] = v
        else:
            out[k] = v
    return out


def load_finetuned(model, ckpt_path: str, map_location="cpu"):
    """Load a fine-tuned checkpoint into a bundle model.

    Args:
        model (torch.nn.Module): Model instance matching the bundle architecture.
        ckpt_path (str): Path to the checkpoint (.pth).
        map_location (str or torch.device): Device specification passed to
            torch.load. Defaults to "cpu".

    Returns:
        tuple: (model, checkpoint dict, load_state_dict message).
    """
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    state = remap_flash_to_nonflash(state)
    if "pos_embed_temporal" in state:
        expected = model.patch_embed.input_size[0]
        got = state["pos_embed_temporal"].shape[-2]
        if got != expected:
            raise RuntimeError(
                f"checkpoint holds {got} temporal positions but the model expects {expected}; "
                "the checkpoint was produced with different frame preprocessing"
            )
    msg = model.load_state_dict(state, strict=True)
    return model, ckpt, msg
