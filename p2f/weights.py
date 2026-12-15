"""P2F weight files: only the tensors that differ from the pretrained VLM.

A weight file stores LoRA, the shared visual projector, the last two auxiliary
ViT blocks, the interaction modules and the pruning heads (fp32).  Every other
tensor is loaded from the pinned Hugging Face checkpoint.
"""

import torch
from safetensors.torch import load_file

_PATTERNS = ("lora_A.", "lora_B.", ".interaction.", ".merger.", ".deepstack_merger_list.",
             "model.multi_modal_projector.")


def _aux_tail_prefixes(base):
    vision = getattr(base.model, "vision_tower", None) or base.model.visual
    names = {id(module): name for name, module in base.named_modules()}
    return tuple(names[id(block)] + "." for block in vision.aux_tail_blocks())


def p2f_keys(base):
    """Names (relative to the HF model) of all P2F tensors present in ``base``."""
    tails = _aux_tail_prefixes(base)
    return [name for name, _ in base.named_parameters()
            if name.startswith("pruner.") or name.startswith(tails) or any(p in name for p in _PATTERNS)]


def load_weights(base, path):
    """Load P2F tensors exactly (values and dtype) into ``base`` (the HF model)."""
    state = load_file(str(path))
    expected = set(p2f_keys(base))
    missing, unexpected = expected - set(state), set(state) - expected
    if missing or unexpected:
        raise ValueError(f"Weight mismatch: missing={sorted(missing)[:8]}, unexpected={sorted(unexpected)[:8]}")
    parameters = dict(base.named_parameters())
    for name, tensor in state.items():
        target = parameters[name]
        if target.shape != tensor.shape:
            raise ValueError(f"Shape mismatch for {name}: {tuple(target.shape)} vs {tuple(tensor.shape)}")
        if target.dtype != tensor.dtype:
            target.data = target.data.to(dtype=tensor.dtype)
        with torch.no_grad():
            target.copy_(tensor.to(target.device))
