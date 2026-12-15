# Visual trunk orchestration adapted from Transformers 4.57.6 Qwen2.5-VL
# (transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py).
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. Licensed under Apache-2.0.
"""Qwen2.5-VL backend: two ViT streams with tail interaction and the P2F decoder."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLCausalLMOutputWithPast, apply_multimodal_rotary_pos_emb)

from ..interaction import build_interaction
from .common import (PrunedDecoderMixin, expand_visual_geometry_mask, question_visual_attention,
                     raster_to_merger_tokens)


def tail_block(rgb, aux, rgb_block, aux_block, interaction, cu_seqlens, positions, exchange_indices):
    """A ViT block whose self-attention outputs are exchanged before the residual."""
    rgb_attention = rgb_block.attn(rgb_block.norm1(rgb), cu_seqlens=cu_seqlens, position_embeddings=positions)
    aux_attention = aux_block.attn(aux_block.norm1(aux), cu_seqlens=cu_seqlens, position_embeddings=positions)
    if exchange_indices is None:
        rgb_attention, aux_attention = interaction(rgb_attention, aux_attention)
    elif exchange_indices.numel():
        # Only positions where both sensors are valid and available are exchanged.
        new_rgb, new_aux = interaction(rgb_attention[exchange_indices], aux_attention[exchange_indices])
        rgb_attention = rgb_attention.index_copy(0, exchange_indices, new_rgb)
        aux_attention = aux_attention.index_copy(0, exchange_indices, new_aux)
    rgb = rgb + rgb_attention
    aux = aux + aux_attention
    return rgb + rgb_block.mlp(rgb_block.norm2(rgb)), aux + aux_block.mlp(aux_block.norm2(aux))


def encode_pair(rgb_visual, aux_visual, rgb_pixels, aux_pixels, grids, interaction, exchange_mask):
    """Run both ViTs; the final two blocks exchange paired attention outputs.

    Qwen2.5's window permutation is applied/undone exactly as in the native ViT.
    Returns the pre-merger states of both streams in packed (merge-group) order.
    """
    window_index, window_lengths = rgb_visual.get_window_index(grids)
    cu_window = torch.tensor(window_lengths, device=rgb_pixels.device, dtype=torch.int32).unique_consecutive()
    cu_full = F.pad((grids[:, 1] * grids[:, 2]).cumsum(0, dtype=torch.int32), (1, 0), value=0)
    rotary = rgb_visual.rot_pos_emb(grids)
    merge_unit = rgb_visual.spatial_merge_unit
    exchange_indices = None
    if not bool(exchange_mask.all()):
        exchange_indices = exchange_mask.reshape(-1, merge_unit)[window_index].flatten().nonzero().flatten()
    rotary = rotary.reshape(-1, merge_unit, rotary.shape[-1])[window_index].flatten(0, 1)
    embedding = torch.cat((rotary, rotary), dim=-1)
    positions = (embedding.cos(), embedding.sin())
    start = len(rgb_visual.blocks) - len(interaction)

    def prefix(visual, pixels):
        hidden = visual.patch_embed(pixels.type(visual.dtype))
        hidden = hidden.reshape(-1, merge_unit, hidden.shape[-1])[window_index].flatten(0, 1)
        for index, block in enumerate(visual.blocks[:start]):
            hidden = block(hidden, position_embeddings=positions,
                           cu_seqlens=cu_full if index in visual.fullatt_block_indexes else cu_window)
        return hidden

    rgb, aux = prefix(rgb_visual, rgb_pixels), prefix(aux_visual, aux_pixels)
    for offset, exchange in enumerate(interaction):
        index = start + offset
        rgb, aux = tail_block(rgb, aux, rgb_visual.blocks[index], aux_visual.blocks[index], exchange,
                              cu_full if index in rgb_visual.fullatt_block_indexes else cu_window,
                              positions, exchange_indices)
    reverse = torch.argsort(window_index)

    def restore(hidden):
        return hidden.reshape(-1, merge_unit, hidden.shape[-1])[reverse].flatten(0, 1)

    return restore(rgb), restore(aux)


class DualStreamVision(nn.Module):
    """RGB ViT, a copy for the auxiliary sensor (own weights in the last two blocks),
    tail cross-modal interaction and the shared patch merger."""

    def __init__(self, visual, heads=8):
        super().__init__()
        self.rgb = visual
        aux = deepcopy(visual)
        aux.merger = nn.Identity()  # the RGB merger projects both streams
        self.aux = aux
        self.spatial_merge_size = visual.spatial_merge_size
        self.spatial_merge_unit = visual.spatial_merge_unit
        reference = next(visual.parameters())
        self.interaction = build_interaction(visual.config.hidden_size, heads=heads).to(
            device=reference.device, dtype=reference.dtype)

    @property
    def dtype(self):
        return self.rgb.dtype

    @property
    def merger(self):
        return self.rgb.merger

    def aux_tail_blocks(self):
        return self.aux.blocks[-len(self.interaction):]

    def forward(self, hidden_states, grid_thw, patch_geometry_mask, sensor_availability=None):
        """Interleaved [rgb_0, aux_0, rgb_1, aux_1, ...] patches -> merged visual tokens."""
        patch_counts = grid_thw.prod(-1).tolist()
        if sensor_availability is not None:
            sensor_availability = sensor_availability.to(hidden_states.device)
            available = torch.repeat_interleave(sensor_availability.flatten(),
                                                grid_thw.prod(-1).to(hidden_states.device))
            # Zero missing pixels before either trunk, so nothing leaks through the exchange.
            hidden_states = hidden_states.masked_fill(~available[:, None], 0)
        pieces = hidden_states.split(patch_counts)
        masks = []
        for index, (mask, (_, height, width)) in enumerate(zip(patch_geometry_mask.split(patch_counts),
                                                               grid_thw.tolist())):
            packed = raster_to_merger_tokens(mask.reshape(height, width, 1), self.spatial_merge_size).flatten()
            if sensor_availability is not None:
                packed = packed & sensor_availability.flatten()[index]
            masks.append(packed)
        exchange_mask = torch.cat(masks[0::2]) & torch.cat(masks[1::2])
        rgb, aux = encode_pair(self.rgb, self.aux, torch.cat(pieces[0::2]), torch.cat(pieces[1::2]),
                               grid_thw[0::2], self.interaction, exchange_mask)
        counts = patch_counts[0::2]
        packed = torch.cat([stream for pair in zip(rgb.split(counts), aux.split(counts)) for stream in pair])
        return self.merger(packed)


class _QwenVisualMixin:
    def image_features(self, pixels, grids, geometry, availability):
        patch_mask = expand_visual_geometry_mask(geometry, grids, self.config.vision_config.spatial_merge_size)
        return self.model.visual(pixels.to(self.model.visual.dtype), grid_thw=grids,
                                 patch_geometry_mask=patch_mask, sensor_availability=availability)

    def install_vision(self, heads=8):
        self.model.visual = DualStreamVision(self.model.visual, heads=heads)


class Qwen2_5_VLP2F(PrunedDecoderMixin, _QwenVisualMixin, Qwen2_5_VLForConditionalGeneration):
    """Cross-modal pruning after decoder layer 4."""

    _output_type = Qwen2_5_VLCausalLMOutputWithPast

    def _visual_payload(self, pixels, grids, geometry, availability):
        return self.image_features(pixels, grids, geometry, availability), None

    def _layer4_attention(self, layer, hidden, rotary, valid, question, visual):
        attention = layer.self_attn
        normed = layer.input_layernorm(hidden)
        batch, length, _ = hidden.shape
        q = attention.q_proj(normed).view(batch, length, -1, attention.head_dim).transpose(1, 2)
        k = attention.k_proj(normed).view(batch, length, -1, attention.head_dim).transpose(1, 2)
        q, k = apply_multimodal_rotary_pos_emb(q, k, *rotary, attention.rope_scaling["mrope_section"])
        return question_visual_attention(q, k, attention, valid, question, visual)
