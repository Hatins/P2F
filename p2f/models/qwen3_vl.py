# Visual trunk orchestration adapted from Transformers 4.57.6 Qwen3-VL.
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. Licensed under Apache-2.0.
"""Qwen3-VL backend: two ViT streams with native DeepStack taps and the P2F decoder."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLCausalLMOutputWithPast, apply_rotary_pos_emb

from ..interaction import build_interaction
from .common import (PrunedDecoderMixin, expand_visual_geometry_mask, question_visual_attention,
                     raster_to_merger_tokens)
from .qwen2_5_vl import tail_block


def _mask(states, mask):
    return states.masked_fill(~mask[:, None], 0)


def _positions(visual, grids, device):
    rotary = visual.rot_pos_emb(grids)
    embedding = torch.cat((rotary, rotary), dim=-1)
    lengths = torch.repeat_interleave(grids[:, 1] * grids[:, 2], grids[:, 0])
    cumulative = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0), value=0).to(device)
    return (embedding.cos(), embedding.sin()), cumulative


def _embed(visual, pixels, grids, mask):
    pixels = _mask(pixels, mask).to(visual.dtype)
    return _mask(visual.patch_embed(pixels) + visual.fast_pos_embed_interpolate(grids), mask)


def _run_block(block, states, positions, cumulative, mask):
    return _mask(block(states, cu_seqlens=cumulative, position_embeddings=positions), mask)


def encode_pair(rgb_visual, aux_visual, rgb_pixels, aux_pixels, grids, interaction, masks):
    """Both trunks (invalid states zeroed after every block); exchange in the last two."""
    depth = len(rgb_visual.blocks)
    positions, cumulative = _positions(rgb_visual, grids, rgb_pixels.device)
    rgb = _embed(rgb_visual, rgb_pixels, grids, masks[0])
    aux = _embed(aux_visual, aux_pixels, grids, masks[1])
    taps = ([], [])
    paired = (masks[0] & masks[1]).nonzero().flatten()
    for index in range(depth):
        rgb_block, aux_block = rgb_visual.blocks[index], aux_visual.blocks[index]
        if index < depth - len(interaction):
            rgb = _run_block(rgb_block, rgb, positions, cumulative, masks[0])
            aux = _run_block(aux_block, aux, positions, cumulative, masks[1])
        else:
            rgb, aux = tail_block(rgb, aux, rgb_block, aux_block, interaction[index - depth + len(interaction)],
                                  cumulative, positions, paired)
            rgb, aux = _mask(rgb, masks[0]), _mask(aux, masks[1])
        if index in rgb_visual.deepstack_visual_indexes:
            taps[0].append(rgb)
            taps[1].append(aux)
    return (rgb, taps[0]), (aux, taps[1])


class DualStreamVision3(nn.Module):
    """Qwen3 counterpart of :class:`p2f.models.qwen2_5_vl.DualStreamVision`."""

    def __init__(self, visual, heads=8):
        super().__init__()
        self.rgb = visual
        aux = deepcopy(visual)
        aux.merger = nn.Identity()
        aux.deepstack_merger_list = nn.ModuleList()
        self.aux = aux
        self.spatial_merge_size = visual.spatial_merge_size
        self.spatial_merge_unit = visual.spatial_merge_unit
        self.interaction = build_interaction(visual.config.hidden_size, heads=heads).to(
            device=visual.device, dtype=visual.dtype)

    @property
    def config(self):
        return self.rgb.config

    @property
    def dtype(self):
        return self.rgb.dtype

    @property
    def merger(self):
        return self.rgb.merger

    @property
    def deepstack_merger_list(self):
        return self.rgb.deepstack_merger_list

    def aux_tail_blocks(self):
        return self.aux.blocks[-len(self.interaction):]

    def forward(self, hidden_states, grid_thw, patch_geometry_mask, sensor_availability=None):
        counts = grid_thw.prod(-1).tolist()
        device = hidden_states.device
        available = (torch.ones((len(grid_thw) // 2, 2), dtype=torch.bool, device=device)
                     if sensor_availability is None else sensor_availability.to(device))
        mask = torch.cat([raster_to_merger_tokens(part.reshape(height, width, 1), self.spatial_merge_size).flatten()
                          for part, (_, height, width) in zip(patch_geometry_mask.split(counts), grid_thw.tolist())])
        mask = mask & torch.repeat_interleave(available.flatten(), grid_thw.prod(-1).to(device))
        pieces, masks = hidden_states.split(counts), mask.split(counts)
        streams = encode_pair(self.rgb, self.aux, torch.cat(pieces[0::2]), torch.cat(pieces[1::2]), grid_thw[0::2],
                              self.interaction, (torch.cat(masks[0::2]), torch.cat(masks[1::2])))
        parts = [stream[0].split(counts[offset::2]) for offset, stream in enumerate(streams)]
        packed = torch.cat([part for sample in zip(*parts) for part in sample])
        deepstack = []
        for tap in range(len(self.deepstack_merger_list)):
            parts = [stream[1][tap].split(counts[offset::2]) for offset, stream in enumerate(streams)]
            deepstack.append(torch.cat([part for sample in zip(*parts) for part in sample]))
        post = mask.reshape(-1, self.spatial_merge_unit)[:, 0]
        final = _mask(self.merger(_mask(packed, mask)), post)
        projected = [_mask(merger(_mask(states, mask)), post)
                     for merger, states in zip(self.deepstack_merger_list, deepstack)]
        return final, projected


class _Qwen3VisualMixin:
    def visual_payload(self, pixels, grids, geometry, availability):
        visual = self.model.visual
        patch_mask = expand_visual_geometry_mask(geometry, grids, visual.spatial_merge_size)
        return visual(pixels.to(visual.dtype), grid_thw=grids, patch_geometry_mask=patch_mask,
                      sensor_availability=availability)

    def install_vision(self, heads=8):
        self.model.visual = DualStreamVision3(self.model.visual, heads=heads)


class Qwen3VLP2F(PrunedDecoderMixin, _Qwen3VisualMixin, Qwen3VLForConditionalGeneration):
    """Cross-modal pruning after layer 4; DeepStack features are added in layers 1-3 before it."""

    _output_type = Qwen3VLCausalLMOutputWithPast

    def _use_cache_default(self):
        return self.config.text_config.use_cache

    def _decoder_hidden(self, output):
        return output

    def _visual_payload(self, pixels, grids, geometry, availability):
        return self.visual_payload(pixels, grids, geometry, availability)

    def _prepare_layer_payload(self, payload, image_locations, original, source):
        visual = source >= 0
        slots = image_locations.long().cumsum(-1) - 1
        counts = image_locations.sum(-1)
        slots = slots + (counts.cumsum(0) - counts)[:, None]
        selected = slots.gather(1, original.clamp_min(0))[visual]
        return visual, tuple(features[selected] for features in payload)

    def _apply_layer_payload(self, hidden, index, payload):
        if payload is None or index >= len(payload[1]):
            return hidden
        visual, features = payload
        addition = torch.zeros_like(hidden).masked_scatter(visual[..., None].expand_as(hidden),
                                                           features[index].to(hidden))
        return hidden + addition

    def _layer4_attention(self, layer, hidden, rotary, valid, question, visual):
        attention = layer.self_attn
        normed = layer.input_layernorm(hidden)
        shape = (*hidden.shape[:-1], -1, attention.head_dim)
        q = attention.q_norm(attention.q_proj(normed).view(shape)).transpose(1, 2)
        k = attention.k_norm(attention.k_proj(normed).view(shape)).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *rotary)
        return question_visual_attention(q, k, attention, valid, question, visual)
