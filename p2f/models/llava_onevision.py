"""LLaVA-OneVision backend (SigLIP + Qwen2): one padded single view per sensor.

Each sensor stream contributes its SigLIP patch tokens plus the native final
image-newline token; the newline is structural and never a pruning candidate.
Positions are native scalar (1-D) RoPE positions of the original sequence.
"""

from copy import deepcopy

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import LlavaOnevisionForConditionalGeneration
from transformers.cache_utils import DynamicCache
from transformers.models.llava_onevision.modeling_llava_onevision import LlavaOnevisionCausalLMOutputWithPast
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from ..interaction import build_interaction
from .common import PRUNE_AFTER_LAYER, causal_mask, pack, question_visual_attention, splice_selected


class DualStreamSiglip(nn.Module):
    """RGB SigLIP, a copy for the auxiliary sensor (own weights in the last two blocks)
    and tail interaction."""

    def __init__(self, tower, heads=8):
        super().__init__()
        self.rgb = tower
        self.aux = deepcopy(tower)
        config = tower.config
        self.depth = len(tower.vision_model.encoder.layers)
        self.patch_size, self.image_size = config.patch_size, config.image_size
        self.grid_size = self.image_size // self.patch_size
        reference = next(tower.parameters())
        self.interaction = build_interaction(config.hidden_size, heads=heads).to(
            device=reference.device, dtype=reference.dtype)

    @property
    def dtype(self):
        return next(self.rgb.parameters()).dtype

    def aux_tail_blocks(self):
        return self.aux.vision_model.encoder.layers[self.depth - len(self.interaction):self.depth]

    def _clean_pixels(self, pixels, valid):
        coverage = valid.reshape(-1, self.grid_size, self.grid_size).repeat_interleave(
            self.patch_size, 1).repeat_interleave(self.patch_size, 2)
        mask = torch.zeros((len(coverage), self.image_size, self.image_size), device=pixels.device, dtype=torch.bool)
        extent = self.grid_size * self.patch_size
        mask[:, :extent, :extent] = coverage
        return pixels.masked_fill(~mask.reshape(*pixels.shape[:2], 1, self.image_size, self.image_size), 0)

    @staticmethod
    def _attention_mask(valid, dtype):
        if bool(valid.all()):
            return None
        safe = valid.clone()
        safe[~safe.any(-1), 0] = True  # dummy key only in discarded, fully absent streams
        return torch.zeros((len(valid), 1, 1, valid.shape[-1]), device=valid.device, dtype=dtype).masked_fill(
            ~safe[:, None, None], torch.finfo(dtype).min)

    def _exchange(self, layer, rgb, aux, masks):
        paired = masks[0] & masks[1]
        if bool(paired.any()):
            new_rgb, new_aux = layer(rgb[paired], aux[paired])
            rgb, aux = rgb.clone(), aux.clone()
            rgb[paired], aux[paired] = new_rgb.to(rgb), new_aux.to(aux)
        return rgb, aux

    def forward(self, pixel_values, geometry_mask, availability=None):
        """pixel_values [B, 2, 3, H, W]; geometry_mask [B, 2, patches]."""
        if availability is None:
            availability = torch.ones(pixel_values.shape[:2], device=pixel_values.device, dtype=torch.bool)
        valid = geometry_mask & availability[..., None]
        clean = self._clean_pixels(pixel_values, valid)
        towers = [self.rgb.vision_model, self.aux.vision_model]
        prefix_end = self.depth - len(self.interaction)
        hidden, attention_masks = [], []
        for sensor, tower in enumerate(towers):
            values = tower.embeddings(clean[:, sensor]).masked_fill(~valid[:, sensor, :, None], 0)
            attention_mask = self._attention_mask(valid[:, sensor], values.dtype)
            for block in tower.encoder.layers[:prefix_end]:
                values = block(values, attention_mask=attention_mask)
                values = values.masked_fill(~valid[:, sensor, :, None], 0)
            hidden.append(values)
            attention_masks.append(attention_mask)
        for offset, exchange in enumerate(self.interaction):
            blocks = [tower.encoder.layers[prefix_end + offset] for tower in towers]
            attended = [block.self_attn(block.layer_norm1(value), attention_mask=mask)[0]
                        for block, value, mask in zip(blocks, hidden, attention_masks)]
            attended = [value.masked_fill(~valid[:, sensor, :, None], 0) for sensor, value in enumerate(attended)]
            updates = self._exchange(exchange, *attended, (valid[:, 0], valid[:, 1]))
            for sensor, (block, value, update) in enumerate(zip(blocks, hidden, updates)):
                value = value + update
                value = value + block.mlp(block.layer_norm2(value))
                hidden[sensor] = value.masked_fill(~valid[:, sensor, :, None], 0)
        return torch.stack(hidden, dim=1), valid


class LlavaOnevisionP2F(LlavaOnevisionForConditionalGeneration):
    """Cross-modal pruning after decoder layer 4."""

    after_layer = PRUNE_AFTER_LAYER

    def install_vision(self, heads=8):
        self.model.vision_tower = DualStreamSiglip(self.model.vision_tower, heads=heads)

    def _visual_prefill(self, input_ids, attention_mask, pixels, geometry, question, availability):
        batch = len(input_ids)
        if availability is None:
            availability = torch.ones(pixels.shape[:2], dtype=torch.bool, device=input_ids.device)
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        features, feature_mask = self.model.vision_tower(pixels, geometry, availability)
        features = self.model.multi_modal_projector(features).masked_fill(~feature_mask[..., None], 0)
        streams, patches = features.shape[1:3]
        image_locations = input_ids == self.config.image_token_index
        newline = self.model.image_newline.to(features).view(1, 1, 1, -1).expand(batch, streams, 1, -1)
        image_embeddings = torch.cat((features, newline), dim=2)
        embeddings = self.get_input_embeddings()(input_ids)
        embeddings = embeddings.masked_scatter(image_locations[..., None], image_embeddings.to(embeddings).reshape(-1))
        positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
        rows, pos, questions, sources = [], [], [], []
        for i in range(batch):
            locations = image_locations[i].nonzero().flatten().reshape(streams, patches + 1)
            src = torch.full_like(input_ids[i], -1)
            keep = valid[i].clone()
            for stream in range(streams):
                slots = locations[stream, :-1]
                src[slots] = stream
                keep[slots] = feature_mask[i, stream]
                # An unavailable stream contributes neither patches nor its newline.
                keep[locations[stream, -1]] = feature_mask[i, stream].any()
            kept = keep.nonzero().flatten()
            rows.append(embeddings[i, kept])
            pos.append(positions[i, kept][None])
            questions.append(question[i, kept])
            sources.append(src[kept])
        h, mask, p = pack(rows, pos)

        def padded(values, value=0):
            return pad_sequence(values, batch_first=True, padding_side="left", padding_value=value)

        return h, mask, p, padded(questions), padded(sources, -1)

    def _layers(self, hidden, valid, positions, start, end, cache=None, *, question=None, visual=None):
        decoder = self.model.language_model
        past = cache.get_seq_length(start) if cache is not None else 0
        physical = torch.arange(past, past + hidden.shape[1], device=hidden.device)
        mask = causal_mask(valid, hidden.shape[1], hidden.dtype, past)
        rotary = decoder.rotary_emb(hidden, positions[0])
        scores = None
        for index in range(start, end):
            if question is not None and index == end - 1:
                layer = decoder.layers[index]
                attention = layer.self_attn
                normed = layer.input_layernorm(hidden)
                batch, length, _ = hidden.shape
                q = attention.q_proj(normed).view(batch, length, -1, attention.head_dim).transpose(1, 2)
                k = attention.k_proj(normed).view(batch, length, -1, attention.head_dim).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, *rotary)
                scores = question_visual_attention(q, k, attention, valid, question, visual)
                for sample, record in enumerate(scores):
                    record.update(score_hidden=hidden[sample, visual[sample]],
                                  score_question_hidden=hidden[sample, question[sample]])
            hidden = decoder.layers[index](hidden, attention_mask=mask, position_ids=positions[0],
                                           past_key_values=cache, use_cache=cache is not None,
                                           cache_position=physical, position_embeddings=rotary)
        return hidden, scores

    def _route(self, hidden, valid, positions, source, descriptors, scores):
        rows, positions_out = [], []
        for i in range(len(hidden)):
            keep = valid[i].nonzero().flatten()
            h, p, src = hidden[i, keep], positions[:, i, keep], source[i, keep]
            vi = (src >= 0).nonzero().flatten()
            result = self.pruner(hidden=h[vi], profiles=scores[i]["profiles"], scores=scores[i]["scores"],
                                 descriptors=descriptors[i, keep][vi], source=src[vi], positions=p[:, vi],
                                 score_hidden=scores[i]["score_hidden"],
                                 score_question_hidden=scores[i]["score_question_hidden"])
            row, position = splice_selected(h, p, vi, result)
            rows.append(row)
            positions_out.append(position)
        return pack(rows, positions_out)

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None, visual_geometry_mask=None,
                sensor_availability=None, question_mask=None, past_key_values=None, use_cache=None,
                logits_to_keep=0, cache_position=None, return_dict=True, **kwargs):
        use_cache = self.config.text_config.use_cache if use_cache is None else use_cache
        cache = (past_key_values if past_key_values is not None else DynamicCache()) if use_cache else None
        prefill = cache is None or cache.get_seq_length() == 0
        layers = len(self.model.language_model.layers)
        if prefill:
            h, valid, pos, question, source = self._visual_prefill(
                input_ids, attention_mask, pixel_values, visual_geometry_mask, question_mask, sensor_availability)
            descriptors, lower_valid = h, valid
            next_position = pos.masked_fill(~valid[None], -1).amax((0, 2)) + 1
            h, scores = self._layers(h, valid, pos, 0, self.after_layer, cache, question=question,
                                     visual=source >= 0)
            h, valid, pos = self._route(h, valid, pos, source, descriptors, scores)
            h, _ = self._layers(h, valid, pos, self.after_layer, layers, cache)
            if cache is not None:
                cache.p2f = {"lower_mask": lower_valid, "upper_mask": valid, "next_position": next_position}
        else:
            state = cache.p2f
            h = self.get_input_embeddings()(input_ids)
            pos = state["next_position"][None, :, None]
            for key in ("lower_mask", "upper_mask"):
                state[key] = torch.cat((state[key], torch.ones((len(input_ids), 1), dtype=torch.bool,
                                                               device=input_ids.device)), dim=1)
            h, _ = self._layers(h, state["lower_mask"], pos, 0, self.after_layer, cache)
            h, _ = self._layers(h, state["upper_mask"], pos, self.after_layer, layers, cache)
            state["next_position"] += 1
        h = self.model.language_model.norm(h)
        logits_to_keep = 0 if logits_to_keep is None else logits_to_keep
        logits = self.lm_head(h[:, slice(-logits_to_keep, None), :])
        return LlavaOnevisionCausalLMOutputWithPast(logits=logits, past_key_values=cache)

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, pixel_values=None,
                                      visual_geometry_mask=None, question_mask=None, sensor_availability=None,
                                      use_cache=True, cache_position=None, **kwargs):
        prefill = past_key_values is None or past_key_values.get_seq_length() == 0
        result = {"input_ids": input_ids if prefill else input_ids[:, -1:], "past_key_values": past_key_values,
                  "attention_mask": attention_mask, "use_cache": use_cache,
                  "logits_to_keep": kwargs.get("logits_to_keep", 1)}
        if prefill:
            result.update(pixel_values=pixel_values, visual_geometry_mask=visual_geometry_mask,
                          question_mask=question_mask, sensor_availability=sensor_availability)
        return result

    def _expand_inputs_for_generation(self, expand_size=1, is_encoder_decoder=False, input_ids=None,
                                      **model_kwargs):
        return input_ids, model_kwargs
