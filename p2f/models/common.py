"""Shared decoder utilities for P2F backends.

The decoder is split: layers 1-4 see all valid tokens of both sensors, the
pruner keeps K of them, and only those enter layers 5-L.
Padding introduced by aspect-ratio preserving resizing is never a visual
candidate and never a valid attention key.
"""

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers.cache_utils import DynamicCache

PRUNE_AFTER_LAYER = 4


# ----------------------------------------------------------------------------- geometry
def geometry_rope(input_ids, attention_mask, image_grid_thw, packed_mask, image_token_id, merge_size,
                  images_per_sample, rope_index):
    """Original multimodal RoPE of the full grids, then mask padded visual slots."""
    batch = len(input_ids)
    counts = image_grid_thw.prod(-1) // merge_size ** 2
    original_mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
    sample_counts = counts.reshape(batch, images_per_sample).sum(-1).tolist()
    masks = packed_mask.split(sample_counts)
    locations = [(input_ids[index] == image_token_id).nonzero().flatten() for index in range(batch)]
    vision_positions, rope_deltas = rope_index(input_ids, image_grid_thw=image_grid_thw,
                                               attention_mask=original_mask)
    text_positions = original_mask.long().cumsum(-1) - 1
    text_positions.masked_fill_(original_mask == 0, 1)
    effective_mask = original_mask.clone()
    for index, (indices, mask) in enumerate(zip(locations, masks)):
        effective_mask[index, indices] = mask.to(effective_mask.dtype)
    return torch.cat((text_positions[None], vision_positions)), rope_deltas, effective_mask


def expand_visual_geometry_mask(geometry, grids, merge_size):
    """Post-merger raster cells -> raw patch raster order, per image."""
    counts = (grids.prod(-1) // merge_size ** 2).tolist()
    return torch.cat([
        mask.reshape(height // merge_size, width // merge_size)
        .repeat_interleave(merge_size, dim=0).repeat_interleave(merge_size, dim=1).flatten()
        for mask, (_, height, width) in zip(geometry.split(counts), grids.tolist())
    ])


def raster_to_merger_tokens(raster, merge_size):
    """Pack [H, W, D] raster patches into Qwen's contiguous 2x2 merge groups."""
    height, width, dim = raster.shape
    return (raster.reshape(height // merge_size, merge_size, width // merge_size, merge_size, dim)
            .permute(0, 2, 1, 3, 4).reshape(height * width, dim))


# ----------------------------------------------------------------------------- split decoder
def causal_mask(valid_keys, query_count, dtype, past_length=0):
    """Additive mask over physical cache slots (holes are invalid keys)."""
    query = torch.arange(past_length, past_length + query_count, device=valid_keys.device)
    key = torch.arange(valid_keys.shape[1], device=valid_keys.device)
    allowed = (key[None, :] <= query[:, None])[None, None] & valid_keys[:, None, None]
    return torch.zeros(allowed.shape, device=valid_keys.device, dtype=dtype).masked_fill(
        ~allowed, torch.finfo(dtype).min)


def pack(rows, positions):
    """Remove holes per sample, then left-pad only to the batch maximum."""
    hidden = pad_sequence(rows, batch_first=True, padding_side="left")
    valid = pad_sequence([torch.ones(len(row), device=row.device, dtype=torch.bool) for row in rows],
                         batch_first=True, padding_side="left")
    pos = pad_sequence([value.T for value in positions], batch_first=True, padding_side="left").permute(2, 0, 1)
    return hidden, valid, pos


def question_visual_attention(q, k, attention, valid, question, visual):
    """Question rows of layer-4 causal softmax; keep the half of heads with most visual mass.

    Returns per sample ``scores`` (prior a_j, mean over question tokens) and
    ``profiles`` ([question tokens, visual tokens], used for coverage).
    """
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv
    batch, _, length, _ = q.shape
    k = repeat_kv(k, attention.num_key_value_groups)
    results = []
    for index in range(batch):
        qi = question[index].nonzero().flatten()
        vi = visual[index].nonzero().flatten()
        # Autocast must not downcast this matmul: it decides a hard ranking.
        with torch.autocast(device_type=q.device.type, enabled=False):
            logits = torch.matmul(q[index, :, qi].float(), k[index].float().transpose(-1, -2)) * attention.scaling
            allowed = valid[index][None, :] & (torch.arange(length, device=q.device)[None, :] <= qi[:, None])
            probabilities = logits.masked_fill(~allowed[None], -torch.inf).softmax(-1)
            visual_attention = probabilities[:, :, vi]
            mass = visual_attention.sum((1, 2))
            heads = torch.argsort(mass, descending=True, stable=True)[:max(1, q.shape[1] // 2)]
            profiles = visual_attention[heads].mean(0)
            results.append({"scores": profiles.mean(0), "profiles": profiles})
    return results


def splice_selected(hidden, positions, visual_indices, result):
    """Keep text in order and place each kept visual token at its original slot."""
    at = {int(visual_indices[int(anchor)]): output for output, anchor in enumerate(result["keep"].tolist())}
    visual_set = set(visual_indices.tolist())
    rows, pos = [], []
    for slot in range(len(hidden)):
        if slot not in visual_set:
            rows.append(hidden[slot])
            pos.append(positions[:, slot])
        elif slot in at:
            output = at[slot]
            rows.append(result["tokens"][output])
            pos.append(result["positions"][:, output])
    return torch.stack(rows), torch.stack(pos, dim=1)


class PrunedDecoderMixin:
    """P2F forward for Qwen-style decoders (mRoPE); generation keeps two key masks."""

    after_layer = PRUNE_AFTER_LAYER

    # Backend hooks -------------------------------------------------------------
    def _visual_payload(self, pixels, grids, geometry, availability):
        raise NotImplementedError

    def _prepare_layer_payload(self, payload, image_locations, original, source):
        return None

    def _apply_layer_payload(self, hidden, index, payload):
        return hidden

    def _decoder_hidden(self, output):
        return output[0]

    def _layer4_attention(self, layer, hidden, rotary, valid, question, visual):
        raise NotImplementedError

    def _use_cache_default(self):
        return self.config.use_cache

    # Forward pieces -------------------------------------------------------------
    def _visual_prefill(self, input_ids, attention_mask, image_grid_thw, pixel_values, visual_geometry_mask,
                        question_mask, sensor_availability):
        if sensor_availability is None:
            sensor_availability = torch.ones((len(input_ids), 2), dtype=torch.bool, device=input_ids.device)
        sensor_availability = sensor_availability.to(input_ids.device)
        positions, _, valid = geometry_rope(
            input_ids, attention_mask, image_grid_thw, visual_geometry_mask, self.config.image_token_id,
            self.config.vision_config.spatial_merge_size, 2, self.model.get_rope_index)
        features, payload = self._visual_payload(pixel_values, image_grid_thw, visual_geometry_mask,
                                                 sensor_availability)
        embeddings = self.get_input_embeddings()(input_ids)
        image_locations = input_ids == self.config.image_token_id
        embeddings = embeddings.masked_scatter(image_locations[..., None].expand_as(embeddings),
                                               features.to(embeddings))
        counts = (image_grid_thw.prod(-1) // self.config.vision_config.spatial_merge_size ** 2).reshape(
            len(input_ids), 2)
        rows, pos, qrows, srows, indices = [], [], [], [], []
        for index in range(len(input_ids)):
            source = torch.full_like(input_ids[index], -1)
            locations = image_locations[index].nonzero().flatten()
            rgb_count, aux_count = counts[index].tolist()
            source[locations] = torch.cat((source.new_zeros(rgb_count), source.new_ones(aux_count)))
            # Physically remove padding and unavailable sensors before layer one,
            # after the full-grid RoPE has been computed.
            available = (source < 0) | sensor_availability[index, source.clamp_min(0)]
            keep = (valid[index].bool() & available).nonzero().flatten()
            rows.append(embeddings[index, keep])
            pos.append(positions[1:, index, keep])
            qrows.append(question_mask[index, keep])
            srows.append(source[keep])
            indices.append(keep)
        hidden, mask, pos = pack(rows, pos)
        question = pad_sequence(qrows, batch_first=True, padding_side="left")
        source = pad_sequence(srows, batch_first=True, padding_side="left", padding_value=-1)
        original = pad_sequence(indices, batch_first=True, padding_side="left", padding_value=-1)
        layer_payload = self._prepare_layer_payload(payload, image_locations, original, source)
        return hidden, mask, pos, question, source, layer_payload

    def _layers(self, hidden, valid, positions, start, end, cache=None, *, question=None, visual=None,
                layer_payload=None):
        decoder = self.model.language_model
        past = cache.get_seq_length(start) if cache is not None else 0
        physical = torch.arange(past, past + hidden.shape[1], device=hidden.device)
        mask = causal_mask(valid, hidden.shape[1], hidden.dtype, past)
        rotary = decoder.rotary_emb(hidden, positions)
        scores = None
        for index in range(start, end):
            if question is not None and index == end - 1:
                scores = self._layer4_attention(decoder.layers[index], hidden, rotary, valid, question, visual)
                for sample, record in enumerate(scores):
                    record.update(score_hidden=hidden[sample, visual[sample]],
                                  score_question_hidden=hidden[sample, question[sample]])
            hidden = self._decoder_hidden(decoder.layers[index](
                hidden, attention_mask=mask, position_ids=None, past_key_values=cache, output_attentions=False,
                use_cache=cache is not None, cache_position=physical, position_embeddings=rotary))
            hidden = self._apply_layer_payload(hidden, index, layer_payload)
        return hidden, scores

    def _route(self, hidden, valid, positions, source, descriptors, scores):
        rows, pos = [], []
        for index in range(len(hidden)):
            keep = valid[index].nonzero().flatten()
            h, p = hidden[index, keep], positions[:, index, keep]
            src = source[index, keep]
            vi = (src >= 0).nonzero().flatten()
            result = self.pruner(hidden=h[vi], profiles=scores[index]["profiles"], scores=scores[index]["scores"],
                                 descriptors=descriptors[index, keep][vi], source=src[vi], positions=p[:, vi],
                                 score_hidden=scores[index]["score_hidden"],
                                 score_question_hidden=scores[index]["score_question_hidden"])
            row, position = splice_selected(h, p, vi, result)
            rows.append(row)
            pos.append(position)
        return pack(rows, pos)

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, pixel_values=None, image_grid_thw=None,
                visual_geometry_mask=None, question_mask=None, sensor_availability=None, cache_position=None,
                logits_to_keep=0, return_dict=True, **kwargs):
        use_cache = self._use_cache_default() if use_cache is None else use_cache
        cache = (past_key_values if past_key_values is not None else DynamicCache()) if use_cache else None
        prefill = cache is None or cache.get_seq_length() == 0
        if prefill:
            h, valid, pos, question, source, layer_payload = self._visual_prefill(
                input_ids, attention_mask, image_grid_thw, pixel_values, visual_geometry_mask, question_mask,
                sensor_availability)
            descriptors, lower_valid = h, valid
            next_position = pos.masked_fill(~valid[None], -1).amax((0, 2)) + 1
            h, scores = self._layers(h, valid, pos, 0, self.after_layer, cache, question=question,
                                     visual=source >= 0, layer_payload=layer_payload)
            h, valid, pos = self._route(h, valid, pos, source, descriptors, scores)
            h, _ = self._layers(h, valid, pos, self.after_layer, len(self.model.language_model.layers), cache)
            if cache is not None:
                cache.p2f = {"lower_mask": lower_valid, "upper_mask": valid, "next_position": next_position}
        else:
            state = cache.p2f
            h = self.get_input_embeddings()(input_ids)
            pos = state["next_position"][None, :, None].expand(3, -1, 1)
            for key in ("lower_mask", "upper_mask"):
                state[key] = torch.cat((state[key], torch.ones((len(input_ids), 1), dtype=torch.bool,
                                                               device=input_ids.device)), dim=1)
            h, _ = self._layers(h, state["lower_mask"], pos, 0, self.after_layer, cache)
            h, _ = self._layers(h, state["upper_mask"], pos, self.after_layer,
                                len(self.model.language_model.layers), cache)
            state["next_position"] = state["next_position"] + 1
        h = self.model.language_model.norm(h)
        logits_to_keep = 0 if logits_to_keep is None else logits_to_keep
        logits = self.lm_head(h[:, slice(-logits_to_keep, None), :])
        return self._output_type(logits=logits, past_key_values=cache)

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None,
                                      pixel_values=None, image_grid_thw=None, visual_geometry_mask=None,
                                      question_mask=None, sensor_availability=None, use_cache=True,
                                      cache_position=None, **kwargs):
        prefill = past_key_values is None or past_key_values.get_seq_length() == 0
        result = {"input_ids": input_ids if prefill else input_ids[:, -1:], "past_key_values": past_key_values,
                  "use_cache": use_cache, "attention_mask": attention_mask,
                  "logits_to_keep": kwargs.get("logits_to_keep", 1)}
        if prefill:
            result.update(pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                          visual_geometry_mask=visual_geometry_mask, question_mask=question_mask,
                          sensor_availability=sensor_availability)
        return result

    def _expand_inputs_for_generation(self, expand_size=1, is_encoder_decoder=False, input_ids=None,
                                      **model_kwargs):
        if expand_size != 1:
            raise ValueError("P2F generation supports greedy single-sequence decoding")
        return input_ids, model_kwargs
