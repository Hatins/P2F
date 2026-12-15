"""Prompt construction, image preprocessing and constrained answer decoding.

Images are resized with their aspect ratio preserved and padded to a square.
Geometry masks mark the visual tokens covering real content; padding tokens are
never pruning candidates and never valid attention keys.
"""

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn.utils.rnn import pad_sequence

from .depth import draw_question_regions, encode_metric_log, parse_question_regions, prompt_note
from .metrics import CHOICE_INSTRUCTIONS


def pad_to_square(image, size, method, color):
    resized = ImageOps.contain(image, (size, size), method=method)
    left, top = round((size - resized.width) * 0.5), round((size - resized.height) * 0.5)
    if resized.size == (size, size):
        padded = resized
    else:
        padded = Image.new(image.mode, (size, size), color)
        if resized.palette is not None and resized.getpalette() is not None:
            padded.putpalette(resized.getpalette())
        padded.paste(resized, (left, top))
    return padded, (left, top, left + resized.width, top + resized.height)


def square_view(image, modality, size):
    """Padded square view; depth is resized as scalar millimeters, then log-rendered."""
    if modality == "depth":
        padded, content = pad_to_square(image, size, Image.Resampling.NEAREST, 0)
        return Image.fromarray(encode_metric_log(np.asarray(padded))), content
    return pad_to_square(image.convert("RGB"), size, Image.Resampling.BICUBIC, (0, 0, 0))


def user_content(question, question_type):
    return question + "\n" + CHOICE_INSTRUCTIONS[question_type]


def answer_constraints(tokenizer, allowed_answers, prompt_width, max_new_tokens):
    """Allow only the candidate labels followed by EOS."""
    eos = tokenizer.eos_token_id
    encoded = []
    for labels in allowed_answers:
        candidates = []
        for ids in tokenizer(list(labels), add_special_tokens=False)["input_ids"]:
            if len(ids) + 1 > max_new_tokens:
                raise ValueError("max_new_tokens must fit the longest candidate plus EOS")
            candidates.append(tuple(ids))
        encoded.append(candidates)

    def allowed_tokens(batch_id, input_ids):
        suffix = tuple(input_ids[prompt_width:].tolist())
        candidates = encoded[batch_id]
        if eos in suffix:
            return [eos]
        next_tokens = set()
        for candidate in candidates:
            if candidate[:len(suffix)] == suffix:
                next_tokens.add(eos if len(candidate) == len(suffix) else candidate[len(suffix)])
        return sorted(next_tokens)

    return {"prefix_allowed_tokens_fn": allowed_tokens, "eos_token_id": eos, "num_beams": 1,
            "num_return_sequences": 1, "repetition_penalty": 1.0, "min_length": 0, "min_new_tokens": None,
            "forced_bos_token_id": None, "forced_eos_token_id": None, "return_dict_in_generate": False}


# ----------------------------------------------------------------------------- Qwen-VL
def _geometric_token_mask(geometry, grids, merge_size):
    """Post-merger tokens whose cell overlaps real image content."""
    masks = []
    for (size, (left, top, right, bottom)), grid in zip(geometry, grids):
        width, height = size, size
        temporal, patch_rows, patch_cols = map(int, grid.tolist())
        rows, cols = patch_rows // merge_size, patch_cols // merge_size
        row = torch.arange(rows, device=grids.device)
        col = torch.arange(cols, device=grids.device)
        row_valid = ((row + 1) * height > top * rows) & (row * height < bottom * rows)
        col_valid = ((col + 1) * width > left * cols) & (col * width < right * cols)
        valid = row_valid[:, None] & col_valid[None, :]
        masks.append(valid.expand(temporal, rows, cols).reshape(-1))
    return torch.cat(masks)


def _question_masks(tokenizer, prompts, spans, sequences, grids, image_token_id, merge_size):
    """Map the question's character span through the processor's image expansion."""
    counts = (grids.prod(-1) // merge_size ** 2).reshape(len(prompts), 2).tolist()
    special = set(tokenizer.all_special_ids)
    result = []
    for prompt, (left, right), expected, sizes in zip(prompts, spans, sequences, counts):
        encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids, query, image = [], [], 0
        for token, (start, stop) in zip(encoded["input_ids"], encoded["offset_mapping"]):
            repeat = 1
            if token == image_token_id:
                repeat = sizes[image]
                image += 1
            ids.extend([token] * repeat)
            query.extend([stop > left and start < right and stop > start and token not in special] * repeat)
        if ids != expected.tolist():
            raise ValueError("Question token mapping differs from the processor's expanded prompt")
        result.append(torch.tensor(query, dtype=torch.bool, device=expected.device))
    return result


class QwenInputs:
    """Qwen2.5-VL / Qwen3-VL: interleaved "RGB image: <img> THERMAL image: <img> question"."""

    def __init__(self, processor, model_config, sensor, image_size, roi_markers):
        self.processor, self.config = processor, model_config
        self.sensor, self.image_size, self.roi_markers = sensor, image_size, roi_markers
        self.modalities = ("rgb", sensor)

    def __call__(self, images, questions, question_types, device=None, dtype=None):
        batch = len(questions)
        contents = [user_content(q, t) for q, t in zip(questions, question_types)]
        regions = [parse_question_regions(content) if self.roi_markers else [] for content in contents]
        views, geometry = [], []
        for index in range(batch):
            for name in self.modalities:
                image = images[name][index]
                view, content = square_view(image, name, self.image_size)
                views.append(draw_question_regions(view, regions[index], image.size))
                geometry.append((self.image_size, content))
        prompts, spans = [], []
        for question, content in zip(questions, contents):
            note = prompt_note(self.sensor, self.roi_markers, content)
            text = note + "\n" + content if note else content
            blocks = []
            for name in self.modalities:
                blocks.extend([{"type": "text", "text": f"{name.upper()} image: "}, {"type": "image"}])
            blocks.append({"type": "text", "text": text})
            conversation = [{"role": "user", "content": blocks}]
            prompt = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            prompts.append(prompt)
            start = prompt.rfind(text) + len(text) - len(content)
            spans.append((start, start + len(question)))
        tokenizer = self.processor.tokenizer
        bos = tokenizer.bos_token
        inputs = self.processor(text=prompts, images=views, padding=True, return_tensors="pt",
                                add_special_tokens=not (bos is not None and all(p.startswith(bos) for p in prompts)))
        merge = self.config.vision_config.spatial_merge_size
        inputs["visual_geometry_mask"] = _geometric_token_mask(geometry, inputs["image_grid_thw"], merge)
        sequences = [ids[mask.bool()] for ids, mask in zip(inputs["input_ids"], inputs["attention_mask"])]
        masks = _question_masks(tokenizer, prompts, spans, sequences, inputs["image_grid_thw"],
                                self.config.image_token_id, merge)
        inputs["input_ids"] = pad_sequence(sequences, batch_first=True, padding_value=tokenizer.pad_token_id,
                                           padding_side="left")
        inputs["attention_mask"] = pad_sequence([torch.ones_like(s) for s in sequences], batch_first=True,
                                                padding_side="left")
        inputs["question_mask"] = pad_sequence(masks, batch_first=True, padding_side="left")
        return {key: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
                for key, value in inputs.items()}


# ----------------------------------------------------------------------------- LLaVA-OneVision
def _siglip_geometry_mask(image_size, patch_size, content):
    """SigLIP convolution cells that overlap real content (including its uncovered edge)."""
    left, top, right, bottom = content
    start = torch.arange(image_size // patch_size) * patch_size
    rows = (start < bottom) & (start + patch_size > top)
    columns = (start < right) & (start + patch_size > left)
    return (rows[:, None] & columns[None, :]).reshape(-1)


def _expand_image_prompt(tokenizer, prompt, image_token_id, tokens_per_image, question_span):
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids, question = [], []
    special = set(tokenizer.all_special_ids)
    for token, (start, stop) in zip(encoded["input_ids"], encoded["offset_mapping"]):
        repeats = tokens_per_image if token == image_token_id else 1
        is_question = (token not in special and stop > start
                       and stop > question_span[0] and start < question_span[1])
        ids.extend([token] * repeats)
        question.extend([is_question and token != image_token_id] * repeats)
    return torch.tensor(ids, dtype=torch.long), torch.tensor(question, dtype=torch.bool)


class LlavaInputs:
    """LLaVA-OneVision: one mean-padded SigLIP view per sensor (no AnyRes crops)."""

    def __init__(self, processor, model_config, sensor, image_size, roi_markers):
        self.processor, self.config = processor, model_config
        self.sensor, self.image_size, self.roi_markers = sensor, image_size, roi_markers
        self.modalities = ("rgb", sensor)
        self.patch_size = model_config.vision_config.patch_size
        self.tokens_per_image = (image_size // self.patch_size) ** 2 + 1  # + image newline
        self.image_token_id = model_config.image_token_index

    def _view(self, image, modality, content_text):
        processor = self.processor.image_processor
        mean = np.asarray(processor.image_mean, dtype=np.float32)
        std = np.asarray(processor.image_std, dtype=np.float32)
        original_size = image.size
        if modality == "depth":
            canvas, content = square_view(image, modality, self.image_size)
        else:
            image = ImageOps.contain(image.convert("RGB"), (self.image_size, self.image_size),
                                     Image.Resampling.BICUBIC)
            left = round((self.image_size - image.width) / 2)
            top = round((self.image_size - image.height) / 2)
            canvas = Image.new("RGB", (self.image_size, self.image_size), tuple(round(float(x) * 255) for x in mean))
            canvas.paste(image, (left, top))
            content = (left, top, left + image.width, top + image.height)
        if self.roi_markers:
            canvas = draw_question_regions(canvas, parse_question_regions(content_text), original_size)
        pixels = np.asarray(canvas).astype(np.float32) * float(processor.rescale_factor)
        pixels = (pixels - mean) / std
        return (torch.from_numpy(pixels.transpose(2, 0, 1).copy()),
                _siglip_geometry_mask(self.image_size, self.patch_size, content))

    def __call__(self, images, questions, question_types, device=None, dtype=None):
        count = len(questions)
        contents = [user_content(q, t) for q, t in zip(questions, question_types)]
        pixels, geometry = [], []
        for index in range(count):
            views = [self._view(images[name][index], name, contents[index]) for name in self.modalities]
            pixels.append(torch.stack([view[0] for view in views]))
            geometry.append(torch.stack([view[1] for view in views]))
        tokenizer = self.processor.tokenizer
        sequences, masks = [], []
        for question, content in zip(questions, contents):
            note = prompt_note(self.sensor, self.roi_markers, content)
            text = note + "\n" + content if note else content
            blocks = []
            for name in self.modalities:
                blocks.extend([{"type": "text", "text": name.upper() + " image: "}, {"type": "image"}])
            blocks.append({"type": "text", "text": text})
            conversation = [{"role": "user", "content": blocks}]
            prompt = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            start = prompt.rfind(text) + len(text) - len(content)
            sequence, mask = _expand_image_prompt(tokenizer, prompt, self.image_token_id, self.tokens_per_image,
                                                  (start, start + len(question)))
            sequences.append(sequence)
            masks.append(mask)
        inputs = {
            "input_ids": pad_sequence(sequences, batch_first=True, padding_value=tokenizer.pad_token_id,
                                      padding_side="left"),
            "attention_mask": pad_sequence([torch.ones_like(row) for row in sequences], batch_first=True,
                                           padding_side="left"),
            "pixel_values": torch.stack(pixels), "visual_geometry_mask": torch.stack(geometry),
            "question_mask": pad_sequence(masks, batch_first=True, padding_side="left"),
        }
        return {name: tensor.to(device) for name, tensor in inputs.items()}
