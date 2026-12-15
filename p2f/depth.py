"""Depth rendering (fixed metric log scale) and question-coordinate ROI outlines."""

import math
import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps

# Largest valid uint16 depth in meters (65535 mm marks invalid pixels).
DEPTH_MAX_M = 65.534

DEPTH_NOTE = (
    "Depth uses a fixed log scale of stored meters: "
    f"gray = round(255 * (1 - log(1 + depth_m) / log(1 + {format(DEPTH_MAX_M, '.12g')}))). "
    "White is nearer and black is farther; magenta means invalid "
    "(0 or 65535 mm) or preprocessing padding. Coordinates exclude padding."
)

ROI_NOTE = ("Cyan outlines mark the question's coordinate boxes in order, "
            "with numbers where space permits. Outlines do not alter pixels inside the boxes.")


def load_depth_millimeters(path):
    """Read a uint16 millimeter PNG (0 and 65535 mark invalid pixels)."""
    with Image.open(path) as image:
        if image.mode not in {"I", "I;16", "I;16B", "I;16L"}:
            raise ValueError(f"Expected a uint16 millimeter depth PNG: {path}")
        values = np.asarray(image)
    if values.ndim != 2 or values.min() < 0 or values.max() > 65535:
        raise ValueError(f"Depth must be a 2-D array in [0, 65535]: {path}")
    return Image.fromarray(values.astype(np.uint16))


def encode_metric_log(values, max_m=DEPTH_MAX_M):
    """Render millimeters on one fixed log1p scale; invalid pixels become magenta."""
    values = np.asarray(values)
    valid = (values > 0) & (values < 65535)
    meters = values[valid].astype(np.float64) / 1000.0
    if (meters > max_m).any():
        raise ValueError("Valid depth exceeds the metric-log range")
    result = np.full((*values.shape, 3), (255, 0, 255), dtype=np.uint8)
    gray = np.rint(255 * (1 - np.log1p(meters) / np.log1p(max_m))).astype(np.uint8)
    result[valid] = gray[:, None]
    return result


_NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
_QUESTION_BOX = re.compile(
    rf"[\[(]\s*({_NUMBER})\s*,\s*({_NUMBER})\s*,\s*({_NUMBER})\s*,\s*({_NUMBER})\s*[\])]")
_QUESTION_XY = re.compile(
    rf"\bx\s*=\s*({_NUMBER})(%?)\s*[–-]\s*({_NUMBER})(%?)\s*,\s*"
    rf"y\s*=\s*({_NUMBER})(%?)\s*[–-]\s*({_NUMBER})(%?)", re.IGNORECASE)


def parse_question_regions(question):
    """Normalized [x0, y0, x1, y1] boxes mentioned in the question (not its options)."""
    question = re.split(r"\n\s*[ABCD]\.\s", question, maxsplit=1)[0]
    matches = []
    for match in _QUESTION_BOX.finditer(question):
        matches.append((match.start(), list(map(float, match.groups())), False))
    for match in _QUESTION_XY.finditer(question):
        x0, px0, x1, px1, y0, py0, y1, py1 = match.groups()
        matches.append((match.start(), [float(x0), float(y0), float(x1), float(y1)],
                        any((px0, px1, py0, py1))))
    boxes = []
    for _, box, percentages in sorted(matches):
        if percentages or max(box) > 1:
            box = [value / 100 for value in box]
        if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            raise ValueError("Question ROI must define a nonempty box inside the image")
        if box not in boxes:
            boxes.append(box)
    return boxes


def draw_question_regions(image, regions, original_size):
    """Outline boxes on the padded view while keeping every ROI interior pixel."""
    if not regions:
        return image
    mask = ImageOps.pad(Image.new("L", original_size, 255), image.size,
                        method=Image.Resampling.NEAREST, color=0)
    left, top, right, bottom = mask.getbbox()
    width, height = right - left, bottom - top
    boxes = [(left + math.floor(x0 * width), top + math.floor(y0 * height),
              left + math.ceil(x1 * width), top + math.ceil(y1 * height))
             for x0, y0, x1, y1 in regions]
    original = np.asarray(image.convert("RGB"))
    result = image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    cyan = (0, 255, 255)
    for number, (x0, y0, x1, y1) in enumerate(boxes, 1):
        draw.rectangle((x0 - 1, y0 - 1, x1, y1), outline=cyan, width=1)
        label = str(number)
        label_box = draw.textbbox((0, 0), label)
        tw, th = label_box[2] - label_box[0] + 2, label_box[3] - label_box[1] + 2
        for x, y in ((x0, y0 - th - 2), (x0, y1 + 2), (x0 - tw - 2, y0), (x1 + 2, y0)):
            if x < 0 or y < 0 or x + tw > image.width or y + th > image.height:
                continue
            if any(x < bx1 and x + tw > bx0 and y < by1 and y + th > by0 for bx0, by0, bx1, by1 in boxes):
                continue
            draw.rectangle((x, y, x + tw - 1, y + th - 1), fill=(0, 0, 0))
            draw.text((x + 1 - label_box[0], y + 1 - label_box[1]), label, fill=cyan)
            break
    marked = np.asarray(result).copy()
    for x0, y0, x1, y1 in boxes:
        marked[y0:y1, x0:x1] = original[y0:y1, x0:x1]
    return Image.fromarray(marked)


def prompt_note(sensor, roi_markers, question):
    """Text prepended to the final question (depth scale and ROI legend)."""
    notes = []
    if sensor == "depth":
        notes.append(DEPTH_NOTE)
    if roi_markers and parse_question_regions(question):
        notes.append(ROI_NOTE)
    return "\n".join(notes)
