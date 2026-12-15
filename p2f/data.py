"""SensorVQA-style data: closed-form questions over paired RGB / auxiliary images.

A split consists of

* ``annotations.jsonl`` -- one question per line with ``question_id``, ``image_id``,
  ``question``, ``question_type`` (``yes_no`` | ``mcq4``), ``options`` (A-D dict for
  ``mcq4``, else null), ``answer`` and ``modality_dependency``
  (``rgb_only`` | ``<sensor>_only`` | ``either_sufficient`` | ``joint_required``).
  Test splits carry ``evidence`` (``RGB`` | ``Thermal``/``Depth`` | ``Either``), the
  evaluation group; without it the group is derived from ``modality_dependency``.
* ``index.jsonl`` in the image root -- ``{"image_id": ..., "images": {"rgb": path,
  "<sensor>": path}}`` with paths relative to the image root.  Thermal images are
  ordinary 8-bit images; depth images are uint16 PNGs in millimeters.
"""

import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .depth import load_depth_millimeters
from .metrics import CHOICE_ANSWERS

SENSORS = ("thermal", "depth")


def _jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def evaluation_group(row, sensor):
    group = row.get("evidence")
    if group is not None:
        return {"RGB": "RGB", "Either": "Either", sensor.capitalize(): "Aux"}[group]
    dependency = row.get("modality_dependency")
    # Questions without a dependency label have no evaluation group and are not scored.
    return {"rgb_only": "RGB", f"{sensor}_only": "Aux", "joint_required": "Aux",
            "either_sufficient": "Either"}.get(dependency)


class SensorVQADataset(Dataset):
    def __init__(self, annotations, image_root, sensor, max_samples=None):
        if sensor not in SENSORS:
            raise ValueError(f"sensor must be one of {SENSORS}")
        self.sensor = sensor
        self.image_root = Path(image_root).expanduser().resolve()
        index = {row["image_id"]: row["images"] for row in _jsonl(self.image_root / "index.jsonl")}
        self.samples = []
        for row in _jsonl(annotations):
            question_type = row["question_type"]
            if question_type not in CHOICE_ANSWERS:
                raise ValueError(f"{row['question_id']}: invalid question_type {question_type!r}")
            question = row["question"]
            if question_type == "mcq4":
                question += "\n" + "\n".join(f"{label}. {row['options'][label]}" for label in "ABCD")
            images = index[row["image_id"]]
            self.samples.append({
                "question_id": row["question_id"], "image_id": row["image_id"],
                "question": question, "question_type": question_type, "answer": row["answer"],
                "group": evaluation_group(row, sensor),
                "paths": {name: self.image_root / images[name] for name in ("rgb", sensor)},
            })
        if max_samples is not None:
            self.samples = self.samples[:max_samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = dict(self.samples[index])
        paths = sample.pop("paths")
        with Image.open(paths["rgb"]) as image:
            rgb = image.convert("RGB")
        if self.sensor == "depth":
            aux = load_depth_millimeters(paths["depth"])
        else:
            with Image.open(paths[self.sensor]) as image:
                aux = image.convert("RGB")
        sample["images"] = {"rgb": rgb, self.sensor: aux}
        return sample


def collate(samples):
    keys = [key for key in samples[0] if key != "images"]
    batch = {key: [sample[key] for sample in samples] for key in keys}
    batch["images"] = {name: [sample["images"][name] for sample in samples] for name in samples[0]["images"]}
    return batch


def build_dataset(cfg, max_samples=None):
    data = cfg["data"]
    return SensorVQADataset(data["test"]["annotations"], data["test"]["images"], data["sensor"], max_samples)
