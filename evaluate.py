"""Evaluate P2F weights on a SensorVQA test split.

    python evaluate.py --config configs/qwen2_5_vl_3b/thermal.yaml --weights p2f.safetensors \
        [pruning.budget=48 pruning.budget_policy=fixed]
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from p2f.config import load_config, save_config
from p2f.data import build_dataset, collate
from p2f.metrics import score
from p2f.model import P2FModel
from p2f.runtime import configure_determinism, ensure_deterministic_environment
from p2f.weights import load_weights


def predict_rows(model, batch, max_new_tokens):
    predictions = model.generate_answers(batch["images"], batch["question"], batch["question_type"], max_new_tokens)
    return [{"question_id": qid, "image_id": iid, "question_type": qtype, "group": group,
             "answer": answer, "prediction": prediction}
            for qid, iid, qtype, group, answer, prediction in zip(
                batch["question_id"], batch["image_id"], batch["question_type"], batch["group"],
                batch["answer"], predictions)]


def write_predictions(directory, rows, metrics):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "predictions.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def evaluate(cfg, weights, output, max_samples=None):
    configure_determinism(cfg["seed"])
    dataset = build_dataset(cfg, max_samples)
    loader = DataLoader(dataset, batch_size=cfg["eval"]["batch_size"], shuffle=False, num_workers=0,
                        collate_fn=collate)
    model = P2FModel(cfg)
    load_weights(model.base, weights)
    model.to("cuda").eval()
    rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for index, batch in enumerate(loader):
            rows.extend(predict_rows(model, batch, cfg["eval"]["max_new_tokens"]))
            if index % 20 == 0:
                print(f"{len(rows)}/{len(dataset)}", flush=True)
    metrics = score(rows)
    write_predictions(output, rows, metrics)
    save_config(cfg, Path(output) / "config.yaml")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("overrides", nargs="*", help="section.key=value")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    ensure_deterministic_environment(cfg["seed"])
    output = Path(args.output or Path(args.weights).with_suffix("").as_posix() + "_eval")
    metrics = evaluate(cfg, args.weights, output, args.max_samples)
    names = {"RGB": "RGB", "Aux": cfg["data"]["sensor"].capitalize(), "Either": "Either"}
    report = {names[group]: round(100 * value["accuracy"], 2) for group, value in metrics["groups"].items()
              if value["samples"]}
    report.update(ALL=round(100 * metrics["ALL"], 2), Mean=round(100 * metrics["Mean"], 2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
