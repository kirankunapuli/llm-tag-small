"""Fine-tune matched MiniLM students on rule and Ministral labels."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import random
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from benchmark_teacher import ROOT, score, visible, write_json
from data.generate import student_text
from train.train_student import L2I, LABELS, MODEL, batches, predict

BASE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SEEDS = (11, 22, 33)
BATCH_SIZE = 64
EPOCHS = 4
LR = 4e-5


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fit(tokenizer, training, source, seed, device, revision):
    random.seed(seed)
    torch.manual_seed(seed)
    rows = [(student_text(row), L2I[row[source]]) for row in training]
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=revision, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id=L2I).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.0, total_iters=EPOCHS * math.ceil(len(rows) / BATCH_SIZE))
    for _ in range(EPOCHS):
        model.train()
        for enc, y in batches(rows, BATCH_SIZE, tokenizer, shuffle=True, drop_last=False):
            loss = model(**enc.to(device), labels=y.to(device)).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results" / "teacher")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "student_ministral")
    args = parser.parse_args()
    training = read_rows(args.input / "distillation_train.jsonl")
    original = read_rows(args.input / "template_predictions.jsonl")
    generated = read_rows(args.input / "generated_predictions.jsonl")
    assert {visible(r) for r in training}.isdisjoint(visible(r) for r in original + generated)
    slices = {"template_full": original,
              "template_unseen_teacher": [r for r in original if not r["teacher_input_seen"]],
              "generated": generated,
              "generated_reviewed": [r for r in generated if not r["review_note"]]}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=BASE_REVISION)
    results = {"base": MODEL, "revision": BASE_REVISION, "seeds": SEEDS,
               "device": torch.cuda.get_device_name() if args.device == "cuda" else args.device,
               "torch": torch.__version__, "batch_size": BATCH_SIZE, "epochs": EPOCHS, "lr": LR,
               "training_rows": len(training), "label_counts": {}, "runs": [], "means": {}}
    recorded = []
    for source in ("rules", "ministral"):
        results["label_counts"][source] = dict(Counter(r[source] for r in training))
        for seed in SEEDS:
            started = time.monotonic()
            model = fit(tokenizer, training, source, seed, args.device, BASE_REVISION)
            evaluation = {}
            for name, rows in slices.items():
                predictions = predict(model, tokenizer, [(student_text(r), 0) for r in rows])
                scored = [dict(row, predicted=LABELS[p]) for row, p in zip(rows, predictions, strict=True)]
                metrics = score(scored, "predicted")
                metrics["teacher_agreement"] = sum(r["predicted"] == r[source] for r in scored) / len(scored)
                evaluation[name] = metrics
                if name in ("template_full", "generated"):
                    recorded.extend({"id": row["id"], "source": source, "seed": seed,
                                     "prediction": row["predicted"]} for row in scored)
            elapsed = time.monotonic() - started
            print(f"{source} seed {seed}: {elapsed:.1f}s "
                  f"generated accuracy {evaluation['generated']['accuracy']:.1%}", flush=True)
            results["runs"].append({"source": source, "seed": seed, "seconds": elapsed, "evaluation": evaluation})
            if source == "ministral" and seed == SEEDS[0]:
                model.save_pretrained(args.checkpoint)
                tokenizer.save_pretrained(args.checkpoint)
            del model
        runs = [run["evaluation"] for run in results["runs"] if run["source"] == source]
        results["means"][source] = {
            name: {metric: mean(run[name][metric] for run in runs)
                   for metric in ("accuracy", "macro_f1", "teacher_agreement")}
            for name in slices
        }
    (args.input / "student_predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in recorded))
    write_json(args.input / "student_metrics.json", results)


if __name__ == "__main__":
    main()
