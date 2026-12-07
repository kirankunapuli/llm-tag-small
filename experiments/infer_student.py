"""Run a trained MiniLM checkpoint on bank statement entries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from benchmark_teacher import ROOT, write_json


def predict_transactions(checkpoint, transactions, device):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
    encoded = tokenizer(transactions, padding=True, truncation=True, max_length=64, return_tensors="pt")
    with torch.inference_mode():
        probabilities = model(**encoded.to(device)).logits.softmax(dim=-1).tolist()
    results = []
    for text, values in zip(transactions, probabilities, strict=True):
        scores = {model.config.id2label[i]: value for i, value in enumerate(values)}
        results.append({"input": text, "prediction": max(scores, key=scores.get), "scores": scores})
    return {"device": torch.cuda.get_device_name() if device == "cuda" else device, "predictions": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "student_ministral_full")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("transactions", nargs="+", help="direction | code | description | amount bucket | history")
    args = parser.parse_args()
    evidence = predict_transactions(args.checkpoint, args.transactions, args.device)
    if args.output:
        write_json(args.output, evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
