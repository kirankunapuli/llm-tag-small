"""Score the released q8 encoder against the frozen holdouts and its PyTorch parent."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from benchmark_teacher import ROOT, score, write_json
from data.generate import student_text
from expand_training import BASELINE, DEST, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--run", type=Path, default=DEST)
    parser.add_argument("--holdouts", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "teacher_full" / "onnx_metrics.json")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config = json.loads((args.model / "config.json").read_text())
    labels = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    model_path = args.model / "onnx" / "model_quantized.onnx"
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    model_inputs = {input.name for input in session.get_inputs()}
    saved = {row["id"]: row["prediction"] for row in read_rows(args.run / "student_predictions.jsonl")
             if row["source"] == "ministral" and row["seed"] == 11}
    template = read_rows(args.holdouts / "template_predictions.jsonl")
    generated = read_rows(args.holdouts / "generated_predictions.jsonl")
    predicted = {}
    all_rows = template + generated
    for offset in range(0, len(all_rows), 128):
        rows = all_rows[offset:offset + 128]
        encoded = tokenizer([student_text(row) for row in rows], padding=True,
                            truncation=True, max_length=64, return_tensors="np")
        logits = session.run(["logits"], {key: np.asarray(value, dtype=np.int64)
                                         for key, value in encoded.items() if key in model_inputs})[0]
        predicted.update((row["id"], labels[index])
                         for row, index in zip(rows, logits.argmax(axis=-1), strict=True))
    evidence = {"seed": 11, "runtime": f"ONNX Runtime {ort.__version__}", "quantized_bytes": model_path.stat().st_size,
                "evaluation": {}}
    for name, rows in (("template_full", template), ("generated", generated),
                       ("generated_reviewed", [row for row in generated if not row["review_note"]])):
        results = score([dict(row, prediction=predicted[row["id"]]) for row in rows], "prediction")
        results["torch_agreement"] = sum(saved[row["id"]] == predicted[row["id"]] for row in rows) / len(rows)
        evidence["evaluation"][name] = results
    write_json(args.output, evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
