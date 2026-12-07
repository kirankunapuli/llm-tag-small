"""Build the evidence bundle consumed by the static Hugging Face Space."""
from __future__ import annotations

import json

from benchmark_teacher import ROOT, write_json

RESULTS = ROOT / "results" / "teacher"


def main():
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    student = json.loads((RESULTS / "student_metrics.json").read_text())
    generated = [json.loads(line) for line in (RESULTS / "generated_predictions.jsonl").read_text().splitlines()]
    comparisons = []
    for title, key in (("All template holdout rows", "template_full"),
                       ("Teacher input absent from original train", "template_unseen_teacher"),
                       ("LLM-written descriptors, full", "generated"),
                       ("LLM-written descriptors, reviewed", "generated_reviewed")):
        pair = metrics[key]
        comparisons.append({"name": title, "key": key, "n": pair["rules"]["n"], "teacher": pair,
                            "student": {source: values[key] for source, values in student["means"].items()}})
    examples = []
    for group in ("ministral_only", "rules_only", "both_wrong", "both_correct"):
        matches = []
        seen = set()
        for row in generated:
            if row["review_note"]:
                continue
            rules = row["label"] == row["rules"]
            ministral = row["label"] == row["ministral"]
            status = {(True, True): "both_correct", (True, False): "rules_only",
                      (False, True): "ministral_only", (False, False): "both_wrong"}[rules, ministral]
            if status == group and row["family"] not in seen:
                matches.append(row)
                seen.add(row["family"])
        examples.append({"group": group, "rows": matches})
    write_json(ROOT / "spaces" / "tag-small" / "benchmark.json", {
        "comparisons": comparisons, "examples": examples,
        "wording": metrics["generated_by_wording"], "train_n": student["training_rows"],
        "seeds": student["seeds"], "model": metrics["model"],
    })


if __name__ == "__main__":
    main()
