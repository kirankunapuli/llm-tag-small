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
    for title, key in (("Original template holdout", "template_full"),
                       ("Templates with unseen inputs", "template_unseen_teacher"),
                       ("Model-written descriptions, all", "generated"),
                       ("Model-written descriptions, reviewed", "generated_reviewed")):
        pair = metrics[key]
        comparisons.append({"name": title, "key": key, "n": pair["rules"]["n"], "teacher": pair,
                            "student": {source: values[key] for source, values in student["means"].items()}})
    # Display one fixed training run rather than mixing checkpoints across cases.
    seed = student["seeds"][0]
    predictions = {}
    with (RESULTS / "student_predictions.jsonl").open() as records:
        for line in records:
            row = json.loads(line)
            if row["source"] == "ministral" and row["seed"] == seed:
                predictions[row["id"]] = row["prediction"]
    reviewed = {row["id"]: row for row in generated if not row["review_note"]}
    presets = (
        ("Employer payroll", "salary-02"),
        ("Payroll provider", "payroll_processor-04"),
        ("Apartment rent", "apartment_rent-01"),
        ("Property manager", "opaque_property_manager-08"),
        ("Payday advance", "salary_advance-01"),
        ("Rent refund", "rent_refund-02"),
        ("Rent with a short reference", "apartment_rent-11"),
    )
    examples = [
        {**reviewed[row_id], "title": title, "student": predictions[row_id]}
        for title, row_id in presets
    ]
    write_json(ROOT / "spaces" / "tag-small" / "benchmark.json", {
        "comparisons": comparisons, "examples": examples,
        "example_seed": seed,
    })


if __name__ == "__main__":
    main()
