"""Build the evidence bundle consumed by the static Hugging Face Space."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark_teacher import ROOT, write_json

RESULTS = ROOT / "results" / "teacher"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", type=Path, default=ROOT / "results" / "teacher_full")
    args = parser.parse_args()
    student_root = args.expanded
    cohort = json.loads((student_root / "manifest.json").read_text())
    expanded_comparison = json.loads((student_root / "comparison.json").read_text())
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    pilot = json.loads((RESULTS / "student_metrics.json").read_text())
    student = json.loads((student_root / "student_metrics.json").read_text())
    generated = [json.loads(line) for line in (RESULTS / "generated_predictions.jsonl").read_text().splitlines()]
    if student["training_rows"] != cohort["eligible_rows"]:
        raise ValueError("Student metrics do not match the expanded cohort.")
    comparisons = []
    for title, key in (("Original template holdout", "template_full"),
                       ("Templates with unseen inputs", "template_unseen_teacher"),
                       ("Model-written descriptions, all", "generated"),
                       ("Model-written descriptions, reviewed", "generated_reviewed")):
        pair = metrics[key]
        comparisons.append({
            "name": title, "key": key, "n": pair["rules"]["n"], "teacher": pair,
            "student": {source: values[key] for source, values in student["means"].items()},
            "pilot_student": pilot["means"]["ministral"][key],
        })
    # Display one fixed training run rather than mixing checkpoints across cases.
    seed = student["seeds"][0]
    predictions = {}
    with (student_root / "student_predictions.jsonl").open() as records:
        for line in records:
            row = json.loads(line)
            if row["source"] == "ministral" and row["seed"] == seed:
                predictions[row["id"]] = row["prediction"]
    reviewed = {row["id"]: row for row in generated if not row["review_note"]}
    presets = (
        ("Employer payroll", "salary-02",
         "EMPLOYEE DIRECT DEPOSIT is a visible clue that the incoming payment is wages."),
        ("Payroll provider", "payroll_processor-04",
         "WEEKLY PAYROLL points to wages even though a payroll provider appears on the statement."),
        ("Apartment rent", "apartment_rent-01",
         "TALLWOOD APTS suggests an apartment payment. The statement gives the models a recognizable housing clue."),
        ("Property manager", "opaque_property_manager-08",
         "The statement names a management company, but gives no explicit rent or lease wording."),
        ("Payday advance", "salary_advance-01",
         "PAYROLL appears in the description, but ADVANCE is the clue that this is borrowed money."),
        ("Rent refund", "rent_refund-02",
         "The money moves into the account. CREDIT and AUTO-REVERSAL point to a refund of an earlier rent payment."),
        ("Rent with a short reference", "apartment_rent-11",
         "TW1200 is a short reference. The debit and amount show money leaving the account, but the statement omits who received it and what it paid for. Compare it with Apartment rent, where TALLWOOD APTS provides a housing clue."),
    )
    examples = [
        {**reviewed[row_id], "title": title, "reading": reading, "student": predictions[row_id]}
        for title, row_id, reading in presets
    ]
    slices = expanded_comparison["slices"]
    reviewed = slices["generated_reviewed"]
    diagnostic = {
        "agreement": {name: reviewed[name]["mean"]["teacher_agreement"] for name in ("pilot", "expanded")},
        "per_class": [
            {"label": label, **{
                metric: sum(run["metrics"]["per_label"][label][metric]
                            for run in reviewed["expanded"]["runs"]) / len(reviewed["expanded"]["runs"])
                for metric in ("precision", "recall", "f1")
            }}
            for label in ("paycheck", "rent", "other")
        ],
        "unseen_description": {
            key: value["mean"]["accuracy"] if key != "n" else value
            for key, value in slices["unseen_normalized_descriptor"].items()
        },
    }
    write_json(ROOT / "spaces" / "tag-small" / "benchmark.json", {
        "comparisons": comparisons, "examples": examples,
        "example_seed": seed, "training_rows": student["training_rows"], "diagnostic": diagnostic,
    })


if __name__ == "__main__":
    main()
