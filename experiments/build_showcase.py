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
    write_json(ROOT / "spaces" / "tag-small" / "benchmark.json", {
        "comparisons": comparisons, "examples": examples,
        "example_seed": seed,
    })


if __name__ == "__main__":
    main()
