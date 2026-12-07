"""Fold results/eval.json into the single data.json the Space reads.

Every number on the page comes from here; nothing is typed into the HTML by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPACE = ROOT / "spaces" / "tag-small"

WHY = {
    "employer_named": "control; the keyword fires on the descriptor",
    "employer_opaque": "no payroll keyword in the descriptor; teacher abstains",
    "payroll_advance": "<code>PAYROLL</code> fires on a debit into a payday lender",
    "landlord_named": "control; a rent keyword is present",
    "landlord_opaque": "management company, no rent keyword",
    "rent_like": "recurring property-shaped debits that are not rent",
    "transfer_in": "control; no keyword, correctly abstains",
    "merchant": "control; no keyword, correctly abstains",
}
LABELS = {
    "employer_named": "paycheck", "employer_opaque": "paycheck", "payroll_advance": "other",
    "landlord_named": "rent", "landlord_opaque": "rent", "rent_like": "other",
    "transfer_in": "other", "merchant": "other",
}
HARD = ["employer_opaque", "payroll_advance", "landlord_opaque", "rent_like"]


def main() -> None:
    ev = json.loads((ROOT / "results" / "eval.json").read_text())
    sizes = json.loads((ROOT / "results" / "export.json").read_text())
    rows = [json.loads(l) for l in (ROOT / "data" / "gold_holdout.teacher.jsonl").open()]
    n_fam = {f: sum(r["family"] == f for r in rows) for f in WHY}

    silver = ev["student_silver"]
    out: dict = {
        "teacher_vs_gold": {"accuracy": ev["teacher_vs_gold"]["accuracy"], "per_label": ev["teacher_vs_gold"]["per_label"]},
        "student_silver": {
            "accuracy": silver["accuracy"],
            "silver_agreement": silver["silver_agreement"],
            "n": silver["n"],
            "confusion": silver["confusion"],
            "per_label": silver["per_label"],
        },
        "size_mb": sizes["onnx/model_quantized.onnx"],
        "families": [
            {"family": f, "label": LABELS[f], "n": n_fam[f],
             "teacher": ev["teacher_vs_gold"]["by_family"][f],
             "student": silver["by_family"][f], "why": WHY[f]}
            for f in WHY
        ],
        "archetypes": [
            {"archetype": a, "n": sum(r["archetype"] == a for r in rows),
             "teacher": ev["teacher_vs_gold"]["by_archetype"][a],
             "student": silver["by_archetype"][a]}
            for a in silver["by_archetype"]
        ],
    }

    runs = [("silver only", "student_silver"), ("uniform 8%", "student_uniform"),
            ("targeted 8%", "student_targeted")]
    if all(k in ev for _, k in runs):
        def hard(d):
            return round(sum(d["by_family"][f] * n_fam[f] for f in HARD) / sum(n_fam[f] for f in HARD), 4)

        targeted = [json.loads(l) for l in (ROOT / "data" / "audit_targeted.jsonl").open()]
        out["audit"] = {
            "rows": [{"name": n, "human": 0 if k == "student_silver" else len(targeted),
                      "agree": ev[k]["silver_agreement"], "gold": ev[k]["accuracy"],
                      "hard": hard(ev[k])} for n, k in runs],
            "budget": len(targeted),
            "pool": 24_000,
            "targeted_hard_share": round(sum(r["family"] in HARD for r in targeted) / len(targeted), 4),
            "targeted_wrong_share": round(
                sum(r["teacher_label"] != r["label"] for r in targeted) / len(targeted), 4),
        }

    (SPACE / "data.json").write_text(json.dumps(out, indent=2, sort_keys=False) + "\n")
    print(json.dumps({"teacher": out["teacher_vs_gold"]["accuracy"],
                      "student_gold": silver["accuracy"],
                      "student_agree": silver["silver_agreement"],
                      "audit": (out.get("audit") or {}).get("rows")}, indent=2))


if __name__ == "__main__":
    main()
