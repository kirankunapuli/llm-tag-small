"""Fold results/eval.json into the single data.json the Space reads.

Every number on the page comes from here; nothing is typed into the HTML by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPACE = ROOT / "spaces" / "tag-small"
DATA = ROOT / "data"

WHY = {
    "employer_named": "payroll keyword present",
    "payroll_brand": "the platform brand is the keyword",
    "employer_opaque": "payroll platform name, no keyword",
    "gig_payout": "marketplace payout, no keyword",
    "payroll_spelled": "payroll misspelt, no keyword",
    "employer_llc": "holding company name, no keyword",
    "landlord_named": "rent keyword present",
    "rent_brand": "operator name carries rent",
    "landlord_opaque": "management company, no rent keyword",
    "landlord_portal": "portal or unit code only",
    "rent_lease": "lease language, no rent keyword",
    "payroll_advance": "<code>PAYROLL</code> fires on a payday lender",
    "rent_like": "property-shaped debits that are not rent",
    "payroll_reversal": "<code>PAYROLL</code> fires on a reversal",
    "rent_reversal": "rent keyword fires on a refund",
    "merchant": "no keyword, abstains correctly",
    "utility_bill": "no keyword, abstains correctly",
    "insurance": "<code>RENTERS</code> fires the rent rule",
    "transfer_in": "no keyword, abstains correctly",
    "refund": "no keyword, abstains correctly",
    "cash": "no keyword, abstains correctly",
    "subscription": "no keyword, abstains correctly",
    "mortgage": "no keyword; a loan, not rent",
    "tuition": "no keyword, abstains correctly",
    "charity": "no keyword, abstains correctly",
}


def student_text(t: dict) -> str:
    return " | ".join([t["direction"], t["code"], t["descriptor"],
                       t["amount_bucket"], t["history_bucket"]])


def uniq(rows: list[dict]) -> int:
    return len({student_text(r) for r in rows})


def main() -> None:
    ev = json.loads((ROOT / "results" / "eval.json").read_text())
    sizes = json.loads((ROOT / "results" / "export.json").read_text())
    gold = [json.loads(l) for l in (DATA / "gold_holdout.teacher.jsonl").open()]
    train = [json.loads(l) for l in (DATA / "train.teacher.jsonl").open()]

    labels = {f: next(r["label"] for r in gold if r["family"] == f) for f in WHY}
    n_fam = {f: sum(r["family"] == f for r in gold) for f in WHY}
    tch = ev["teacher_vs_gold"]
    silver = ev["student_silver"]

    hard = sorted([f for f in WHY if tch["by_family"][f] < 0.5], key=lambda f: tch["by_family"][f])

    out: dict = {
        "corpus": {
            "rows": len(train),
            "unique_tuples": uniq(train),
            "families": len(WHY),
            "splits": {"train": len(train),
                       "silver_test": sum(1 for _ in (DATA / "silver_test.jsonl").open()),
                       "gold_holdout": len(gold)},
            "labels": {k: sum(r["label"] == k for r in train) for k in ("other", "paycheck", "rent")},
        },
        "teacher_vs_gold": {"accuracy": tch["accuracy"], "per_label": tch["per_label"]},
        "student_silver": {
            "accuracy": silver["accuracy"],
            "silver_agreement": silver["silver_agreement"],
            "n": silver["n"],
            "confusion": silver["confusion"],
            "per_label": silver["per_label"],
        },
        "size_mb": sizes["onnx/model_quantized.onnx"],
        "traps": [],
        "hard": hard,
        "families": sorted(
            [{"family": f, "label": labels[f], "n": n_fam[f],
              "teacher": tch["by_family"][f], "student": silver["by_family"][f], "why": WHY[f]}
             for f in WHY],
            key=lambda r: (r["teacher"], -r["n"]),
        ),
        "archetypes": [
            {"archetype": a, "n": sum(r["archetype"] == a for r in gold),
             "teacher": tch["by_archetype"][a],
             "student": silver["by_archetype"][a]}
            for a in silver["by_archetype"]
        ],
    }

    runs = [("silver only", "student_silver"), ("uniform 8%", "student_uniform"),
            ("targeted 8%", "student_targeted")]
    if all(k in ev for _, k in runs):
        def hard_acc(d):
            return round(sum(d["by_family"][f] * n_fam[f] for f in hard) / sum(n_fam[f] for f in hard), 4)

        targeted = [json.loads(l) for l in (DATA / "audit_targeted.jsonl").open()]
        out["audit"] = {
            "rows": [{"name": n, "human": 0 if k == "student_silver" else len(targeted),
                      "agree": ev[k]["silver_agreement"], "gold": ev[k]["accuracy"],
                      "hard": hard_acc(ev[k])} for n, k in runs],
            "budget": len(targeted),
            "pool": out["corpus"]["unique_tuples"],
            "targeted_hard_share": round(sum(r["family"] in hard for r in targeted) / len(targeted), 4),
            "targeted_wrong_share": round(
                sum(r["teacher_label"] != r["label"] for r in targeted) / len(targeted), 4),
        }

    import importlib.util
    import re

    spec = importlib.util.spec_from_file_location("gen", DATA / "generate.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    FAMILIES = gen.FAMILIES

    def skeleton(text: str) -> str:
        return re.sub(r"[^a-z]", "", text.replace("{EMP}", "").lower())

    out["traps"] = sorted(
        {(f, skeleton(t)) for f in hard for t in FAMILIES[f][6]}, key=lambda x: (x[0], x[1]))
    out["traps"] = [{"family": f, "skeleton": s} for f, s in out["traps"]]

    (SPACE / "data.json").write_text(json.dumps(out, indent=2, sort_keys=False) + "\n")
    print(json.dumps({"teacher": out["teacher_vs_gold"]["accuracy"],
                      "student_gold": silver["accuracy"],
                      "student_agree": silver["silver_agreement"],
                      "hard": hard,
                      "audit": (out.get("audit") or {}).get("rows")}, indent=2))


if __name__ == "__main__":
    main()
