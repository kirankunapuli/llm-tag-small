"""Pattern teacher: a deterministic stand-in for the frozen 8B labeler.

The real workflow sends a prompted tuple to Ministral-3-8B-Instruct and reads a
yes/no score at threshold 0.5. That needs a GPU and a licence we do not have in
a browser demo, so this file keeps the *interface* and replaces the model with an
explicit rule table. Every coefficient below is visible on the Space page.

Two properties are deliberate, because they are what the real prompt did:

* the teacher never reads ``history_bucket`` (the real prompt ran with
  ``use_history = false``), so it cannot separate a recurring salary deposit from
  a one-off credit with the same descriptor;
* it is a keyword matcher, so ``PAYROLL`` inside a payday-advance descriptor
  fires as hard as ``PAYROLL`` inside an employer descriptor.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

PAYCHECK, RENT, OTHER = "paycheck", "rent", "other"

PAYROLL_TOKENS = ("payroll", "direct dep", "salary", "adp", "gusto", "paychex", "deel")
RENT_TOKENS = ("rent", "apartment", "leasing", "property", "realty")
MGMT_TOKENS = ("mgmt", "management")

# (feature, weight) — published verbatim on the Space page
PAYCHECK_RULES = [
    ("descriptor matches a payroll token", 2.8),
    ("direction is credit", 0.8),
    ("code is PPD", 0.9),
    ("amount bucket is medium or high", 0.4),
    ("bias", -2.2),
]
RENT_RULES = [
    ("descriptor matches a rent token", 2.9),
    ("direction is debit", 0.7),
    ("amount bucket is high or very_high", 0.5),
    ("descriptor matches mgmt / management", 0.6),
    ("bias", -2.4),
]
THRESHOLD = 0.5


def _has(desc: str, tokens: tuple[str, ...]) -> bool:
    return any(t in desc for t in tokens)


def paycheck_features(t: dict) -> list[tuple[str, float]]:
    d = t["descriptor"].lower()
    return [
        ("descriptor matches a payroll token", 2.8 if _has(d, PAYROLL_TOKENS) else 0.0),
        ("direction is credit", 0.8 if t["direction"] == "credit" else 0.0),
        ("code is PPD", 0.9 if t["code"] == "PPD" else 0.0),
        ("amount bucket is medium or high", 0.4 if t["amount_bucket"] in ("medium", "high") else 0.0),
    ]


def rent_features(t: dict) -> list[tuple[str, float]]:
    d = t["descriptor"].lower()
    return [
        ("descriptor matches a rent token", 2.9 if _has(d, RENT_TOKENS) else 0.0),
        ("direction is debit", 0.7 if t["direction"] == "debit" else 0.0),
        ("amount bucket is high or very_high", 0.5 if t["amount_bucket"] in ("high", "very_high") else 0.0),
        ("descriptor matches mgmt / management", 0.6 if _has(d, MGMT_TOKENS) else 0.0),
    ]


def score(feats: list[tuple[str, float]], bias: float) -> float:
    return 1.0 / (1.0 + math.exp(-(sum(w for _, w in feats) + bias)))


def label(t: dict) -> dict:
    p_pay = score(paycheck_features(t), -2.2)
    p_rent = score(rent_features(t), -2.4)
    if p_pay >= THRESHOLD and p_pay >= p_rent:
        lab, conf = PAYCHECK, p_pay
    elif p_rent >= THRESHOLD:
        lab, conf = RENT, p_rent
    else:
        lab, conf = OTHER, 1.0 - max(p_pay, p_rent)
    out = dict(t)
    out.update({"teacher_label": lab, "teacher_conf": round(conf, 4),
                "p_paycheck": round(p_pay, 4), "p_rent": round(p_rent, 4)})
    return out


def label_file(src: Path, dst: Path) -> None:
    with src.open() as fh, dst.open("w") as out:
        for line in fh:
            out.write(json.dumps(label(json.loads(line)), sort_keys=True) + "\n")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for name in ("train", "silver_test", "gold_holdout"):
        rows = [json.loads(l) for l in (here / f"{name}.jsonl").open()]
        for r in rows:
            r.update({k: v for k, v in label(r).items() if k.startswith(("teacher_", "p_"))})
        with (here / f"{name}.teacher.jsonl").open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        agree = sum(r["teacher_label"] == r["label"] for r in rows) / len(rows)
        print(f"{name:13s} n={len(rows):6d}  teacher-gold agreement={agree:.3f}")
