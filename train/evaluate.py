"""Slice the student against human gold, and score the teacher->student cascade.

Writes results/eval.json. Everything the Space displays comes from that file, so
no number on the page is hand-typed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data.generate import student_text  # noqa: E402

LABELS = ["other", "paycheck", "rent"]
L2I = {lab: i for i, lab in enumerate(LABELS)}


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open()]


def infer(model_dir: Path, data: list[dict]) -> list[int]:
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    texts = [student_text(r) for r in data]
    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            enc = tok(texts[i:i + 256], padding=True, truncation=True, max_length=64, return_tensors="pt")
            preds.extend(model(**enc).logits.argmax(-1).tolist())
    return [LABELS[p] for p in preds]


def prf(gold: list[str], pred: list[str]) -> dict:
    per = {}
    for lab in LABELS:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[lab] = {"n": sum(g == lab for g in gold), "precision": round(prec, 4),
                    "recall": round(rec, 4), "f1": round(f1, 4)}
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    return {"accuracy": round(acc, 4), "per_label": per, "n": len(gold)}


def by_key(gold: list[str], pred: list[str], keys: list[str], label: str) -> dict:
    buckets = defaultdict(lambda: [0, 0])
    for g, p, k in zip(gold, pred, keys):
        buckets[k][0] += g == label
        buckets[k][1] += p == label
    return {k: {"gold": v[0], "pred": v[1], "delta": v[1] - v[0]} for k, v in sorted(buckets.items())}


def main() -> None:
    gold_rows = rows(ROOT / "data/gold_holdout.teacher.jsonl")
    gold = [r["label"] for r in gold_rows]
    teacher = [r["teacher_label"] for r in gold_rows]
    silver_rows = rows(ROOT / "data/silver_test.teacher.jsonl")
    teacher_silver = [r["teacher_label"] for r in silver_rows]

    out: dict = {"n": {"gold": len(gold), "silver_test": len(silver_rows)},
                 "teacher_vs_gold": prf(gold, teacher)}

    def acc_slice(preds, key):
        return {k: round(sum(g == p for g, p, r in zip(gold, preds, gold_rows) if r[key] == k)
                         / max(1, sum(r[key] == k for r in gold_rows)), 4)
                for k in sorted({r[key] for r in gold_rows})}

    out["teacher_vs_gold"]["by_family"] = acc_slice(teacher, "family")
    out["teacher_vs_gold"]["by_archetype"] = acc_slice(teacher, "archetype")

    for name in ("student_silver", "student_uniform", "student_targeted"):
        d = ROOT / name
        if not d.exists():
            continue
        pred = infer(d, gold_rows)
        entry = prf(gold, pred)
        entry["silver_agreement"] = round(
            sum(a == b for a, b in zip(infer(d, silver_rows), teacher_silver)) / len(silver_rows), 4)
        entry["by_family"] = {
            fam: round(sum(g == p for g, p, r in zip(gold, pred, gold_rows) if r["family"] == fam)
                       / max(1, sum(r["family"] == fam for r in gold_rows)), 4)
            for fam in sorted({r["family"] for r in gold_rows})
        }
        entry["by_archetype"] = {
            a: round(sum(g == p for g, p, r in zip(gold, pred, gold_rows) if r["archetype"] == a)
                     / max(1, sum(r["archetype"] == a for r in gold_rows)), 4)
            for a in sorted({r["archetype"] for r in gold_rows})
        }
        entry["confusion"] = {
            g: dict(Counter(p for gg, p in zip(gold, pred) if gg == g)) for g in LABELS}
        out[name] = entry

    # cascade: stage-1 picks paycheck or rent, stage-2 only fires when stage-1 abstains
    if "student_silver" in out:
        pred = infer(ROOT / "student_silver", gold_rows)
        ctx = [r["archetype"] for r in gold_rows]
        out["paycheck_by_archetype"] = by_key(gold, pred, ctx, "paycheck")
        out["rent_by_archetype"] = by_key(gold, pred, ctx, "rent")

    dest = ROOT / "results" / "eval.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, sort_keys=True))
    print(json.dumps({k: v for k, v in out.items() if k != "n"}, indent=2)[:3000])


if __name__ == "__main__":
    main()
