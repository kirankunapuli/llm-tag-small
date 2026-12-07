"""Distil the pattern teacher's labels into a browser-sized encoder.

Trains sentence-transformers/all-MiniLM-L6-v2 (22M params, 6 layers) as a
3-class sequence classifier on silver labels. `--audit` mixes human-gold labels
from the audited slice, which is the remedy the Space's last panel measures.

    python train/train_student.py --out student_silver
    python train/train_student.py --audit data/audit.jsonl --out student_audited
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data.generate import student_text  # noqa: E402

LABELS = ["other", "paycheck", "rent"]
L2I = {lab: i for i, lab in enumerate(LABELS)}
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load(path: Path, gold: bool, dedupe: bool = True) -> list[tuple[str, int]]:
    """One row per unique tuple: the teacher was asked once per tuple and every
    transaction row with that tuple inherits the answer, so duplicates carry no
    extra information and let one pattern outvote another."""
    key = "label" if gold else "teacher_label"
    seen: set[str] = set()
    out: list[tuple[str, int]] = []
    for r in map(json.loads, path.open()):
        t = student_text(r)
        if dedupe and t in seen:
            continue
        seen.add(t)
        out.append((t, L2I[r[key]]))
    return out


def batches(rows, bs, tok, shuffle, drop_last=True):
    if shuffle:
        random.shuffle(rows)
    stop = len(rows) - bs + 1 if drop_last else len(rows)
    for i in range(0, stop, bs):
        chunk = rows[i:i + bs]
        enc = tok([t for t, _ in chunk], padding=True, truncation=True, max_length=64, return_tensors="pt")
        yield enc, torch.tensor([y for _, y in chunk])


@torch.no_grad()
def predict(model, tok, rows, bs=256):
    model.eval()
    preds = []
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        enc = tok([t for t, _ in chunk], padding=True, truncation=True, max_length=64, return_tensors="pt")
        preds.extend(model(**enc.to(model.device)).logits.argmax(-1).tolist())
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="student_silver")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--audit", type=Path, help="audited jsonl whose `label` is human gold")
    ap.add_argument("--replace", action="store_true",
                    help="replace the silver label of audited rows instead of adding them")
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(8)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I)

    silver = load(ROOT / "data/train.teacher.jsonl", gold=False)
    if args.audit:
        audited = load(args.audit, gold=True)
        if args.replace:
            seen = {t for t, _ in audited}
            before = len(silver)
            silver = [r for r in silver if r[0] not in seen]
            print(f"replaced {before - len(silver):,} silver rows with human labels")
        silver = silver + audited
        print(f"train rows {len(silver):,} ({len(audited):,} gold-audited)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total = args.epochs * (len(silver) // args.bs)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.0,
                                              total_iters=max(total, 1))
    t0 = time.time()
    step = 0
    for ep in range(args.epochs):
        model.train()
        running = 0.0
        for enc, y in batches(silver, args.bs, tok, shuffle=True):
            loss = model(**enc, labels=y).loss
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            running += loss.item()
            step += 1
            if step % 50 == 0:
                print(f"  ep{ep + 1} step {step}/{total} loss {running / 50:.4f} "
                      f"{time.time() - t0:.0f}s", flush=True)
                running = 0.0

    silver_test = load(ROOT / "data/silver_test.teacher.jsonl", gold=False, dedupe=False)
    gold_holdout = load(ROOT / "data/gold_holdout.teacher.jsonl", gold=True, dedupe=False)
    p_silver = predict(model, tok, silver_test)
    p_gold = predict(model, tok, gold_holdout)
    agree = sum(a == y for a, (_, y) in zip(p_silver, silver_test)) / len(silver_test)
    acc = sum(a == y for a, (_, y) in zip(p_gold, gold_holdout)) / len(gold_holdout)
    print(f"\nsilver-test agreement {agree:.4f} | human-gold accuracy {acc:.4f} | {time.time() - t0:.0f}s")

    dest = ROOT / args.out
    model.save_pretrained(dest)
    tok.save_pretrained(dest)
    (dest / "run.json").write_text(json.dumps(
        {"out": args.out, "audit": bool(args.audit), "epochs": args.epochs, "bs": args.bs,
         "lr": args.lr, "silver_agreement": round(agree, 4), "gold_accuracy": round(acc, 4),
         "train_rows": len(silver), "seconds": round(time.time() - t0)}, indent=2))


if __name__ == "__main__":
    main()
