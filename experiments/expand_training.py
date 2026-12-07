"""Label the complete eligible training pool and preserve the original evaluation sets."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time

import benchmark_teacher as teacher
from data.generate import sample, student_text

ROOT = teacher.ROOT
BASELINE = ROOT / "results" / "teacher"
DEST = ROOT / "results" / "teacher_full"
BATCH_SIZE = 12


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--url", default=teacher.URL)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    teacher.URL = args.url
    args.output.mkdir(parents=True, exist_ok=True)

    baseline = json.loads((args.baseline / "manifest.json").read_text())
    models = {item["name"]: item["digest"] for item in teacher.api("/api/tags")["models"]}
    model = baseline["model"]
    if models.get(model) != baseline["digest"] or baseline["tag_prompt"] != teacher.TAG_PROMPT:
        raise SystemExit("The local model and labeling prompt must match the original run.")

    template = read_rows(args.baseline / "template_predictions.jsonl")
    generated = read_rows(args.baseline / "generated_predictions.jsonl")
    holdout = {teacher.visible(row) for row in template + generated}
    rng = random.Random(20261207)
    original_train, original_rule_test = [sample(rng, size) for size in (24_000, 3_000)]
    eligible = [
        {**row, "id": f"full-{split}-{i:05}", "original_split": split}
        for split, rows in (("train", original_train), ("rule-test", original_rule_test))
        for i, row in enumerate(rows, 1)
        if teacher.visible(row) not in holdout
    ]
    keys = {teacher.visible(row) for row in eligible}
    cached = {teacher.visible(row): row["ministral"]
              for row in read_rows(args.baseline / "distillation_train.jsonl")}
    if not cached.keys() <= keys:
        raise SystemExit("The expanded cohort must include all original training inputs.")
    manifest = {
        "model": model, "digest": models[model], "tag_prompt": teacher.TAG_PROMPT,
        "batch_size": BATCH_SIZE, "workers": args.workers, "baseline_inputs": len(cached),
        "source_splits": {"train": len(original_train), "original_rule_test": len(original_rule_test)},
        "eligible_rows": len(eligible), "distinct_student_inputs": len({student_text(row) for row in eligible}),
        "distinct_teacher_inputs": len(keys), "excluded_overlapping_rows": 27_000 - len(eligible),
        "new_teacher_inputs": len(keys - cached.keys()),
        "holdout_sha256": {name: hashlib.sha256((args.baseline / name).read_bytes()).hexdigest()
                           for name in ("template_predictions.jsonl", "generated_predictions.jsonl")},
    }
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise SystemExit("Cohort or run configuration changed. Choose a new --output directory.")
    teacher.write_json(manifest_path, manifest)

    pending = sorted(keys - cached.keys())
    random.Random(77).shuffle(pending)
    journal = args.output / "label_batches.jsonl"
    existing = read_rows(journal) if journal.exists() else []
    added = 0
    for record in existing:
        labels = record["labels"]
        if record["offset"] != added or not 1 <= len(labels) <= BATCH_SIZE or set(labels) - set(teacher.LABELS.values()):
            raise SystemExit("Invalid labeling checkpoint.")
        cached.update(zip(pending[added:added + len(labels)], labels, strict=True))
        added += len(labels)

    print(f"{len(eligible):,} rows, {len(keys):,} unique teacher inputs, "
          f"{len(pending) - added:,} new labels remaining", flush=True)
    started = time.monotonic()
    work = [pending[i:i + BATCH_SIZE] for i in range(added, len(pending), BATCH_SIZE)]
    with journal.open("a", buffering=1) as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for batch, labels in zip(work, pool.map(lambda batch: teacher.classify(model, batch), work), strict=True):
            stream.write(json.dumps({"offset": added, "labels": labels}) + "\n")
            cached.update(zip(batch, labels, strict=True))
            added += len(batch)
            if added % 240 == 0 or added == len(pending):
                print(f"{added:,}/{len(pending):,} new labels in {time.monotonic() - started:.0f}s", flush=True)

    for row in eligible:
        row.update(ministral=cached[teacher.visible(row)], rules=teacher.rule_label(row)["teacher_label"])
    write_rows(args.output / "distillation_train.jsonl", eligible)
    write_rows(args.output / "template_predictions.jsonl", template)
    write_rows(args.output / "generated_predictions.jsonl", generated)


if __name__ == "__main__":
    main()
