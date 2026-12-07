"""Stage the additive v2 dataset configuration for a Hub upload."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from benchmark_teacher import FIELDS, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    output = args.destination / "v2"
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "results" / "teacher"
    shutil.copyfile(ROOT / "DATASET_CARD.md", args.destination / "README.md")
    for filename in ("manifest.json", "gpu.json", "metrics.json", "student_metrics.json", "student_predictions.jsonl"):
        shutil.copyfile(source / filename, output / filename)
    for filename in ("transaction_scenarios.json", "generated_review.json"):
        shutil.copyfile(Path(__file__).with_name(filename), output / filename)
    columns = ("id", *FIELDS, "history_bucket", "family", "label", "rules", "ministral", "scenario", "wording", "review_note")
    for split, filename in (
        ("train", "distillation_train.jsonl"),
        ("template_holdout", "template_predictions.jsonl"),
        ("generated_holdout", "generated_predictions.jsonl"),
    ):
        with (output / f"{split}.jsonl").open("w") as dest:
            for line in (source / filename).read_text().splitlines():
                row = json.loads(line)
                dest.write(json.dumps({name: row.get(name, "") for name in columns}) + "\n")


if __name__ == "__main__":
    main()
