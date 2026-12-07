"""Compare the pilot and expanded students on the same saved evaluation rows."""
from __future__ import annotations

import json
from collections import defaultdict
from statistics import mean
import unicodedata

from benchmark_teacher import ROOT, score, visible, write_json
from expand_training import BASELINE, DEST, read_rows


def descriptor_key(value):
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join("".join(char if char.isalnum() else " " for char in normalized).split())


def evaluate(rows, predictions):
    runs = []
    for seed, labels in sorted(predictions.items()):
        scored = [{**row, "prediction": labels[row["id"]]} for row in rows]
        metrics = score(scored, "prediction")
        metrics["teacher_agreement"] = mean(row["prediction"] == row["ministral"] for row in scored)
        runs.append({"seed": seed, "metrics": metrics})
    return {
        "runs": runs,
        "mean": {
            key: mean(run["metrics"][key] for run in runs)
            for key in ("accuracy", "macro_f1", "teacher_agreement")
        },
    }


def main():
    pilot = json.loads((BASELINE / "student_metrics.json").read_text())
    full = json.loads((DEST / "student_metrics.json").read_text())
    manifest = json.loads((DEST / "manifest.json").read_text())
    for setting in ("base", "revision", "seeds", "batch_size", "epochs", "lr"):
        if pilot[setting] != full[setting]:
            raise ValueError(f"Training setting differs: {setting}")
    original, generated = [
        read_rows(BASELINE / name) for name in ("template_predictions.jsonl", "generated_predictions.jsonl")
    ]
    for name in ("template_predictions.jsonl", "generated_predictions.jsonl"):
        if (BASELINE / name).read_bytes() != (DEST / name).read_bytes():
            raise ValueError(f"The expanded run changed the frozen evaluation set: {name}")
    training = read_rows(DEST / "distillation_train.jsonl")
    if len(training) != manifest["eligible_rows"] or len(training) != full["training_rows"]:
        raise ValueError("Expanded training count disagrees with the run manifest")
    if {visible(row) for row in training} & {visible(row) for row in original + generated}:
        raise ValueError("A held-out input appeared in the expanded training set")
    seen = {descriptor_key(row["descriptor"]) for row in training}
    sets = {
        "template_full": original,
        "generated": generated,
        "generated_reviewed": [row for row in generated if not row["review_note"]],
        "unseen_normalized_descriptor": [
            row for row in original if descriptor_key(row["descriptor"]) not in seen
        ],
    }
    comparison = {"cohorts": {"pilot": pilot["training_rows"], "expanded": full["training_rows"]},
                  "slices": {name: {"n": len(rows)} for name, rows in sets.items()}}
    for cohort, directory in (("pilot", BASELINE), ("expanded", DEST)):
        runs = defaultdict(dict)
        for row in read_rows(directory / "student_predictions.jsonl"):
            if row["source"] == "ministral":
                if row["id"] in runs[row["seed"]]:
                    raise ValueError(f"Duplicate recorded student prediction: {row['id']}")
                runs[row["seed"]][row["id"]] = row["prediction"]
        if sorted(runs) != sorted(full["seeds"]):
            raise ValueError(f"Saved predictions are missing a seed: {cohort}")
        for name, rows in sets.items():
            comparison["slices"][name][cohort] = evaluate(rows, runs)
    write_json(DEST / "comparison.json", comparison)


if __name__ == "__main__":
    main()
