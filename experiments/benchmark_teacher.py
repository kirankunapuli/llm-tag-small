"""Run the paired transaction teacher benchmark using local Ollama."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
import unicodedata
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.generate import sample, student_text
from data.teacher import label as rule_label

MODEL = "ministral-3:8b-instruct-2512-q8_0"
URL = "http://127.0.0.1:11434"
FIELDS = ("direction", "code", "descriptor", "amount_bucket")
LABELS = {"P": "paycheck", "R": "rent", "O": "other"}
TAG_PROMPT = """Classify each independent bank statement row from the account holder's perspective.
P = received wages, salary, or earned gig-work payout.
R = outgoing residential rent payment.
O = other, including loan advances, refunds and reversals, reimbursements, merchant sales settlements, rental deposits, insurance, mortgage payments, and non-housing rentals.
The fields after the ID are direction, rail code, statement descriptor, and amount bucket. Use all four fields. Return a JSON object mapping every ID to its class code."""
GEN_PROMPT = """Write exactly twelve short descriptors as if the same fictional transaction
were processed by different banks and counterparties. Use 6–45 characters per
descriptor, in uppercase. Use plain statement text like "WEB FERNROOK 842 PMT"
or "ACH OLD MILL SVCS CCD". Use only letters, digits, spaces, hyphens and common
statement punctuation. Avoid Markdown and arrows. Keep the transaction and
direction consistent.
Invent company and processor names or short reference codes. Avoid actual brands,
personal names, addresses, account numbers, dollar amounts, or explanatory prose.
Order: 4 descriptors with clear category clues, then 4 with abbreviated or indirect
clues, then 4 with only a fictional alias or a short reference. Within each group,
use different wording rather than changing only the reference ID."""


def api(path, payload=None):
    request = Request(URL + path, data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def chat(model, system, content, schema, temperature, seed, tokens):
    output = api("/api/chat", {
        "model": model, "stream": False, "format": schema, "keep_alive": "15m",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "options": {"temperature": temperature, "seed": seed, "num_ctx": 4096, "num_predict": tokens},
    })
    return json.loads(output["message"]["content"])


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def normalize_descriptor(text):
    text = unicodedata.normalize("NFKD", text).upper().replace("→", " ").replace("**", "")
    text = text.encode("ascii", errors="ignore").decode()
    text = re.sub(r"[^A-Z0-9 &@*#.,:/()+_-]", " ", text)
    return " ".join(text.split()).strip(" *")


def generate_case(model, scenario, index, cache):
    path = cache / f"{scenario[0]}.json"
    if path.exists():
        return json.loads(path.read_text())
    family, reference, direction, code, amount, history, context = scenario
    schema = {"type": "array", "minItems": 12, "maxItems": 12,
              "items": {"type": "string", "minLength": 6, "maxLength": 60}}
    for attempt in range(6):
        try:
            descriptors = chat(model, GEN_PROMPT, json.dumps({
                "scenario": context, "direction": direction, "code": code, "amount_bucket": amount,
            }), schema, 0.5, 7700 + 10 * index + attempt, 1024)
            if not isinstance(descriptors, list) or any(not isinstance(d, str) for d in descriptors):
                raise ValueError("expected a list of descriptor strings")
            descriptors = [normalize_descriptor(d) for d in descriptors]
            if (len(descriptors) != 12 or len(set(descriptors)) != 12 or
                any(not 6 <= len(d) <= 60 or not d.isprintable() or "|" in d for d in descriptors)):
                raise ValueError(f"invalid length, duplicate, or delimiter in {descriptors!r}")
            rows = [{"id": f"{family}-{i+1:02}", "family": family, "scenario": context,
                     "wording": ("clear", "indirect", "opaque")[i//4], "descriptor": d,
                     "direction": direction, "code": code, "amount_bucket": amount,
                     "history_bucket": history, "label": reference} for i, d in enumerate(descriptors)]
            write_json(path, rows)
            return rows
        except ValueError as error:
            print(f"Generation retry for {family}: {error}", flush=True)
    raise RuntimeError(f"Could not generate valid descriptors for {family}")


def review_generated(rows, reasons):
    for row in rows:
        original = row["descriptor"]
        descriptor = re.sub(r"^0?" + str(int(row["id"].rsplit("-", 1)[1])) + r" ", "", original)
        descriptor = re.sub(r"\d{9,}|(?:\d{4}-){3}\d{4}", "REF", descriptor)
        row["descriptor"] = descriptor
        reason = reasons.get(row["id"], "")
        if not reason and ("OLD MILL SVCS" in descriptor or "FERNROOK 842 PMT" in descriptor):
            reason = "Copied a surface example from the descriptor generation prompt"
        row["review_note"] = reason
    counts = Counter(visible(row) for row in rows)
    for row in rows:
        if not row["review_note"] and counts[visible(row)] > 1:
            row["review_note"] = "Duplicate teacher-visible input after normalization"



def visible(row):
    return tuple(row[key] for key in FIELDS)


def classify(model, batch):
    ids = [f"{index:02d}" for index in range(1, len(batch) + 1)]
    schema = {"type": "object", "properties": {
        row_id: {"type": "string", "enum": list(LABELS)} for row_id in ids},
        "required": ids, "additionalProperties": False}
    content = "\n".join(f"{row_id} | " + " | ".join(row) for row_id, row in zip(ids, batch))
    try:
        codes = chat(model, TAG_PROMPT, content, schema, 0, 77, 512)
        if not isinstance(codes, dict) or set(codes) != set(ids) or any(c not in LABELS for c in codes.values()):
            raise ValueError("unexpected row IDs or class codes")
        return [LABELS[codes[row_id]] for row_id in ids]
    except ValueError as error:
        if len(batch) == 1:
            raise RuntimeError(f"Invalid classification for {batch[0]!r}") from error
        mid = len(batch) // 2
        return classify(model, batch[:mid]) + classify(model, batch[mid:])


def score(rows, prediction, labels=tuple(LABELS.values())):
    total = len(rows)
    correct = sum(r[prediction] == r["label"] for r in rows)
    confusion = {actual: {pred: sum(r["label"] == actual and r[prediction] == pred for r in rows)
                          for pred in labels} for actual in labels}
    per_label = {}
    for label in labels:
        support = sum(confusion[label].values())
        predicted = sum(confusion[actual][label] for actual in labels)
        tp = confusion[label][label]
        per_label[label] = {"n": support, "precision": tp / predicted if predicted else 0,
                            "recall": tp / support if support else 0,
                            "f1": 2 * tp / (support + predicted) if support + predicted else 0}
    return {"n": total, "correct": correct, "accuracy": correct / total, "confusion": confusion,
            "macro_f1": sum(item["f1"] for item in per_label.values()) / len(labels),
            "per_label": per_label}


def paired(rows):
    return {**{source: score(rows, source) for source in ("rules", "ministral")},
            "outcomes": dict(Counter(
                ("both_correct" if rules and llm else "rules_only" if rules else
                 "ministral_only" if llm else "both_wrong")
                for r in rows for rules, llm in [(r["rules"] == r["label"], r["ministral"] == r["label"])]
            ))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "teacher")
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    models = {entry["name"]: entry["digest"] for entry in api("/api/tags")["models"]}
    review_path = Path(__file__).with_name("generated_review.json")
    spec = {"model": args.model, "digest": models[args.model], "ollama": api("/api/version")["version"],
            "tag_prompt": TAG_PROMPT, "generation_prompt": GEN_PROMPT,
            "scenario_sha256": hashlib.sha256(Path(__file__).with_name("transaction_scenarios.json").read_bytes()).hexdigest(),
            "review_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
            "batch_size": 12, "student_training_rows": 2400, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest = dest / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise SystemExit("Run configuration changed. Choose a new --output directory.")
    write_json(manifest, spec)
    rng = random.Random(20261207)
    train, _, original = [sample(rng, size) for size in (24000, 3000, 3000)]
    exact_train = {student_text(r) for r in train}
    visible_train = {visible(r) for r in train}
    for index, row in enumerate(original):
        row.update(id=f"template-{index+1:04}", student_input_seen=student_text(row) in exact_train,
                   teacher_input_seen=visible(row) in visible_train)
    started = time.monotonic()
    generation_path = dest / "generated.json"
    with ThreadPoolExecutor(max_workers=2) as pool:
        if not generation_path.exists():
            scenarios = json.loads(Path(__file__).with_name("transaction_scenarios.json").read_text())
            cache = dest / "generated_cases"
            cache.mkdir(exist_ok=True)
            generated = [row for group in pool.map(lambda item: generate_case(args.model, item[1], item[0], cache),
                                                  enumerate(scenarios)) for row in group]
            review_generated(generated, json.loads(review_path.read_text()))
            write_json(generation_path, generated)
        else:
            generated = json.loads(generation_path.read_text())
        print(f"Frozen {len(generated)} generated rows", flush=True)
        eval_keys = {visible(row) for row in original + generated}
        train_candidates = {visible(row): row for row in train if visible(row) not in eval_keys}
        training_keys = random.Random(78).sample(sorted(train_candidates), spec["student_training_rows"])
        training = [dict(train_candidates[key], id=f"distill-{i+1:04}") for i, key in enumerate(training_keys)]
        keys = sorted(eval_keys | set(training_keys))
        random.Random(77).shuffle(keys)
        predictions_path = dest / "classifications.json"
        predictions = json.loads(predictions_path.read_text()) if predictions_path.exists() else []
        pending = [keys[i:i + spec["batch_size"]] for i in range(len(predictions), len(keys), spec["batch_size"])]
        for answers in pool.map(lambda batch: classify(args.model, batch), pending):
            predictions.extend(answers)
            write_json(predictions_path, predictions)
            if len(predictions) % 240 == 0 or len(predictions) == len(keys):
                print(f"Classified {len(predictions)}/{len(keys)} unique inputs", flush=True)
    lookup = dict(zip(keys, predictions, strict=True))
    for row in original + generated + training:
        row.update(rules=rule_label(row)["teacher_label"], ministral=lookup[visible(row)])
    for filename, rows in (("template_predictions.jsonl", original), ("generated_predictions.jsonl", generated),
                           ("distillation_train.jsonl", training)):
        (dest / filename).write_text("".join(json.dumps(row) + "\n" for row in rows))
    unseen_student = [r for r in original if not r["student_input_seen"]]
    unseen_teacher = [r for r in original if not r["teacher_input_seen"]]
    summary = {
        "model": args.model, "unique_tag_inputs": len(keys),
        "template_full": paired(original), "template_unseen_student": paired(unseen_student),
        "template_unseen_teacher": paired(unseen_teacher), "generated": paired(generated),
        "generated_reviewed": paired([r for r in generated if not r["review_note"]]),
        "generated_unique_inputs": len({visible(r) for r in generated}),
        "generated_by_wording": {w: paired([r for r in generated if r["wording"] == w])
                                 for w in ("clear", "indirect", "opaque")},
        "by_family": {name: {family: paired([r for r in rows if r["family"] == family])
                             for family in sorted({r["family"] for r in rows})}
                      for name, rows in (("template", original), ("generated", generated))},
    }
    write_json(dest / "metrics.json", summary)
    print(f"Saved results in {dest} after {time.monotonic()-started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
