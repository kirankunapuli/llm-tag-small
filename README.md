# llm-tag-small

Transaction tagging for bank and lender onboarding, at laptop scale and end to end:
a teacher labels tuples, a 22M encoder learns the teacher, the encoder ships as int8 ONNX
in a browser, and the page reports what the student actually learned about the world.

**The finding.** The student reaches 1.000 agreement with its teacher on held-out silver
labels and 0.862 accuracy against human gold — the same 0.862 the teacher itself scores, per
family as well as overall. Distillation reproduced the teacher's judgement exactly, bias
included, and sharpened its confidence while doing it.

Then the remedy, at a fixed budget of 1,920 audited tuples:

| training labels | agreement with teacher | human-gold accuracy | four hard families |
|---|---|---|---|
| silver only | 1.000 | 0.862 | 0.154 |
| silver + random 8% audited | 1.000 | 0.862 | 0.154 |
| silver + confidence-targeted 8% audited | 0.917 | 0.939 | 0.625 |

A random audit slice changes nothing: inside any given pattern the teacher is still the
majority, so the student keeps copying it. Ranking the pool by teacher confidence and
spending the same budget there lifts gold accuracy 7.7 points, and the lender archetype from
0.484 to 0.840. The run that is right about the world is the run that agrees *least* with its
teacher — which is why agreement is the wrong metric to report.

## What is real here

| real | stand-in |
|---|---|
| the tuple schema (descriptor, counterparty key, code, amount bucket, history bucket) | the corpus — 24,000 synthetic rows from 8 template families, seed 20261207 |
| teacher→student distillation, per-task 0.5 threshold | the teacher — a published rule table, not an 8B model |
| a fine-tuned `all-MiniLM-L6-v2` (22M) in int8 ONNX, 23 MB | the label distribution — balanced by design, not by production traffic |
| slice analysis, confusion, audit remedy, occlusion attribution | the archetype slice — a synthetic slice of a synthetic corpus |

The production pipeline this mirrors used `Ministral-3-8B-Instruct` as a frozen teacher with
8 positive and 8 negative human-gold exemplars per task, `use_history = false`, and a
`ModernBERT`/`Laya` student. Two of its properties are reproduced deliberately because they
are the interesting part: the teacher never saw history, and one teacher label per tuple is
inherited by every transaction row that shares it. Teacher mistakes therefore repeat at scale.

## Reproduce

```bash
python data/generate.py                                   # 24k / 3k / 3k splits
python data/teacher.py                                    # silver labels + agreement report
python data/build_audit.py                                # uniform and confidence-targeted 8% slices
python train/train_student.py --out student_silver         # 3 epochs, bs 96, lr 4e-5
python train/train_student.py --audit data/audit_uniform.jsonl  --replace --out student_uniform
python train/train_student.py --audit data/audit_targeted.jsonl --replace --out student_targeted
python train/export_onnx.py --model student_silver --out spaces/tag-small/model
python train/evaluate.py                                  # results/eval.json
python train/make_data.py                                 # spaces/tag-small/data.json
```

CPU only, about 3.5 minutes per training run on 8 threads. Training dedupes to one row per
tuple (24,000 generated rows collapse to 12,733 unique tuples), because the teacher was asked
once per tuple and duplicates only let one pattern outvote another.

## Layout

```
data/generate.py       template families, tuple schema, splits
data/teacher.py        the published rule table; writes *.teacher.jsonl
data/build_audit.py    uniform vs confidence-targeted audit slices
train/train_student.py silver or audited training, saves run.json
train/export_onnx.py   int8 quantised ONNX + a torch/onnx agreement check
train/evaluate.py      per-family, per-archetype, confusion, cascade slices
train/make_data.py     folds results into the Space's data.json
spaces/tag-small/      static Space: index.html, app.js, rules.js, model/
```

Every number rendered on the Space is read from `results/eval.json` at build time.

## Read the page with these caveats

Synthetic corpus; a rule teacher standing in for the 8B labeler; one seed, so treat sub-point
differences as unresolved; occlusion shows input sensitivity, not causal attribution. Nothing
here is a measurement of any employer's data or model.





Interactive: <https://huggingface.co/spaces/kirankunapuli/llm-tag-small>
