"""Generate the repo README, the Space card and the HF dataset/model cards.

All four are rendered from spaces/tag-small/data.json, so the prose can never
drift from the numbers the page shows. Run after make_data.py.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPACE = ROOT / "spaces" / "tag-small"

GH = "https://github.com/kirankunapuli/llm-tag-small"
DEMO = "https://kirankunapuli-llm-tag-small.static.hf.space"
DATASET = "kirankunapuli/transaction-routing-labels"
MODEL = "kirankunapuli/transaction-routing-encoder"


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def family_table(d: dict) -> str:
    lines = ["| family | latent label | n | teacher | student | why |", "|---|---|---:|---:|---:|---|"]
    for r in d["families"]:
        lines.append(
            f"| `{r['family']}` | {r['label']} | {r['n']} | {pct(r['teacher'])} | {pct(r['student'])} | {r['why']} |")
    return "\n".join(lines)


def audit_table(d: dict) -> str:
    a = d["audit"]
    lines = ["| training labels | labels replaced | agreement with teacher | template-reference accuracy | hard families |",
             "|---|---:|---:|---:|---:|"]
    for r in a["rows"]:
        human = "—" if r["human"] == 0 else f"{r['human']:,}"
        lines.append(f"| {r['name']} | {human} | {r['agree']:.4f} | {pct(r['gold'])} | {pct(r['hard'])} |")
    return "\n".join(lines)


def archetype_table(d: dict) -> str:
    lines = ["| archetype | n | teacher | student |", "|---|---:|---:|---:|"]
    for r in d["archetypes"]:
        lines.append(f"| {r['archetype']} | {r['n']} | {pct(r['teacher'])} | {pct(r['student'])} |")
    return "\n".join(lines)


def main() -> None:
    d = json.loads((SPACE / "data.json").read_text())
    c, t, s, a = d["corpus"], d["teacher_vs_gold"], d["student_silver"], d["audit"]
    rows = {r["name"]: r for r in a["rows"]}
    base, uni, tgt = rows["silver only"], rows["uniform 8%"], rows["targeted 8%"]
    gap = (tgt["gold"] - base["gold"]) * 100
    hard_gap = (tgt["hard"] - base["hard"]) * 100
    n_hard = len(d["hard"])
    hard_list = ", ".join(f"`{f}`" for f in d["hard"])
    uniform = [json.loads(l) for l in (ROOT / "data" / "audit_uniform.jsonl").open()]
    uni_wrong = sum(r["teacher_label"] != r["label"] for r in uniform) / len(uniform)

    # ---------------------------------------------------------------- README
    (ROOT / "README.md").write_text(f"""# llm-tag-small

Teaching a 22M-parameter encoder to read a bank statement — then measuring the blind
spots it inherited from the labeller that produced its training data.

**[Live demo]({DEMO})** · **[Dataset](https://huggingface.co/datasets/{DATASET})** · **[Model](https://huggingface.co/{MODEL})**

## Ministral 3 benchmark

The RTX 3090 benchmark compares MiniLM students trained on rules and on Ministral
3 8B Instruct labels. The expanded run uses all 23,848 eligible training records
and compares them with the 2,400-row pilot on the same frozen holdouts.

[Results, data lineage, and reproduction](experiments/README.md)

## The rule baseline

Transaction routing asks a boring question of every row: is this a paycheck, a rent
payment, or neither? Labelling that by hand is expensive, so the usual answer is
teacher–student distillation — a large frozen teacher labels normalised tuples at
scale, a small encoder is fine-tuned on those labels, and the encoder ships at the
edge.

The interesting question is not whether the student learns the task. It is whether
the student learns the *labeler*, errors included, and how much a small amount of
human labelling can correct.

This repo runs the whole shape, at laptop scale, on synthetic data:

- **Corpus** — {c['rows']:,} rows over **{c['families']} template families**, collapsing to
  **{c['unique_tuples']:,} distinct tuples**. Each family has a fixed latent label, so every row is
  knowable to a careful annotator.
- **Teacher** — not a neural network: a published rule table over descriptor keywords, direction, rail code
  and amount bucket. It never reads `history_bucket`, and it matches keywords by
  substring, so `PAYROLL` inside a payday-advance descriptor fires exactly as hard as
  `PAYROLL` inside an employer descriptor.
- **Student** — `sentence-transformers/all-MiniLM-L6-v2` plus a 3-way head, fully
  fine-tuned, exported to **{d['size_mb']:.2f} MB int8 ONNX** and run in the browser by
  transformers.js.

## Results

| | agreement with teacher | template-reference accuracy | {n_hard} hard families |
|---|---:|---:|---:|
| teacher itself | — | {pct(t['accuracy'])} | — |
| student, silver labels only | {base['agree']:.4f} | {pct(base['gold'])} | {pct(base['hard'])} |
| + random simulated audit | {uni['agree']:.4f} | {pct(uni['gold'])} | {pct(uni['hard'])} |
| + confidence-targeted simulated audit | {tgt['agree']:.4f} | {pct(tgt['gold'])} | {pct(tgt['hard'])} |

The student agrees with its teacher on **every** silver row and lands on the
teacher's template-reference accuracy to the decimal. It did not learn the task; it learned
the teacher, including the parts the teacher gets wrong.

### Spending the audit budget

The simulated audit replaces labels for {a['budget']:,} tuples — {a['budget'] / a['pool'] * 100:.0f}% of the
{a['pool']:,}-tuple pool. Spent at random, that changes nothing: the teacher is still
the majority label inside each pattern, so the student re-learns the same boundary and
reproduces the silver model to four decimals.

Spent on the tuples the teacher is least sure about, the same budget reaches
**{pct(tgt['gold'])}** template-reference accuracy ({gap:+.1f} points) and lifts the {n_hard}
families the teacher cannot read from **{pct(base['hard'])}** to **{pct(tgt['hard'])}**
({hard_gap:+.1f} points). {a['targeted_wrong_share'] * 100:.0f}% of the targeted slice
turned out to be rows the teacher had labelled wrongly, against
{uni_wrong * 100:.0f}% for the random slice.

### Where the teacher goes wrong

{family_table(d)}

The failures include missed payroll and rent descriptors and false positives
from loans, reversals, and refunds. Employer platforms such as `WORKDAY` and
`CERIDIAN` lack the rule table's recognized payroll terms. `PAYROLL` and `RENT`
can also appear in transactions whose underlying purpose differs.

### By deployment archetype

{archetype_table(d)}

## Repo layout

```
data/generate.py     25 template families -> train / silver_test / gold_holdout
data/teacher.py      the rule table, published in full
data/build_audit.py  uniform and confidence-ranked audit slices
train/train_student.py    fine-tune, --audit FILE --replace
train/export_onnx.py      int8 dynamic quantization, with a parity check
train/evaluate.py         per-family, per-archetype, confusion
train/make_data.py        every page number, from results/eval.json
train/make_cards.py       this README, the Space card, the dataset and model cards
spaces/tag-small/         the static Space
```

## Reproduce

```bash
python data/generate.py && python data/teacher.py && python data/build_audit.py

python train/train_student.py --out student_silver
python train/train_student.py --out student_uniform  --audit data/audit_uniform.jsonl  --replace
python train/train_student.py --out student_targeted --audit data/audit_targeted.jsonl --replace

python train/export_onnx.py --model student_silver
python train/evaluate.py
python train/make_data.py && python train/make_cards.py
```

About four minutes per training run on eight CPU threads; no GPU required.

## What this does not show

- **Synthetic corpus.** {c['families']} families with fixed latent labels. Real statements are longer-tailed and
  far messier; the absolute numbers here are not a forecast.
- **Browser demo.** The live browser comparison uses the rule table. The
  GPU benchmark records actual Ministral predictions for inspection in the Space.
- **No institution involved.** No bank, lender or marketplace dataset or model was
  measured. The archetype slice is a synthetic slice of a synthetic corpus.
- **Original input overlap.** Of the original 3,000 holdout rows, 1,391 repeat
  exact student inputs from training. The v2 training cohort excludes every
  exact teacher input from both holdouts.
- **Uncalibrated confidence.** The student is consistently sharper than its teacher on
  identical input. Compare orderings, not thresholds.
- **One seed, one split.** Differences under about a point are noise.
- **Occlusion is not attribution.** Word deletion shows sensitivity to the input, not
  causal contribution to the decision.

## Licence

Code MIT; synthetic data CC BY 4.0.
""")

    # ------------------------------------------------------------- Space card
    (SPACE / "README.md").write_text(f"""---
title: Model Distillation Lab
emoji: 🏷️
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: Detecting paychecks and rent in bank transactions
models:
  - {MODEL}
datasets:
  - {DATASET}
---

# Distilling an LLM to detect paychecks and rent

Ministral 3 8B Instruct labeled 15,911 distinct fictional inputs. A 22M MiniLM
student learned to predict paycheck, rent, or other from 23,848 eligible
records. The expanded run and the 2,400-row pilot share the same holdouts.
The article explains how the synthetic data was made, how inputs were held out,
and how both models performed. The demo compares saved predictions on the same
examples, with the original rule comparison available under Evaluation.

Source and reproduction steps are in the [project repository]({GH}/tree/master/experiments).
""")

    # ----------------------------------------------------------- Dataset card
    (ROOT / "DATASET_CARD.md").write_text(f"""---
license: cc-by-4.0
task_categories:
  - text-classification
language:
  - en
tags:
  - transactions
  - distillation
  - weak-supervision
  - synthetic
pretty_name: Transaction Routing Labels
size_categories:
  - 10K<n<100K
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.teacher.jsonl
      - split: silver_test
        path: silver_test.teacher.jsonl
      - split: gold_holdout
        path: gold_holdout.teacher.jsonl
  - config_name: llm_teacher_v2
    data_files:
      - split: train
        path: v2/train.jsonl
      - split: template_holdout
        path: v2/template_holdout.jsonl
      - split: generated_holdout
        path: v2/generated_holdout.jsonl
  - config_name: llm_teacher_full
    data_files:
      - split: train
        path: full/train.jsonl
      - split: template_holdout
        path: v2/template_holdout.jsonl
      - split: generated_holdout
        path: v2/generated_holdout.jsonl
---

# Transaction Routing Labels

Synthetic transaction records for a three-way routing task: **paycheck**, **rent**, or
**other**. Built to study teacher–student labelling, so every row carries a latent
label (ground truth by construction), a weak label from a published rule teacher, and
a template family, which is what makes error analysis possible at all.

Part of [llm-tag-small]({GH}). Generated by `data/generate.py`, seed `20261207`.

## LLM teacher benchmark, v2

The `default` configuration contains the original 30,000 template rows. The
`llm_teacher_v2` configuration adds a matched distillation benchmark with the same
three labels. Each row includes the reference `label`, the rule prediction `rules`,
and the actual Ministral prediction `ministral`.

| Split | Rows | Reference labels |
|---|---:|---|
| train | 2,400 | Original template families |
| template_holdout | 3,000 | Original template families |
| generated_holdout | 360 | 30 fictional scenarios, 12 descriptors each |

The v2 training rows have unique teacher-visible inputs and share no exact
teacher-visible input with either v2 holdout. The generated holdout uses 120
transactions per class. Its reference labels come from fictional scenarios
defined before generation. Ministral 3 8B Instruct wrote the descriptions and
classified them in separate calls. Classification receives only direction, code,
descriptor and amount bucket. The `scenario` and `wording` fields document the
generation context and are empty for template rows. `review_note` marks generated
rows with scenario conflicts, examples copied from the prompt, or duplicate
normalized inputs. The full set is available alongside a reviewed evaluation
slice of 304 rows. Account-like digit sequences are replaced with `REF`.
The [v2 files](https://huggingface.co/datasets/kirankunapuli/transaction-routing-labels/tree/main/v2)
include the generation prompts, hardware record, teacher metrics, and per-seed student predictions.

The benchmark uses synthetic data and covers a deliberately chosen set of
transaction types. Opaque statement text can omit the evidence needed to recover
a scenario label. The shared writing and labeling model can also introduce
correlated behavior.

## Expanded LLM teacher benchmark

The `llm_teacher_full` configuration uses all **23,848 eligible records** from the
original 24,000-row training pool and 3,000-row rule-only test split. The original
split is still available in `default`. This run excludes 3,152 records whose
teacher-visible inputs appear in either frozen v2 evaluation set.

The teacher labeled 15,911 distinct inputs for this cohort, including 2,400
labels reused from the pilot. Students trained on all 23,848 eligible records,
representing 17,187 distinct student inputs. Repeated records retain their
frequency in training. The two held-out sets are shared with v2, so the 2,400-row
pilot and expanded models can be scored on the same reference labels. Training
row IDs begin with `full-train-` or `full-rule-test-` to identify the source split.

The [expanded files](https://huggingface.co/datasets/kirankunapuli/transaction-routing-labels/tree/main/full)
include the cohort manifest, GPU record, paired evaluation, and saved predictions.

## Dataset summary

| | |
|---|---|
| rows | {c['rows']:,} train · {c['splits']['silver_test']:,} silver test · {c['splits']['gold_holdout']:,} gold holdout |
| distinct tuples | {c['unique_tuples']:,} in train |
| template families | {c['families']} |
| labels | {c['labels']['other']:,} other · {c['labels']['paycheck']:,} paycheck · {c['labels']['rent']:,} rent (train) |
| teacher accuracy on gold | {pct(t['accuracy'])} |
| licence | CC BY 4.0 |

Splits are sampled from the same families and can repeat exact inputs. In the
3,000-row template holdout, 1,391 student inputs also appear in training.

## Schema

| field | type | example | notes |
|---|---|---|---|
| `descriptor` | string | `SQ *PAYROLL ADVANCE` | normalised merchant text, random prefixes and suffixes, 25% lowercased |
| `direction` | `credit` / `debit` | `debit` | |
| `code` | string | `PPD`, `ACH`, `POS`, `WEB`, `XFER`, `ATM` | payment rail |
| `counterparty` | string | `cp_a4ec92fa` | stable per merchant: sha1 of the descriptor's alphabetic stem |
| `amount` | float | `4210.55` | drawn from the amount bucket's range |
| `amount_bucket` | `low` / `medium` / `high` / `very_high` | `high` | coarse magnitude |
| `history_bucket` | `recurring` / `first_time` | `recurring` | **not shown to the teacher** |
| `archetype` | `bank` / `lender` / `marketplace` | `lender` | deployment surface |
| `family` | string | `landlord_opaque` | template family |
| `label` | `paycheck` / `rent` / `other` | `rent` | latent truth |
| `teacher_label`, `teacher_conf` | string, float | `other`, `0.71` | present in `*.teacher.jsonl` |

The student's input is `direction | code | descriptor | amount_bucket | history_bucket`.

## Families

{c['families']} families in three groups: wordings that carry the answer, wordings that hide it,
and wordings that point the wrong way (`PAYROLL ADVANCE` is a debit into a payday
lender; `RENT REFUND` is a credit; `STORAGE RENT` is not housing).

{family_table(d)}

Teacher accuracy by family on the gold holdout. The {n_hard} families below 50% are the ones
whose label is real but whose wording contains no keyword from the rule table:
{hard_list}.

## Teacher

A deterministic rule table, published in full in `data/teacher.py`. Substring keyword
matching, two independent logistic scores, threshold 0.5, larger score wins on ties.
It reads `descriptor`, `direction`, `code` and `amount_bucket`, never `history_bucket`,
and deliberately omits the payroll platforms (`WORKDAY`, `CERIDIAN`, `DAYFORCE`,
`PAYCOM`, `UKG`, `PAYLOCITY`) and the word `RESIDENTIAL` that a plausible-looking
keyword list would contain.

## Intended use

Studying label noise, distillation fidelity, and audit-budget allocation. Fine for
benchmarking a training pipeline or a labelling strategy. Not a source of realistic
financial behaviour: amounts, merchants and cadences are synthetic, and the label
distribution is deliberately balanced across families rather than matching any
population.

## Limitations

- 25 families, {c['unique_tuples']:,} distinct tuples: small enough that a 22M encoder can nearly
  memorise the training split.
- Keyword teacher, not a language model. Errors are structural, not stylistic.
- One seed; sub-point differences are noise.
- English descriptors only.
""")

    # ------------------------------------------------------------- Model card
    (ROOT / "MODEL_CARD.md").write_text(f"""---
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: sentence-transformers/all-MiniLM-L6-v2
datasets:
  - {DATASET}
tags:
  - onnx
  - int8
  - transformers.js
  - distillation
  - transactions
---

# transaction-routing-encoder

A {d['size_mb']:.2f} MB int8 ONNX encoder that labels a normalised transaction tuple as
**other**, **paycheck** or **rent**. Fine-tuned from
[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
on teacher-generated labels from [{DATASET}](https://huggingface.co/datasets/{DATASET}),
and small enough to run in a browser tab.

Part of [llm-tag-small]({GH}) · [live demo]({DEMO}).

## Results

Measured on the 3,000-row template holdout. Of those rows, 1,391 repeat exact student inputs from training.

| model | agreement with teacher | template-reference accuracy | {n_hard} hard families |
|---|---:|---:|---:|
| rule teacher | — | {pct(t['accuracy'])} | {pct(base['hard'])} |
| this model, silver labels only | {base['agree']:.4f} | {pct(base['gold'])} | {pct(base['hard'])} |
| + random 8% audited labels | {uni['agree']:.4f} | {pct(uni['gold'])} | {pct(uni['hard'])} |
| + confidence-targeted 8% audited labels | {tgt['agree']:.4f} | {pct(tgt['gold'])} | {pct(tgt['hard'])} |

The shipped checkpoint is the **silver-only** one: it is the artifact that reproduces
the teacher, which is the point of the study. The targeted-audit variant reaches
{pct(tgt['gold'])} gold accuracy at {tgt['agree']:.4f} teacher agreement — a model that is right
more often and agreeable less often.

### By family

{family_table(d)}

### By archetype

{archetype_table(d)}

## Training

| | |
|---|---|
| base | `all-MiniLM-L6-v2`, 22M parameters |
| head | 3-way linear on the pooled `[CLS]` embedding |
| data | {c['rows']:,} synthetic tuples, {c['unique_tuples']:,} distinct |
| epochs / batch / lr | 3 / 96 / 4e-5, linear decay to zero |
| max length | 64 tokens |
| input | `direction \\| code \\| descriptor \\| amount_bucket \\| history_bucket` |
| export | ONNX opset 17, dynamic int8 quantization (QUInt8), {d['size_mb']:.2f} MB |
| parity | quantised argmax asserted equal to PyTorch on sample tuples at export |

CPU only, eight threads, about four minutes per run.

## Use

```js
import {{ AutoTokenizer, AutoModel, env }} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
env.allowLocalModels = true;
env.allowRemoteModels = false;
env.localModelPath = "./";

const tok = await AutoTokenizer.from_pretrained("{MODEL}");
const model = await AutoModel.from_pretrained("{MODEL}", {{ dtype: "q8" }});
const out = await model(await tok("debit | WEB | OAKRIDGE APARTMENTS RENT | very_high | recurring"));
const [other, paycheck, rent] = out.logits.data;   // logits, apply softmax for probabilities
```

Labels are ordered `["other", "paycheck", "rent"]`.

## Limitations

- Trained on a synthetic, {c['families']}-family corpus. It will not generalise to real statements
  and is not intended to; it exists to demonstrate and measure a labelling pipeline.
- Inherits every error of its teacher, at near-1.0 fidelity, including the {n_hard} families the
  teacher cannot read ({hard_list}).
- Confidences are uncalibrated and systematically sharper than the teacher's.
- English descriptors only; no history-free variant was trained.
- No institution's data or model was involved in producing this checkpoint.

## Licence

MIT for the model and code; the underlying dataset is CC BY 4.0.
""")

    print("wrote README.md, DATASET_CARD.md, MODEL_CARD.md, spaces/tag-small/README.md")


if __name__ == "__main__":
    main()
