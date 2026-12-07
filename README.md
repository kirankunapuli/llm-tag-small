# llm-tag-small

Teaching a 22M-parameter encoder to read a bank statement — then measuring the blind
spots it inherited from the labeller that produced its training data.

**[Live demo](https://kirankunapuli-llm-tag-small.static.hf.space)** · **[Dataset](https://huggingface.co/datasets/kirankunapuli/transaction-routing-labels)** · **[Model](https://huggingface.co/kirankunapuli/transaction-routing-encoder)**

## Ministral 3 benchmark

The v2 experiment compares the rules with Ministral 3 8B Instruct on a local RTX 3090.
Two sets of MiniLM students learn from the two teachers using the same inputs. The
original template corpus and browser encoder are the rule baseline.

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

- **Corpus** — 24,000 rows over **25 template families**, collapsing to
  **17,331 distinct tuples**. Each family has a fixed latent label, so every row is
  knowable to a careful annotator.
- **Teacher** — not a neural network: a published rule table over descriptor keywords, direction, rail code
  and amount bucket. It never reads `history_bucket`, and it matches keywords by
  substring, so `PAYROLL` inside a payday-advance descriptor fires exactly as hard as
  `PAYROLL` inside an employer descriptor.
- **Student** — `sentence-transformers/all-MiniLM-L6-v2` plus a 3-way head, fully
  fine-tuned, exported to **23.06 MB int8 ONNX** and run in the browser by
  transformers.js.

## Results

| | agreement with teacher | template-reference accuracy | 10 hard families |
|---|---:|---:|---:|
| teacher itself | — | 73.2% | — |
| student, silver labels only | 1.0000 | 73.2% | 2.1% |
| + random simulated audit | 1.0000 | 73.2% | 2.1% |
| + confidence-targeted simulated audit | 0.9160 | 81.4% | 34.8% |

The student agrees with its teacher on **every** silver row and lands on the
teacher's template-reference accuracy to the decimal. It did not learn the task; it learned
the teacher, including the parts the teacher gets wrong.

### Spending the audit budget

The simulated audit replaces labels for 1,920 tuples — 11% of the
17,331-tuple pool. Spent at random, that changes nothing: the teacher is still
the majority label inside each pattern, so the student re-learns the same boundary and
reproduces the silver model to four decimals.

Spent on the tuples the teacher is least sure about, the same budget reaches
**81.4%** template-reference accuracy (+8.2 points) and lifts the 10
families the teacher cannot read from **2.1%** to **34.8%**
(+32.7 points). 89% of the targeted slice
turned out to be rows the teacher had labelled wrongly, against
25% for the random slice.

### Where the teacher goes wrong

| family | latent label | n | teacher | student | why |
|---|---|---:|---:|---:|---|
| `employer_opaque` | paycheck | 127 | 0.0% | 0.0% | payroll platform name, no keyword |
| `payroll_advance` | other | 109 | 0.0% | 0.0% | <code>PAYROLL</code> fires on a payday lender |
| `landlord_opaque` | rent | 101 | 0.0% | 0.0% | management company, no rent keyword |
| `gig_payout` | paycheck | 88 | 0.0% | 0.0% | marketplace payout, no keyword |
| `landlord_portal` | rent | 57 | 0.0% | 0.0% | portal or unit code only |
| `employer_llc` | paycheck | 55 | 0.0% | 0.0% | holding company name, no keyword |
| `payroll_spelled` | paycheck | 53 | 0.0% | 0.0% | payroll misspelt, no keyword |
| `rent_lease` | rent | 52 | 0.0% | 0.0% | lease language, no rent keyword |
| `payroll_reversal` | other | 45 | 0.0% | 0.0% | <code>PAYROLL</code> fires on a reversal |
| `rent_reversal` | other | 66 | 24.2% | 24.2% | rent keyword fires on a refund |
| `rent_like` | other | 103 | 52.4% | 52.4% | property-shaped debits that are not rent |
| `insurance` | other | 66 | 74.2% | 74.2% | <code>RENTERS</code> fires the rent rule |
| `employer_named` | paycheck | 412 | 100.0% | 100.0% | payroll keyword present |
| `landlord_named` | rent | 341 | 100.0% | 100.0% | rent keyword present |
| `merchant` | other | 277 | 100.0% | 100.0% | no keyword, abstains correctly |
| `transfer_in` | other | 263 | 100.0% | 100.0% | no keyword, abstains correctly |
| `payroll_brand` | paycheck | 139 | 100.0% | 100.0% | the platform brand is the keyword |
| `utility_bill` | other | 104 | 100.0% | 100.0% | no keyword, abstains correctly |
| `rent_brand` | rent | 96 | 100.0% | 100.0% | operator name carries rent |
| `refund` | other | 88 | 100.0% | 100.0% | no keyword, abstains correctly |
| `mortgage` | other | 87 | 100.0% | 100.0% | no keyword; a loan, not rent |
| `subscription` | other | 83 | 100.0% | 100.0% | no keyword, abstains correctly |
| `cash` | other | 78 | 100.0% | 100.0% | no keyword, abstains correctly |
| `tuition` | other | 64 | 100.0% | 100.0% | no keyword, abstains correctly |
| `charity` | other | 46 | 100.0% | 100.0% | no keyword, abstains correctly |

The failures include missed payroll and rent descriptors and false positives
from loans, reversals, and refunds. Employer platforms such as `WORKDAY` and
`CERIDIAN` lack the rule table's recognized payroll terms. `PAYROLL` and `RENT`
can also appear in transactions whose underlying purpose differs.

### By deployment archetype

| archetype | n | teacher | student |
|---|---:|---:|---:|
| bank | 1232 | 90.4% | 90.4% |
| lender | 789 | 42.6% | 42.6% |
| marketplace | 979 | 76.3% | 76.3% |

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

- **Synthetic corpus.** 25 families with fixed latent labels. Real statements are longer-tailed and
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
