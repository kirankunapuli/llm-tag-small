# Paycheck and rent tagging with a Ministral teacher

This benchmark studies transaction routing and teacher–student distillation on
fictional data. The decision labels are paycheck, residential rent, and other.
The design borrows Banking77's emphasis on within-domain coverage. Banking77
classifies customer-support intent, while this benchmark classifies posted
transaction records. Each transaction family is a diagnostic slice within the
three-label task. [Banking77 dataset](https://huggingface.co/datasets/PolyAI/banking77)

## Measured accuracy

| Evaluation set | Rows | Rules | Ministral | MiniLM from rules | MiniLM from Ministral |
|---|---:|---:|---:|---:|---:|
| Original template holdout | 3,000 | 73.2% | 87.0% | 73.2% | 88.0% |
| Template inputs absent from the original training pool | 1,388 | 73.6% | 88.5% | 73.6% | 89.4% |
| LLM-written descriptors, full | 360 | 41.7% | 69.7% | 45.8% | 64.5% |
| LLM-written descriptors, reviewed | 304 | 44.1% | 71.7% | 49.0% | 66.9% |

Student accuracy is the mean of three matched seeds. Per-class precision, recall,
F1, confusion matrices, and individual run results are in the evidence files.

## Corpus and comparison

| Corpus | Rows | How the reference labels and text were made |
|---|---:|---|
| Original template corpus | 30,000 | 25 authored families supply the labels and descriptor templates |
| v2 matched distillation train | 2,400 | Seeded sample of unique template inputs with separate rule and Ministral labels |
| v2 template holdout | 3,000 | Exactly the original template holdout |
| v2 generated holdout | 360 | 30 authored fictional scenarios determine the labels, and Ministral writes twelve descriptors per scenario |

The original corpus is retained as the default dataset. The v2 config packages
the matched training rows and both evaluation sets. The training cohort excludes
all exact holdout inputs seen by either teacher. The template holdout still
contains exact input repeats from the *original* training pool. Its unseen
slices use the original full training pool for comparability across experiments.

Both teachers get direction, code, descriptor, and amount bucket. They never see
the scenario, family, reference label, or history field. The generated holdout
has four clear, four indirect, and four opaque descriptors requested for each
scenario. Wording groups reflect the generation instructions. The reference
label derives from the scenario, which can contain context absent from the
descriptor. The same model writes and labels the generated text in separate
calls, so the held-out prompts isolate reference labels and scenario information
while the generated language remains model-dependent.

Before the scored run, the generated set was reviewed for clear scenario
conflicts, copied prompt examples, and duplicate visible inputs. We preserve
those rows with a review note and report a reviewed slice alongside the full
set. Normalization removes list numbering and redacts account-like number
strings before either teacher sees the final descriptors. Opaque but plausible
descriptors remain eligible for the reviewed slice.

The matched students use the same MiniLM initialization procedure, optimization
settings, row order per seed, and input rows. Their training labels differ by
teacher. The student input includes history, matching the original browser
student's input format. The browser demo runs the original encoder.

## Reproduce

Run from the repository root with Python 3.12, a CUDA-enabled PyTorch
installation, Transformers, and Ollama. Start Ollama locally before running the
benchmark. The GPU run used an RTX 3090.

```bash
ollama pull ministral-3:8b-instruct-2512-q8_0
python3 experiments/benchmark_teacher.py
python3 experiments/distill_teacher.py
python3 experiments/prepare_hub_dataset.py /tmp/tag-small-hub-dataset
```

The teacher script freezes generated rows before inference, randomly orders
unique visible inputs, and checkpoints completed batches. It tags twelve
transactions per request, requires an explicit ID for each response, and
validates every returned code. On a 72-row development probe, the keyed format
scored 66/72 and the positional format at the same batch size scored 63/72.

For a clean rerun of the frozen benchmark, copy
`results/teacher/generated.json` into a new output directory first and pass that
directory as `--output` to the teacher script and `--input` to the distillation
script. The reviewed slice applies to this frozen generation. The
manifest stores the model digest, runtime version, prompts and script hash.
The distillation script saves the Ministral student from the first fixed seed as
`student_ministral/`.
See [teacher predictions and metrics](../results/teacher), and the
[source scenarios](transaction_scenarios.json).

## Expand the training pool

The 2,400-row pilot is the comparison point. The expanded run pools the original
training split and the rule-only test split, then removes all rows with a
teacher-visible input in either frozen v2 holdout. It labels each distinct visible
input once and maps that answer to every eligible row. Exact repeats preserve
their frequency during fitting and do not add independent examples. The teacher
labels and scenario reference labels retain separate fields in each output row.

```bash
# Start a separate local Ollama server if the default server is already in use.
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=8 ollama serve

python3 experiments/expand_training.py --url http://127.0.0.1:11435 --workers 8
python3 experiments/distill_teacher.py --input results/teacher_full --checkpoint student_ministral_full
python3 experiments/compare_training.py
python3 experiments/infer_student.py 'credit | PPD | BIRCHVIEW WAGE DEPOSIT | high | recurring'
python3 experiments/build_showcase.py --expanded results/teacher_full
```

The labeling phase reuses the pinned model and prompt from the pilot and saves
completed batches for resumption. Both cohorts use the same teacher, base student
checkpoint, three seeds, and four epochs. More rows also mean more optimizer
updates per epoch. The comparison reports teacher agreement separately from
reference accuracy and macro F1. The unseen-description diagnostic folds case
and punctuation before checking whether a template holdout description appears
in full training. It can still contain near-duplicates with different text.

### Expanded run results

| Evaluation set | Rows | MiniLM · 2,400 rows | MiniLM · 23,848 rows | Change (percentage points) |
|---|---:|---:|---:|---:|
| Original template holdout | 3,000 | 88.03% | 88.07% | +0.03 |
| Unseen teacher inputs on template holdout | 1,388 | 89.4% | 89.6% | +0.2 |
| Model-written descriptions, full | 360 | 64.5% | 66.6% | +2.0 |
| Model-written descriptions, reviewed | 304 | 66.9% | 69.2% | +2.3 |

On the reviewed set, the pilot matched Ministral 74.0% of the
time and the expanded student matched it 74.8% of the time.
On the 229 template examples with normalized descriptions absent from expanded training,
reference accuracy was 90.2% for the pilot and 90.0% for the expanded student.

The saved seed-11 checkpoint was reloaded on an RTX 3090. It reproduced its
recorded predictions on four held-out examples. The inference file also records
predictions on three additional fictional inputs.

[Expanded run artifacts](../results/teacher_full)

### Export and test the int8 version

Install ONNX and ONNX Runtime alongside the training dependencies.

```bash
python3 train/export_onnx.py --model student_ministral_full --out /tmp/tag-routing-q8 --report /tmp/tag-routing-export.json
python3 experiments/evaluate_onnx.py /tmp/tag-routing-q8
```

The model card reports the released seed-11 checkpoint and its quantized export.
The Space reports mean PyTorch accuracy across three runs.

## Interpretation

The generated holdout is a balanced challenge set with 30 underlying scenarios,
so its 360 descriptors are correlated variants. The template holdout measures
behavior on the existing synthetic families. Both sets support paired error
analysis. Their scores characterize this public implementation and its chosen
inputs.
