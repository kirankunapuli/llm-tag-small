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
python3 experiments/build_showcase.py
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

## Interpretation

The generated holdout is a balanced challenge set with 30 underlying scenarios,
so its 360 descriptors are correlated variants. The template holdout measures
behavior on the existing synthetic families. Both sets support paired error
analysis. Their scores characterize this public implementation and its chosen
inputs.
