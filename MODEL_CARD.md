---
license: apache-2.0
library_name: transformers
pipeline_tag: text-classification
base_model: sentence-transformers/all-MiniLM-L6-v2
datasets:
  - kirankunapuli/transaction-routing-labels
tags:
  - onnx
  - int8
  - transformers.js
  - distillation
  - transactions
---

# Transaction Routing Encoder

A 22M-parameter MiniLM classifier for three transaction labels: **paycheck**,
**rent**, and **other**. The default revision contains the expanded student
trained on labels from Ministral 3 8B Instruct. It includes the PyTorch
checkpoint and a 23.05 MB int8 ONNX export for lightweight inference.

[Project source and evaluation](https://github.com/kirankunapuli/llm-tag-small/tree/master/experiments) · [Live Space](https://kirankunapuli-llm-tag-small.static.hf.space) · [Original rule-trained revision](https://huggingface.co/kirankunapuli/transaction-routing-encoder/tree/b9a33c33874246dcc8e6b483d75fae60b9bfc0ca)

## Training

Ministral assigned one label to each of 15,911 distinct teacher inputs. The
labels map back to 23,848 eligible synthetic records in the
[`llm_teacher_full` dataset configuration](https://huggingface.co/datasets/kirankunapuli/transaction-routing-labels).
The training pipeline excludes rows with an exact teacher-visible match in either
evaluation set. MiniLM also receives a payment-history field. This checkpoint is
the preselected seed-11 run, trained on an RTX 3090 for four epochs with batch
size 64 and learning rate 4e-5.

Input order is `direction | code | descriptor | amount_bucket | history_bucket`.
Tokenizer inputs are truncated to 64 tokens. Class IDs are `0: other`,
`1: paycheck`, and `2: rent`.

## Evaluation

The table reports the released seed-11 checkpoint and its ONNX export.
The Space also reports means across all three MiniLM training seeds.

| Held-out set | Rows | PyTorch accuracy | int8 ONNX accuracy | Label agreement between formats |
|---|---:|---:|---:|---:|
| Original template holdout | 3,000 | 88.13% | 88.00% | 99.07% |
| Model-written descriptions, all | 360 | 68.89% | 66.94% | 97.50% |
| Model-written descriptions, reviewed | 304 | 71.38% | 69.08% | 97.70% |

[Per-class metrics and row-level predictions](https://github.com/kirankunapuli/llm-tag-small/tree/master/results/teacher_full)

## Run inference

### Python

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "kirankunapuli/transaction-routing-encoder"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()

text = "debit | WEB | FIRGLEN APARTMENTS MONTHLY RENT | very_high | recurring"
inputs = tokenizer(text, truncation=True, max_length=64, return_tensors="pt")
with torch.inference_mode():
    predicted_id = model(**inputs).logits.argmax(dim=-1).item()
print(model.config.id2label[predicted_id])
```

### Transformers.js with int8 ONNX

```js
import { AutoModel, AutoTokenizer } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

const repo = "kirankunapuli/transaction-routing-encoder";
const tokenizer = await AutoTokenizer.from_pretrained(repo);
const model = await AutoModel.from_pretrained(repo, { dtype: "q8" });

const text = "debit | WEB | FIRGLEN APARTMENTS MONTHLY RENT | very_high | recurring";
const { logits } = await model(await tokenizer(text, { truncation: true, max_length: 64 }));
const scores = Array.from(logits.data);
console.log(model.config.id2label[scores.indexOf(Math.max(...scores))]);
```

## Scope and license

Training and evaluation use fictional English-language records. Accuracy is
specific to these synthetic evaluation sets. Short or ambiguous descriptions
can cause missed paychecks and rent payments. Model scores are uncalibrated.

The checkpoint is a fine-tuned derivative of
[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
and is provided under Apache 2.0. The dataset is CC BY 4.0.
