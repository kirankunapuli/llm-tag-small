---
license: mit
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

# transaction-routing-encoder

A 23.06 MB int8 ONNX encoder that labels a normalised transaction tuple as
**other**, **paycheck** or **rent**. Fine-tuned from
[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
on teacher-generated labels from [kirankunapuli/transaction-routing-labels](https://huggingface.co/datasets/kirankunapuli/transaction-routing-labels),
and small enough to run in a browser tab.

Part of [llm-tag-small](https://github.com/kirankunapuli/llm-tag-small) · [live demo](https://kirankunapuli-llm-tag-small.static.hf.space).

## Results

Measured on the 3,000-row template holdout. Of those rows, 1,391 repeat exact student inputs from training.

| model | agreement with teacher | template-reference accuracy | 10 hard families |
|---|---:|---:|---:|
| rule teacher | — | 73.2% | 2.1% |
| this model, silver labels only | 1.0000 | 73.2% | 2.1% |
| + random 8% audited labels | 1.0000 | 73.2% | 2.1% |
| + confidence-targeted 8% audited labels | 0.9160 | 81.4% | 34.8% |

The shipped checkpoint is the **silver-only** one: it is the artifact that reproduces
the teacher, which is the point of the study. The targeted-audit variant reaches
81.4% gold accuracy at 0.9160 teacher agreement — a model that is right
more often and agreeable less often.

### By family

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

### By archetype

| archetype | n | teacher | student |
|---|---:|---:|---:|
| bank | 1232 | 90.4% | 90.4% |
| lender | 789 | 42.6% | 42.6% |
| marketplace | 979 | 76.3% | 76.3% |

## Training

| | |
|---|---|
| base | `all-MiniLM-L6-v2`, 22M parameters |
| head | 3-way linear on the pooled `[CLS]` embedding |
| data | 24,000 synthetic tuples, 17,331 distinct |
| epochs / batch / lr | 3 / 96 / 4e-5, linear decay to zero |
| max length | 64 tokens |
| input | `direction \| code \| descriptor \| amount_bucket \| history_bucket` |
| export | ONNX opset 17, dynamic int8 quantization (QUInt8), 23.06 MB |
| parity | quantised argmax asserted equal to PyTorch on sample tuples at export |

CPU only, eight threads, about four minutes per run.

## Use

```js
import { AutoTokenizer, AutoModel, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
env.allowLocalModels = true;
env.allowRemoteModels = false;
env.localModelPath = "./";

const tok = await AutoTokenizer.from_pretrained("kirankunapuli/transaction-routing-encoder");
const model = await AutoModel.from_pretrained("kirankunapuli/transaction-routing-encoder", { dtype: "q8" });
const out = await model(await tok("debit | WEB | OAKRIDGE APARTMENTS RENT | very_high | recurring"));
const [other, paycheck, rent] = out.logits.data;   // logits, apply softmax for probabilities
```

Labels are ordered `["other", "paycheck", "rent"]`.

## Limitations

- Trained on a synthetic, 25-family corpus. It will not generalise to real statements
  and is not intended to; it exists to demonstrate and measure a labelling pipeline.
- Inherits every error of its teacher, at near-1.0 fidelity, including the 10 families the
  teacher cannot read (`employer_opaque`, `gig_payout`, `payroll_spelled`, `employer_llc`, `landlord_opaque`, `landlord_portal`, `rent_lease`, `payroll_advance`, `payroll_reversal`, `rent_reversal`).
- Confidences are uncalibrated and systematically sharper than the teacher's.
- English descriptors only; no history-free variant was trained.
- No institution's data or model was involved in producing this checkpoint.

## Licence

MIT for the model and code; the underlying dataset is CC BY 4.0.
