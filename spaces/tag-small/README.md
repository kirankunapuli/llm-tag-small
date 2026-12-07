---
title: Transaction Tagging Lab
emoji: 🏷️
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: Detecting paychecks and rent in bank transactions
models:
  - kirankunapuli/transaction-routing-encoder
datasets:
  - kirankunapuli/transaction-routing-labels
---

# llm-tag-small

An independent benchmark of rules and Ministral 3 8B Instruct for detecting
paychecks and residential rent in synthetic bank transactions. The teacher and
matched student comparisons run offline on an RTX 3090. The interactive demo
runs the original rule-trained MiniLM encoder as int8 ONNX in the browser.

A 22M-parameter MiniLM encoder is fine-tuned on labels from a published rule teacher,
quantised to 23 MB of int8 ONNX, and served by transformers.js. The page scores it
against a template holdout and shows where it inherited the teacher's mistakes.

- student agreement with its teacher: **1.0000**
- student accuracy against template labels: **73.2%** (teacher: 73.2%)
- after simulating an audit of 1,920 low-confidence tuples: **81.4%**, hard families 2.1% → 34.8%

Full pipeline, corpus and caveats: [https://github.com/kirankunapuli/llm-tag-small](https://github.com/kirankunapuli/llm-tag-small).
