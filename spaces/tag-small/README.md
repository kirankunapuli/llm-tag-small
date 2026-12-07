---
title: llm-tag-small
emoji: 🏷️
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: A 22M encoder tags paychecks and rent, int8 in-browser
models:
  - kirankunapuli/transaction-routing-encoder
datasets:
  - kirankunapuli/transaction-routing-labels
---

# llm-tag-small

An independent experiment in teacher–student labelling, running entirely in the browser.

A 22M-parameter MiniLM encoder is fine-tuned on labels from a published rule teacher,
quantised to 23 MB of int8 ONNX, and served by transformers.js. The page scores it
against a human-gold holdout and shows where it inherited the teacher's mistakes.

- student agreement with its teacher: **1.0000**
- student accuracy against human gold: **73.2%** (teacher: 73.2%)
- after auditing 1,920 low-confidence tuples: **81.4%**, hard families 2.1% → 34.8%

Full pipeline, corpus and caveats: [https://github.com/kirankunapuli/llm-tag-small](https://github.com/kirankunapuli/llm-tag-small).
