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

# Detecting paychecks and rent in bank transactions

Ministral 3 8B Instruct assigned labels to 2,400 fictional transactions. A 22M
MiniLM student learned to predict paycheck, rent, or other from those labels.
The article explains how the synthetic data was made, how inputs were held out,
and how both models performed. The demo compares saved predictions on the same
examples, with the original rule comparison available under Evaluation.

Source and reproduction steps are in the [project repository](https://github.com/kirankunapuli/llm-tag-small/tree/master/experiments).
