---
title: Model Distillation Lab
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

# Distilling an LLM to detect paychecks and rent

Ministral 3 8B Instruct labeled 15,911 distinct fictional inputs. A 22M MiniLM
student learned to predict paycheck, rent, or other from 23,848 eligible
records. The expanded run and the 2,400-row pilot share the same holdouts.
The article explains how the synthetic data was made, how inputs were held out,
and how both models performed. The demo compares saved predictions on the same
examples, with the original rule comparison available under Evaluation.

Source and reproduction steps are in the [project repository](https://github.com/kirankunapuli/llm-tag-small/tree/master/experiments).
