---
title: llm-tag-small
emoji: 🏷️
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
short_description: 22M encoder tags paychecks and rent, int8
models:
  - sentence-transformers/all-MiniLM-L6-v2
---

# llm-tag-small

Interactive companion to [kirankunapuli/llm-tag-small](https://github.com/kirankunapuli/llm-tag-small).

A 22M MiniLM-L6 encoder, distilled from a published rule teacher, tags a transaction
tuple as `paycheck`, `rent` or `other`. The model is int8 ONNX and runs in the browser
through transformers.js, so the demo is the shipped artifact rather than a screenshot of it.

The page makes one argument: student&ndash;teacher agreement is not accuracy. The student
reproduces its teacher exactly (1.000 agreement) and is therefore exactly as wrong as the
teacher on the families the teacher cannot label &mdash; 0.862 on human gold, the same score
the teacher gets. Spending an 8% audit budget at random changes nothing; spending it where
teacher confidence is lowest lifts human-gold accuracy to 0.939 and the lender archetype from
0.484 to 0.840.

All data is synthetic. The teacher here is a rule table standing in for the 8B labeler that
the real pipeline used, because an 8B teacher cannot run in a static Space.
