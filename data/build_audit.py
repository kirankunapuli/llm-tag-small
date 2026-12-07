"""Build the two 8% audit slices that the remedy panel compares.

Both are 1,920 rows (8% of the 24,000-row training pool) with human-gold labels.
They differ only in *which* rows get audited:

* uniform — a random 8%, the default if you do not think about it;
* targeted — the 8% with the lowest teacher confidence.

The uniform slice fixes nothing, because a pattern that the teacher labels wrongly
92% of the time is still wrong after 8% of its rows are corrected. The targeted
slice spends the same budget where the teacher is unsure, which is where the
systematic errors live.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from data.generate import student_text  # noqa: E402

N = 1_920


def main() -> None:
    seen: set[str] = set()
    rows = []
    for r in map(json.loads, (ROOT / "train.teacher.jsonl").open()):
        t = student_text(r)
        if t in seen:
            continue
        seen.add(t)
        rows.append(r)
    print(f"pool {len(rows):,} unique tuples (from 24,000 generated rows)")

    uniform = random.Random(7).sample(rows, N)
    targeted = sorted(rows, key=lambda r: r["teacher_conf"])[:N]

    for name, chunk in (("uniform", uniform), ("targeted", targeted)):
        dest = ROOT / f"audit_{name}.jsonl"
        with dest.open("w") as fh:
            for r in chunk:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        wrong = sum(r["teacher_label"] != r["label"] for r in chunk)
        print(f"{name:9s} rows {len(chunk):5d}  teacher wrong {wrong:5d} ({wrong / len(chunk):.1%})")
        print("          families", dict(Counter(r["family"] for r in chunk)))
        print("          conf     mean {:.3f} max {:.3f}".format(
            sum(r["teacher_conf"] for r in chunk) / len(chunk), max(r["teacher_conf"] for r in chunk)))


if __name__ == "__main__":
    main()
