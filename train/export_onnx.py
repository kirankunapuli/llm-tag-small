"""Export the fine-tuned classifier to int8 ONNX for transformers.js.

    python train/export_onnx.py --model student_silver --out spaces/tag-small/model
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="student_silver")
    ap.add_argument("--out", default="spaces/tag-small/model")
    ap.add_argument("--report", type=Path, default=ROOT / "results" / "export.json")
    args = ap.parse_args()

    src = ROOT / args.model
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src).eval()
    tok.save_pretrained(out)
    shutil.copy(src / "config.json", out / "config.json")

    class Wrapped(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    ids = torch.ones(1, 16, dtype=torch.long)
    mask = torch.ones(1, 16, dtype=torch.long)
    onnx_dir = out / "onnx"
    onnx_dir.mkdir(exist_ok=True)
    fp32 = onnx_dir / "model.onnx"
    torch.onnx.export(
        Wrapped(model), (ids, mask), str(fp32),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "sequence"},
                      "attention_mask": {0: "batch", 1: "sequence"},
                      "logits": {0: "batch"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    quantize_dynamic(str(fp32), str(onnx_dir / "model_quantized.onnx"),
                     weight_type=QuantType.QUInt8, per_channel=False)
    fp32.unlink()

    # sanity: quantized model must match torch argmax on real rows
    texts = ["credit | PPD | ACME CORP PAYROLL | high | recurring",
             "debit | WEB | OAKRIDGE APARTMENTS RENT | very_high | recurring",
             "debit | POS | TRADER JOES 4471 | low | first_time"]
    enc = tok(texts, padding=True, truncation=True, max_length=64)
    with torch.no_grad():
        ref = model(**{k: torch.tensor(v) for k, v in enc.items()}).logits.argmax(-1).tolist()
    sess = ort.InferenceSession(str(onnx_dir / "model_quantized.onnx"), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input_ids": np.array(enc["input_ids"], dtype=np.int64),
                          "attention_mask": np.array(enc["attention_mask"], dtype=np.int64)})[0]
    print("torch", ref, "onnx-int8", got.argmax(-1).tolist())
    assert ref == got.argmax(-1).tolist(), "quantized export disagrees with torch"

    sizes = {str(f.relative_to(out)): round(f.stat().st_size / 1e6, 2)
             for f in sorted(out.rglob("*")) if f.is_file()}
    print(json.dumps(sizes, indent=2))
    args.report.write_text(json.dumps(sizes, indent=2) + "\n")


if __name__ == "__main__":
    main()
