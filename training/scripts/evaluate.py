#!/usr/bin/env python3
"""予測結果を採点し、Unsaid Bench の指標を JSON で保存する。

    uv run python scripts/evaluate.py \
        --gold data/test.full.jsonl \
        --predictions results/pred-finetuned.jsonl \
        --out results/finetuned.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unsaid_training.evaluation.metrics import compute_metrics
from unsaid_training.schema import ModelInput, ModelOutput, validate_output

# これを超える失敗率の結果は「測定値」として残さない。
MAX_FAIL_RATE = 0.2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=None, help="記録用のモデル名")
    args = ap.parse_args()

    gold_rows = [json.loads(x) for x in args.gold.read_text(encoding="utf-8").splitlines() if x]
    pred_rows = {
        json.loads(x)["id"]: json.loads(x) for x in args.predictions.read_text(encoding="utf-8").splitlines() if x
    }

    golds: list[ModelOutput] = []
    inputs: list[ModelInput] = []
    preds: list[ModelOutput | None] = []
    valid: list[bool] = []
    latencies: list[float] = []
    errors: list[str] = []
    raw_payloads: list[dict | None] = []

    for row in gold_rows:
        gold = ModelOutput.model_validate(row["output"])
        inp = ModelInput.model_validate(row["input"])
        pred_row = pred_rows.get(row["id"])

        pred: ModelOutput | None = None
        ok = False
        error: str | None = None
        payload: dict | None = None
        if pred_row is None:
            error = "no prediction"
        elif pred_row.get("error"):
            error = str(pred_row["error"])
        else:
            raw_text = pred_row.get("raw")
            raw_json = pred_row.get("json")
            if not isinstance(raw_json, str) or not raw_json.strip() or (
                "raw" in pred_row and (not isinstance(raw_text, str) or not raw_text.strip())
            ):
                error = "empty prediction"
            else:
                try:
                    parsed = json.loads(raw_json)
                    if isinstance(parsed, dict):
                        payload = parsed
                except json.JSONDecodeError:
                    pass
                try:
                    pred = ModelOutput.model_validate_json(raw_json)
                    validate_output(pred, inp.policies)
                    ok = True
                except Exception as exc:  # noqa: BLE001 - 形式不正はすべて失敗として数える
                    error = f"{type(exc).__name__}: {exc}"
                    pred = None
        if error is not None:
            errors.append(f"{row['id']}: {error}")

        golds.append(gold)
        inputs.append(inp)
        preds.append(pred)
        valid.append(ok)
        raw_payloads.append(payload)
        if pred_row and "latency_ms" in pred_row:
            latencies.append(float(pred_row["latency_ms"]))

    total = len(gold_rows)
    if total == 0:
        print("gold が空です", file=sys.stderr)
        return 2

    fail_rate = len(errors) / total
    if fail_rate > MAX_FAIL_RATE:
        print(
            f"予測の失敗率が高すぎます: {len(errors)}/{total} ({fail_rate:.1%})\n"
            "推論サーバが落ちている可能性があります。結果ファイルは書きません。\n"
            + "\n".join(f"  {e}" for e in errors[:5]),
            file=sys.stderr,
        )
        return 3

    metrics = compute_metrics(
        golds,
        preds,
        inputs,
        raw_valid=valid,
        latencies_ms=latencies or None,
        raw_payloads=raw_payloads,
    )
    metrics["model"] = args.model
    metrics["predictions_file"] = str(args.predictions)
    metrics["parse_errors"] = {"count": len(errors), "sample": errors[:10]}
    metrics["parse_error_rate"] = round(fail_rate, 4)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, dict)}, indent=2))
    print(f"saved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
