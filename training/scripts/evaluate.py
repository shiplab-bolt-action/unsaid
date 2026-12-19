#!/usr/bin/env python3
"""予測結果を採点し、Unsaid Bench の指標を JSON で保存する。

    uv run python scripts/evaluate.py \
        --gold data/test.full.jsonl \
        --predictions results/pred-finetuned.jsonl \
        --out results/finetuned.json \
        --model unsaid --label "Qwen3.5-4B + Unsaid LoRA"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unsaid_training.evaluation.metrics import compute_metrics
from unsaid_training.provenance import input_digest, sha256_json
from unsaid_training.schema import ModelInput, ModelOutput, validate_output

# これを超える失敗率の結果は「測定値」として残さない。
MAX_FAIL_RATE = 0.2


def provenance_issues(
    gold_rows: list[dict],
    pred_rows: dict[str, dict],
    *,
    expected_model: str | None,
    expected_run_id: str | None,
    duplicate_ids: set[str],
) -> list[str]:
    """予測レコードの入力ハッシュ・モデル・実行構成が一致するか検査する。"""
    issues = [f"duplicate prediction id: {pid}" for pid in sorted(duplicate_ids)]
    first_run_id: str | None = None
    first_config_hash: str | None = None
    for row in gold_rows:
        pred = pred_rows.get(row["id"])
        if pred is None:
            continue
        rid = row["id"]
        expected_input = input_digest(row)
        actual_input = pred.get("input_sha256")
        if not isinstance(actual_input, str) or actual_input != expected_input:
            issues.append(f"{rid}: input_sha256 mismatch")
        run_id = pred.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            issues.append(f"{rid}: run_id missing")
        model = pred.get("model")
        if not isinstance(model, str) or not model:
            issues.append(f"{rid}: model missing")
        elif expected_model is not None and model != expected_model:
            issues.append(f"{rid}: model mismatch (got {model!r}, expected {expected_model!r})")
        run_config = pred.get("run_config")
        if not isinstance(run_config, dict):
            issues.append(f"{rid}: run_config missing")
        else:
            config_hash = sha256_json(run_config)
            if not isinstance(run_id, str) or run_id != config_hash:
                issues.append(f"{rid}: run_id does not match run_config")
            if run_config.get("model") != model:
                issues.append(f"{rid}: model does not match run_config")
            if first_run_id is None:
                first_run_id = run_id if isinstance(run_id, str) else ""
                first_config_hash = config_hash
            elif run_id != first_run_id or config_hash != first_config_hash:
                issues.append(f"{rid}: inconsistent run_id/run_config across predictions")
        if expected_run_id is not None and run_id != expected_run_id:
            issues.append(f"{rid}: run_id mismatch with expected")
    return issues


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=None, help="期待する配信モデル名（予測の model と照合し結果にも記録）")
    ap.add_argument("--label", default=None, help="結果 JSON に記録する表示名（省略時は --model）")
    ap.add_argument("--run-id", "--expected-run-id", dest="run_id", default=None, help="期待する実行構成の run_id")
    args = ap.parse_args()

    gold_bytes = args.gold.read_bytes()
    gold_rows = [json.loads(x) for x in gold_bytes.decode("utf-8").splitlines() if x]
    total = len(gold_rows)
    if total == 0:
        print("gold が空です", file=sys.stderr)
        return 2

    pred_rows: dict[str, dict] = {}
    duplicate_ids: set[str] = set()
    for line in args.predictions.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        record = json.loads(line)
        rid = record.get("id")
        if rid in pred_rows:
            duplicate_ids.add(str(rid))
        pred_rows[rid] = record

    issues = provenance_issues(
        gold_rows,
        pred_rows,
        expected_model=args.model,
        expected_run_id=args.run_id,
        duplicate_ids=duplicate_ids,
    )
    if issues:
        print(
            "予測データの来歴が正解データまたは評価条件と一致しません。結果ファイルは書きません。\n"
            + "\n".join(f"  {issue}" for issue in issues[:10]),
            file=sys.stderr,
        )
        return 3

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
    first_pred = next((pred_rows[row["id"]] for row in gold_rows if row["id"] in pred_rows), None)
    metrics["model"] = args.label or args.model
    metrics["served_model"] = first_pred.get("model") if first_pred else None
    metrics["run_id"] = first_pred.get("run_id") if first_pred else None
    metrics["run_config"] = first_pred.get("run_config") if first_pred else None
    metrics["gold_file"] = str(args.gold)
    metrics["gold_sha256"] = hashlib.sha256(gold_bytes).hexdigest()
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
