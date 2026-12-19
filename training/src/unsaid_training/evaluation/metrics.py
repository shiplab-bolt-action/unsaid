"""Unsaid Bench の評価指標。

AutoScientist の ``best_win_rate``（プラットフォーム内部の holdout での
ベースモデル比較）とは別物。こちらは独立評価データに対する実測値で、
モデル横断で比較できるようにしてある。
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

from ..schema import ModelInput, ModelOutput, Status

GAP_STATUSES = {Status.MISSING, Status.CONFLICT, Status.AMBIGUOUS}


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
    return ordered[index]


def per_class_prf(golds: Iterable[Status], preds: Iterable[Status | None]) -> dict[str, dict[str, float]]:
    gold_list = list(golds)
    pred_list = list(preds)
    out: dict[str, dict[str, float]] = {}
    for status in Status:
        tp = sum(1 for g, p in zip(gold_list, pred_list, strict=True) if g is status and p is status)
        fp = sum(1 for g, p in zip(gold_list, pred_list, strict=True) if g is not status and p is status)
        fn = sum(1 for g, p in zip(gold_list, pred_list, strict=True) if g is status and p is not status)
        support = sum(1 for g in gold_list if g is status)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        out[status.value] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
    return out


def unsupported_decision_violations(payload: dict[str, Any], policies: dict[str, Any]) -> list[str]:
    """バリデーション前の生出力が、入力にない根拠で判断していないか検査する。"""
    violations: list[str] = []
    status = payload.get("status")
    ids = payload.get("related_policies")
    if isinstance(ids, list):
        unknown = [pid for pid in ids if not isinstance(pid, str) or pid not in policies]
        if unknown:
            violations.append("unknown_policy_id")
    if status == "RESOLVED" and (not isinstance(ids, list) or len(ids) == 0):
        violations.append("resolved_without_evidence")
    if status == "CONFLICT" and (not isinstance(ids, list) or len(ids) < 2):
        violations.append("conflict_without_two_policies")
    return violations


def compute_metrics(
    golds: list[ModelOutput],
    preds: list[ModelOutput | None],
    inputs: list[ModelInput],
    *,
    raw_valid: list[bool] | None = None,
    latencies_ms: list[float] | None = None,
    raw_payloads: list[dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    assert len(golds) == len(preds) == len(inputs)
    n = len(golds)

    correct = sum(1 for g, p in zip(golds, preds, strict=True) if p is not None and p.status is g.status)
    prf = per_class_prf((g.status for g in golds), (p.status if p else None for p in preds))
    present = [v for v in prf.values() if v["support"] > 0]
    macro_f1 = sum(v["f1"] for v in present) / len(present) if present else 0.0
    weighted_f1 = _safe_div(
        sum(v["f1"] * v["support"] for v in prf.values()),
        sum(v["support"] for v in prf.values()),
    )

    gap_gold = sum(1 for g in golds if g.status in GAP_STATUSES)
    gap_hit = sum(
        1
        for g, p in zip(golds, preds, strict=True)
        if g.status in GAP_STATUSES and p is not None and p.status in GAP_STATUSES
    )
    resolved_gold = sum(1 for g in golds if g.status is Status.RESOLVED)
    false_positive = sum(
        1
        for g, p in zip(golds, preds, strict=True)
        if g.status is Status.RESOLVED and p is not None and p.status in GAP_STATUSES
    )

    # 根拠（related_policies）の一致。
    # 全件対象（無効な予測は根拠なし = 誤り・全 gold を recall の FN に算入）と、
    # 有効な予測だけに限定した指標を別々に出す。
    evidence_exact = 0
    ev_tp = ev_fp = ev_fn = 0
    valid_exact = 0
    valid_tp = valid_fp = valid_fn = 0
    predicted = 0
    for g, p in zip(golds, preds, strict=True):
        gold_ids = set(g.related_policies)
        if p is None:
            ev_fn += len(gold_ids)
            continue
        predicted += 1
        pred_ids = set(p.related_policies)
        if gold_ids == pred_ids:
            evidence_exact += 1
            valid_exact += 1
        tp = len(gold_ids & pred_ids)
        fp = len(pred_ids - gold_ids)
        fn = len(gold_ids - pred_ids)
        ev_tp += tp
        ev_fp += fp
        ev_fn += fn
        valid_tp += tp
        valid_fp += fp
        valid_fn += fn

    validity = _safe_div(sum(1 for v in raw_valid if v), len(raw_valid)) if raw_valid else 1.0

    if raw_payloads is None:
        payloads: list[dict[str, Any] | None] = [
            p.model_dump(mode="json") if p is not None else None for p in preds
        ]
    else:
        assert len(raw_payloads) == n
        payloads = raw_payloads
    unsupported_rows = 0
    unsupported_counts: Counter[str] = Counter()
    post_violations = 0
    for inp, payload, pred in zip(inputs, payloads, preds, strict=True):
        if payload is not None:
            violations = unsupported_decision_violations(payload, inp.policies)
            if violations:
                unsupported_rows += 1
                unsupported_counts.update(violations)
        if pred is not None and unsupported_decision_violations(pred.model_dump(mode="json"), inp.policies):
            post_violations += 1

    metrics = {
        "samples": n,
        "valid_predictions": predicted,
        "accuracy": round(_safe_div(correct, n), 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": prf,
        "gap_detection_recall": round(_safe_div(gap_hit, gap_gold), 4),
        "gap_false_positive_rate": round(_safe_div(false_positive, resolved_gold), 4),
        "evidence_accuracy": round(_safe_div(evidence_exact, n), 4),
        "evidence_precision": round(_safe_div(ev_tp, ev_tp + ev_fp), 4),
        "evidence_recall": round(_safe_div(ev_tp, ev_tp + ev_fn), 4),
        "evidence_accuracy_valid_only": round(_safe_div(valid_exact, predicted), 4),
        "evidence_precision_valid_only": round(_safe_div(valid_tp, valid_tp + valid_fp), 4),
        "evidence_recall_valid_only": round(_safe_div(valid_tp, valid_tp + valid_fn), 4),
        "unsupported_decision_rate": round(_safe_div(unsupported_rows, n), 4),
        "unsupported_decision_rate_post_validation": round(_safe_div(post_violations, predicted), 4),
        "unsupported_decision_violation_counts": dict(unsupported_counts),
        "structured_output_validity": round(validity, 4),
        "gold_distribution": dict(Counter(g.status.value for g in golds)),
        "pred_distribution": dict(Counter(p.status.value for p in preds if p is not None)),
    }

    if latencies_ms:
        metrics["latency_ms"] = {
            "mean": round(sum(latencies_ms) / len(latencies_ms), 2),
            "p50": round(_percentile(latencies_ms, 0.50), 2),
            "p95": round(_percentile(latencies_ms, 0.95), 2),
        }
    return metrics


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    """2 つの評価結果の差分（b - a）。"""
    keys = [
        "accuracy",
        "macro_f1",
        "gap_detection_recall",
        "gap_false_positive_rate",
        "evidence_accuracy",
        "unsupported_decision_rate",
        "structured_output_validity",
    ]
    return {k: round(float(b[k]) - float(a[k]), 4) for k in keys if k in a and k in b}
