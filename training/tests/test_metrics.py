"""評価指標のテスト。"""

from __future__ import annotations

from unsaid_training.evaluation.metrics import compute_metrics
from unsaid_training.schema import ModelInput, ModelOutput, Status


def _out(status: Status, related: list[str] | None = None) -> ModelOutput:
    gap = status in (Status.MISSING, Status.CONFLICT, Status.AMBIGUOUS)
    return ModelOutput(
        status=status,
        category="coverage" if gap else "",
        related_policies=related or [],
        missing_information="x" if gap else "",
        clarification_question="q" if gap else "",
    )


def _input(ids: list[str]) -> ModelInput:
    return ModelInput(
        action="return",
        policies={i: "t" for i in ids},
        scope="return",
        facts={},
    )


def test_perfect_prediction():
    golds = [_out(Status.RESOLVED, ["R1"]), _out(Status.MISSING, ["R1"])]
    preds = [_out(Status.RESOLVED, ["R1"]), _out(Status.MISSING, ["R1"])]
    inputs = [_input(["R1"]), _input(["R1"])]
    m = compute_metrics(golds, preds, inputs)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["gap_detection_recall"] == 1.0
    assert m["gap_false_positive_rate"] == 0.0
    assert m["evidence_accuracy"] == 1.0
    assert m["unsupported_decision_rate"] == 0.0


def test_false_positive_and_unsupported_evidence():
    golds = [_out(Status.RESOLVED, ["R1"])]
    preds = [_out(Status.MISSING, ["R9"])]
    inputs = [_input(["R1"])]
    m = compute_metrics(golds, preds, inputs)
    assert m["accuracy"] == 0.0
    assert m["gap_false_positive_rate"] == 1.0
    assert m["unsupported_decision_rate"] == 1.0


def test_missing_without_evidence_is_not_unsupported():
    golds = [_out(Status.MISSING, [])]
    preds = [_out(Status.MISSING, [])]
    inputs = [_input(["R1"])]
    m = compute_metrics(golds, preds, inputs)
    assert m["unsupported_decision_rate"] == 0.0


def test_resolved_without_evidence_is_unsupported():
    golds = [_out(Status.RESOLVED, ["R1"])]
    preds = [
        ModelOutput.model_construct(
            status=Status.RESOLVED,
            category="",
            related_policies=[],
            missing_information="",
            clarification_question="",
        )
    ]
    inputs = [_input(["R1"])]
    m = compute_metrics(golds, preds, inputs)
    assert m["unsupported_decision_rate"] == 1.0


def test_invalid_prediction_counts_as_wrong():
    golds = [_out(Status.RESOLVED, ["R1"])]
    preds: list[ModelOutput | None] = [None]
    inputs = [_input(["R1"])]
    m = compute_metrics(golds, preds, inputs, raw_valid=[False])
    assert m["accuracy"] == 0.0
    assert m["structured_output_validity"] == 0.0


def test_evidence_metrics_distinguish_all_samples_and_valid_only():
    golds = [_out(Status.RESOLVED, ["R1"]), _out(Status.RESOLVED, ["R1"])]
    preds: list[ModelOutput | None] = [_out(Status.RESOLVED, ["R1"]), None]
    inputs = [_input(["R1"]), _input(["R1"])]
    m = compute_metrics(golds, preds, inputs, raw_valid=[True, False])
    assert m["valid_predictions"] == 1
    assert m["evidence_accuracy"] == 0.5
    assert m["evidence_accuracy_valid_only"] == 1.0
    assert m["evidence_recall"] == 0.5
    assert m["evidence_recall_valid_only"] == 1.0
    assert m["evidence_precision"] == 1.0
    assert m["evidence_precision_valid_only"] == 1.0


def test_unsupported_decision_rate_measures_prevalidation_violations():
    golds = [_out(Status.RESOLVED, ["R1"]), _out(Status.RESOLVED, ["R1"]), _out(Status.RESOLVED, ["R1"])]
    preds: list[ModelOutput | None] = [_out(Status.RESOLVED, ["R1"]), None, None]
    inputs = [_input(["R1"]), _input(["R1"]), _input(["R1"])]
    payloads = [
        {"status": "RESOLVED", "related_policies": ["R1"]},
        {"status": "RESOLVED", "related_policies": ["R9"]},
        {"status": "RESOLVED", "related_policies": []},
    ]
    m = compute_metrics(
        golds,
        preds,
        inputs,
        raw_valid=[True, False, False],
        raw_payloads=payloads,
    )
    assert m["unsupported_decision_rate"] == round(2 / 3, 4)
    assert m["unsupported_decision_rate_post_validation"] == 0.0
    assert m["unsupported_decision_violation_counts"] == {
        "unknown_policy_id": 1,
        "resolved_without_evidence": 1,
    }
