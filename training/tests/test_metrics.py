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
