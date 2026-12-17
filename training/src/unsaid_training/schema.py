"""Unsaid 学習パイプラインのデータモデル。

3 層に分かれている。

1. 形式知識 (``Policy`` / ``Condition``)
   正解を機械的に計算できる中間表現。ここが Ground Truth の唯一の情報源。
2. シナリオ (``Scenario``)
   業務上の 1 ケース。属性値の割り当てと、人間向けの自然文を持つ。
3. ラベル (``Label``)
   Ground Truth Engine が計算した期待出力。

モデルに実際に渡す入出力は ``ModelInput`` / ``ModelOutput`` で、
docs/model-contract.md の仕様と 1:1 で対応する。ここを変えるときは
必ず docs/model-contract.md とアプリ側の実装を同時に更新すること。
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Lang = Literal["ja", "en"]


class Status(StrEnum):
    """知識の状態。5 分類はプロダクト仕様で固定。"""

    RESOLVED = "RESOLVED"
    MISSING = "MISSING"
    CONFLICT = "CONFLICT"
    AMBIGUOUS = "AMBIGUOUS"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class Decision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"
    ESCALATE = "escalate"


class Op(StrEnum):
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LTE = "lte"
    GT = "gt"
    GTE = "gte"
    IN = "in"
    NOT_IN = "not_in"
    EXISTS = "exists"
    NOT_EXISTS = "not_exists"


class Atom(BaseModel):
    """単一の条件。``field`` の値を ``op`` で比較する。"""

    model_config = ConfigDict(frozen=True)

    kind: Literal["atom"] = "atom"
    field: str
    op: Op
    value: Any = None

    @model_validator(mode="after")
    def _check_value(self) -> Atom:
        if self.op in (Op.EXISTS, Op.NOT_EXISTS):
            return self
        if self.value is None:
            raise ValueError(f"operator {self.op} requires a value")
        if self.op in (Op.IN, Op.NOT_IN) and not isinstance(self.value, list):
            raise ValueError(f"operator {self.op} requires a list value")
        return self


class AllOf(BaseModel):
    kind: Literal["all"] = "all"
    conditions: list[Condition]


class AnyOf(BaseModel):
    kind: Literal["any"] = "any"
    conditions: list[Condition]


class NotCond(BaseModel):
    kind: Literal["not"] = "not"
    condition: Condition


class Vague(BaseModel):
    """自然言語の曖昧表現に依存し、真偽を決定できない条件。

    ``term`` は原文に現れる表現（例: "特別な事情"）。この条件が結果を
    左右する場合、そのシナリオは AMBIGUOUS になる。
    """

    kind: Literal["vague"] = "vague"
    term: str
    field: str | None = None


Condition = Annotated[
    Atom | AllOf | AnyOf | NotCond | Vague,
    Field(discriminator="kind"),
]

AllOf.model_rebuild()
AnyOf.model_rebuild()
NotCond.model_rebuild()


class Source(BaseModel):
    """原文への参照。抽出規則がどの文から来たかを追跡するために必須。"""

    document: str
    line: int
    section: str | None = None


class Policy(BaseModel):
    """検証可能な中間表現に変換された業務ルール。"""

    id: str
    domain: str
    scope: str  # 適用範囲。action と同じキーを使う
    action: str
    conditions: Condition
    decision: Decision
    exceptions: list[Condition] = Field(default_factory=list)
    priority: int = 100
    source: Source
    text: dict[str, str] = Field(default_factory=dict)  # lang -> 原文
    review_status: Literal["accepted", "needs_review"] = "accepted"
    version: int = 1


Policy.model_rebuild()


class Scenario(BaseModel):
    """業務上の 1 ケース。事実の割り当てだけを持つ。"""

    id: str
    domain: str
    scope: str
    values: dict[str, Any] = Field(default_factory=dict)
    unknown: list[str] = Field(default_factory=list)  # 意図的に不明にした属性
    origin: Literal["bva", "equivalence", "pairwise", "semantic", "mutation", "foreign"]


class ModelInput(BaseModel):
    """モデルへの入力。

    アプリ側 ``inference.request`` が送る JSON と同じ形にする。
    ``policies`` は ID -> 原文 1 文、``facts`` は属性名 -> 値。
    """

    model_config = ConfigDict(extra="forbid")

    action: str
    policies: dict[str, str]
    scope: str
    facts: dict[str, Any]


class ModelOutput(BaseModel):
    """モデルからの期待出力。

    アプリ側 ``inference.validate`` を通る形にする。値はすべて文字列で、
    該当しない項目は空文字（null は使わない）。
    """

    model_config = ConfigDict(extra="forbid")

    status: Status
    category: str = Field(max_length=500)
    related_policies: list[str]
    missing_information: str = Field(max_length=500)
    clarification_question: str = Field(max_length=500)

    @model_validator(mode="after")
    def _check_contract(self) -> ModelOutput:
        if self.status is Status.RESOLVED and not self.related_policies:
            raise ValueError("RESOLVED requires at least one policy id")
        if self.status is Status.CONFLICT and len(self.related_policies) < 2:
            raise ValueError("CONFLICT requires at least two policy ids")
        if len(set(self.related_policies)) != len(self.related_policies):
            raise ValueError("related_policies must not contain duplicates")
        gap = self.status in (Status.MISSING, Status.CONFLICT, Status.AMBIGUOUS)
        if bool(self.clarification_question.strip()) != gap:
            raise ValueError("clarification_question must be set only for gaps")
        return self


def validate_output(output: ModelOutput, policies: Mapping[str, object]) -> ModelOutput:
    """出力がアプリ側 ``inference.validate`` の規則 ID 存在確認を通ることを検証する。"""
    unknown = sorted({pid for pid in output.related_policies if pid not in policies})
    if unknown:
        raise ValueError(f"related_policies contains unknown policy ids: {unknown}")
    return output


class Sample(BaseModel):
    """データセット 1 行分の完全な情報。meta は学習に使わない。"""

    id: str
    family: str  # リーク防止の分割単位（知識ベース系統）
    lang: str
    split: Literal["train", "validation", "test"]
    input: ModelInput
    output: ModelOutput
    meta: dict[str, Any] = Field(default_factory=dict)
