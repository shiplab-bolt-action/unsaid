"""決定的な Ground Truth Engine。

このモジュールが本プロジェクトの心臓部。自然言語もモデルも使わず、
形式化された規則とシナリオの割り当てから期待ラベルを計算する。

設計の要点:

* 条件は **3 値論理**（真 / 偽 / 不明）で評価する。
  属性値が無い場合と、自然言語の曖昧表現に依存する場合の両方が「不明」になる。
* 不明な条件は「成立する / しない」の両方を列挙して、結論が変わるかを見る。
  結論が変われば知識が不足しているということ。
* 優先順位で解決できるものは CONFLICT にしない。
* 規則に該当しないこと (MISSING) と、明示的に禁止されていること (RESOLVED + deny)
  を区別する。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product
from typing import Any

from .schema import (
    AllOf,
    AnyOf,
    Atom,
    Decision,
    NotCond,
    Op,
    Policy,
    Scenario,
    Status,
    Vague,
)

UNKNOWN = None


@dataclass(frozen=True)
class EvalResult:
    value: bool | None
    missing_fields: frozenset[str] = frozenset()
    vague_terms: frozenset[str] = frozenset()


def _merge(results: Iterable[EvalResult]) -> tuple[frozenset[str], frozenset[str]]:
    missing: set[str] = set()
    vague: set[str] = set()
    for r in results:
        missing |= r.missing_fields
        vague |= r.vague_terms
    return frozenset(missing), frozenset(vague)


def _compare(left: Any, op: Op, right: Any) -> bool:
    if op is Op.EQ:
        return bool(left == right)
    if op is Op.NE:
        return bool(left != right)
    if op is Op.LT:
        return bool(left < right)
    if op is Op.LTE:
        return bool(left <= right)
    if op is Op.GT:
        return bool(left > right)
    if op is Op.GTE:
        return bool(left >= right)
    if op is Op.IN:
        return bool(left in right)
    if op is Op.NOT_IN:
        return bool(left not in right)
    raise ValueError(f"unsupported operator: {op}")


def eval_condition(cond: Any, values: dict[str, Any]) -> EvalResult:
    """条件を 3 値論理で評価する。"""
    if isinstance(cond, Atom):
        if cond.op is Op.EXISTS:
            return EvalResult(values.get(cond.field) is not None)
        if cond.op is Op.NOT_EXISTS:
            return EvalResult(values.get(cond.field) is None)
        if cond.field not in values or values[cond.field] is None:
            return EvalResult(UNKNOWN, missing_fields=frozenset({cond.field}))
        try:
            return EvalResult(_compare(values[cond.field], cond.op, cond.value))
        except TypeError:
            # 型の食い違いは「判定不能」として扱い、黙って真偽を決めない。
            return EvalResult(UNKNOWN, missing_fields=frozenset({cond.field}))

    if isinstance(cond, Vague):
        return EvalResult(UNKNOWN, vague_terms=frozenset({cond.term}))

    if isinstance(cond, AllOf):
        parts = [eval_condition(c, values) for c in cond.conditions]
        missing, vague = _merge(parts)
        if any(p.value is False for p in parts):
            return EvalResult(False, missing, vague)
        if any(p.value is UNKNOWN for p in parts):
            return EvalResult(UNKNOWN, missing, vague)
        return EvalResult(True, missing, vague)

    if isinstance(cond, AnyOf):
        parts = [eval_condition(c, values) for c in cond.conditions]
        missing, vague = _merge(parts)
        if any(p.value is True for p in parts):
            return EvalResult(True, missing, vague)
        if any(p.value is UNKNOWN for p in parts):
            return EvalResult(UNKNOWN, missing, vague)
        return EvalResult(False, missing, vague)

    if isinstance(cond, NotCond):
        inner = eval_condition(cond.condition, values)
        if inner.value is UNKNOWN:
            return EvalResult(UNKNOWN, inner.missing_fields, inner.vague_terms)
        return EvalResult(not inner.value, inner.missing_fields, inner.vague_terms)

    raise TypeError(f"unknown condition node: {type(cond)!r}")


def rule_applicability(policy: Policy, values: dict[str, Any]) -> EvalResult:
    """規則が適用されるかを評価する。

    規則は「条件が成立」かつ「どの例外も成立しない」ときに適用される。
    例外が不明な場合は、規則の適用可否も不明になる。
    """
    cond = eval_condition(policy.conditions, values)
    exc = [eval_condition(e, values) for e in policy.exceptions]

    missing, vague = _merge([cond, *exc])

    if any(e.value is True for e in exc):
        return EvalResult(False)
    if cond.value is False:
        return EvalResult(False)
    if cond.value is UNKNOWN or any(e.value is UNKNOWN for e in exc):
        return EvalResult(UNKNOWN, missing, vague)
    return EvalResult(True, missing, vague)


def _count_true_atoms(cond: Any, values: dict[str, Any]) -> int:
    if isinstance(cond, Atom):
        return 1 if eval_condition(cond, values).value is True else 0
    if isinstance(cond, (AllOf, AnyOf)):
        return sum(_count_true_atoms(c, values) for c in cond.conditions)
    if isinstance(cond, NotCond):
        return _count_true_atoms(cond.condition, values)
    return 0


@dataclass(frozen=True)
class Verdict:
    """Ground Truth の判定結果。自然文は render 側で組み立てる。"""

    status: Status
    decision: Decision | None
    category: str | None
    related: tuple[str, ...]
    missing_fields: tuple[str, ...] = ()
    vague_terms: tuple[str, ...] = ()
    reason: str = ""


CONFLICT = "__conflict__"
NONE = "__none__"


def _resolve(active: list[Policy]) -> Decision | str:
    """適用規則の集合から最終判断を求める。優先順位が同じで判断が割れたら矛盾。"""
    if not active:
        return NONE
    top = max(p.priority for p in active)
    decisions = {p.decision for p in active if p.priority == top}
    if len(decisions) > 1:
        return CONFLICT
    return next(iter(decisions))


def judge(policies: list[Policy], scenario: Scenario) -> Verdict:
    """シナリオに対する期待ラベルを計算する。"""
    scopes = {p.scope for p in policies}
    if scenario.scope not in scopes:
        return Verdict(
            status=Status.OUT_OF_SCOPE,
            decision=None,
            category="out_of_scope",
            related=(),
            reason="scenario_scope_not_covered",
        )

    relevant = [p for p in policies if p.scope == scenario.scope]
    evals = [(p, rule_applicability(p, scenario.values)) for p in relevant]
    definite = [p for p, e in evals if e.value is True]
    unknown = [(p, e) for p, e in evals if e.value is None]

    base = _resolve(definite)
    if base is CONFLICT:
        top = max(p.priority for p in definite)
        ids = tuple(sorted(p.id for p in definite if p.priority == top))
        return Verdict(
            status=Status.CONFLICT,
            decision=None,
            category="conflicting_rules",
            related=ids,
            reason="same_priority_conflicting_decisions",
        )

    if not unknown:
        if base is NONE:
            return _undefined_case(relevant, scenario)
        return Verdict(
            status=Status.RESOLVED,
            decision=base,  # type: ignore[arg-type]
            category=None,
            related=tuple(sorted(p.id for p in definite if p.priority == max(q.priority for q in definite))),
            reason="covered_by_policy",
        )

    # 不明な条件を「成立する/しない」で列挙し、結論が変わるか確認する。
    missing: set[str] = set()
    vague: set[str] = set()
    for _, e in unknown:
        missing |= set(e.missing_fields)
        vague |= set(e.vague_terms)

    outcomes: dict[Any, list[Policy]] = {}
    if len(unknown) > 12:  # pragma: no cover - 生成器では起こらない
        active = definite + [p for p, _ in unknown]
        outcomes.setdefault(_resolve(active), active)
    else:
        for flags in product([False, True], repeat=len(unknown)):
            active = definite + [p for (p, _), on in zip(unknown, flags, strict=True) if on]
            outcomes.setdefault(_resolve(active), active)

    if len(outcomes) == 1:
        key = next(iter(outcomes))
        if key is NONE:
            return _undefined_case(relevant, scenario)
        return Verdict(
            status=Status.RESOLVED,
            decision=key,
            category=None,
            related=tuple(sorted(p.id for p in outcomes[key] if p.priority == max(q.priority for q in outcomes[key]))),
            reason="same_decision_under_all_interpretations",
        )

    related = tuple(sorted({p.id for p, _ in unknown}))
    if missing:
        return Verdict(
            status=Status.MISSING,
            decision=None,
            category="missing_attribute",
            related=related,
            missing_fields=tuple(sorted(missing)),
            reason="decision_depends_on_undefined_attribute",
        )
    return Verdict(
        status=Status.AMBIGUOUS,
        decision=None,
        category="vague_criterion",
        related=related,
        vague_terms=tuple(sorted(vague)),
        reason="decision_depends_on_vague_term",
    )


def _undefined_case(relevant: list[Policy], scenario: Scenario) -> Verdict:
    """適用できる規則が存在しない場合。"""
    scored = sorted(
        ((_count_true_atoms(p.conditions, scenario.values), p.id) for p in relevant),
        reverse=True,
    )
    related = tuple(sorted(pid for score, pid in scored[:2] if score > 0))
    return Verdict(
        status=Status.MISSING,
        decision=None,
        category="undefined_case",
        related=related,
        reason="no_applicable_policy",
    )
