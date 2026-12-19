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

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product
from typing import Any

from .domain import FieldSpec, get_domain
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


AtomKey = tuple[str, str, str, str]


def _atom_key_parts(cond: Atom) -> tuple[AtomKey, bool]:
    """同じ条件・その否定を同じ基底キーに正規化し、否定フラグを返す。"""
    if cond.op in (Op.LT, Op.GTE):
        base, negated = Op.LT, cond.op is Op.GTE
    elif cond.op in (Op.LTE, Op.GT):
        base, negated = Op.LTE, cond.op is Op.GT
    elif cond.op in (Op.EQ, Op.NE):
        base, negated = Op.EQ, cond.op is Op.NE
    elif cond.op in (Op.IN, Op.NOT_IN):
        base, negated = Op.IN, cond.op is Op.NOT_IN
    elif cond.op in (Op.EXISTS, Op.NOT_EXISTS):
        base, negated = Op.EXISTS, cond.op is Op.NOT_EXISTS
    else:  # pragma: no cover - schema の Op は網羅済み
        raise ValueError(f"unsupported operator: {cond.op}")
    value = json.dumps(cond.value, sort_keys=True, ensure_ascii=False, default=str)
    return ("atom", cond.field, base.value, value), negated


def _vague_key(cond: Vague) -> AtomKey:
    return ("vague", cond.term, cond.field or "", "")


def _collect_unknown_predicates(
    cond: Any,
    values: dict[str, Any],
    atoms: dict[AtomKey, tuple[Atom, bool]],
    vague: set[AtomKey],
) -> None:
    if isinstance(cond, Atom):
        if eval_condition(cond, values).value is UNKNOWN:
            key, negated = _atom_key_parts(cond)
            atoms.setdefault(key, (cond, negated))
        return
    if isinstance(cond, Vague):
        vague.add(_vague_key(cond))
        return
    if isinstance(cond, (AllOf, AnyOf)):
        for c in cond.conditions:
            _collect_unknown_predicates(c, values, atoms, vague)
        return
    if isinstance(cond, NotCond):
        _collect_unknown_predicates(cond.condition, values, atoms, vague)
        return
    raise TypeError(f"unknown condition node: {type(cond)!r}")


def _candidate_values(field: str, spec: FieldSpec | None, atoms: list[tuple[Atom, AtomKey, bool]]) -> list[Any]:
    """属性の取り得る値から、比較条件の真偽を網羅する候補を作る。"""
    if spec is not None:
        if spec.type == "bool":
            return [True, False]
        if spec.type == "enum":
            assert spec.values is not None
            return list(spec.values)
        raw: set[int] = set()
        if spec.minimum is not None:
            raw.add(spec.minimum)
        if spec.maximum is not None:
            raw.add(spec.maximum)
        for atom, _, _ in atoms:
            items = atom.value if isinstance(atom.value, list) else [atom.value]
            for item in items:
                if isinstance(item, int) and not isinstance(item, bool):
                    raw.update((item - 1, item, item + 1))
        if spec.minimum is not None and spec.maximum is not None:
            raw = {v for v in raw if spec.minimum <= v <= spec.maximum}
            if not raw:
                raw.update((spec.minimum, spec.maximum))
        return sorted(raw) if raw else [spec.minimum or 0]

    raw_values: list[Any] = []
    for atom, _, _ in atoms:
        raw_values.extend(atom.value if isinstance(atom.value, list) else [atom.value])
    bools = [v for v in raw_values if isinstance(v, bool)]
    if bools:
        return [True, False]
    nums = [v for v in raw_values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if nums:
        candidates: set[int | float] = set()
        for value in nums:
            candidates.update((value - 1, value, value + 1))
        return sorted(candidates)
    unique: list[Any] = []
    for value in raw_values:
        if value not in unique:
            unique.append(value)
    return unique or [None]


def _field_specs(relevant: list[Policy], scenario: Scenario) -> dict[str, FieldSpec]:
    specs: dict[str, FieldSpec] = {}
    for key in {p.domain for p in relevant} | {scenario.domain}:
        try:
            domain = get_domain(key)
        except KeyError:
            continue
        for field in domain.fields:
            specs.setdefault(field.name, field)
    return specs


def _field_assignments(
    field: str,
    spec: FieldSpec | None,
    atoms: list[tuple[Atom, AtomKey, bool]],
    values: dict[str, Any],
) -> list[dict[AtomKey, bool]]:
    candidates = _candidate_values(field, spec, atoms)
    possible: set[tuple[tuple[AtomKey, bool], ...]] = set()
    for candidate in candidates:
        probe = dict(values)
        probe[field] = candidate
        assignment: dict[AtomKey, bool] = {}
        consistent = True
        for atom, key, negated in atoms:
            result = eval_condition(atom, probe).value
            if result is UNKNOWN:
                consistent = False
                break
            assignment[key] = bool(result) != negated
        if consistent:
            possible.add(tuple(sorted(assignment.items())))
    if not possible:
        keys = [key for _, key, _ in atoms]
        for flags in product([False, True], repeat=len(keys)):
            possible.add(tuple(sorted(zip(keys, flags, strict=True))))
    return [dict(items) for items in sorted(possible)]


def _eval_with_assignment(cond: Any, values: dict[str, Any], assignment: dict[AtomKey, bool]) -> bool:
    """未知の原子命題への割り当ての下で条件を 2 値評価する。"""
    if isinstance(cond, Atom):
        key, negated = _atom_key_parts(cond)
        if key in assignment:
            return assignment[key] != negated
        result = eval_condition(cond, values).value
        if result is UNKNOWN:  # pragma: no cover - 未知キーは事前に収集している
            raise KeyError(key)
        return result
    if isinstance(cond, Vague):
        key = _vague_key(cond)
        if key not in assignment:  # pragma: no cover
            raise KeyError(key)
        return assignment[key]
    if isinstance(cond, AllOf):
        return all(_eval_with_assignment(c, values, assignment) for c in cond.conditions)
    if isinstance(cond, AnyOf):
        return any(_eval_with_assignment(c, values, assignment) for c in cond.conditions)
    if isinstance(cond, NotCond):
        return not _eval_with_assignment(cond.condition, values, assignment)
    raise TypeError(f"unknown condition node: {type(cond)!r}")


def _applicable_with_assignment(policy: Policy, values: dict[str, Any], assignment: dict[AtomKey, bool]) -> bool:
    if not _eval_with_assignment(policy.conditions, values, assignment):
        return False
    return not any(_eval_with_assignment(e, values, assignment) for e in policy.exceptions)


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
    unknown = [(p, e) for p, e in evals if e.value is None]

    # 不明な属性については、ドメインの取り得る値から実際に成立し得る
    # 条件の組み合わせだけを列挙する。曖昧表現は独立した真偽で扱う。
    unknown_atoms: dict[AtomKey, tuple[Atom, bool]] = {}
    vague_keys: set[AtomKey] = set()
    for p in relevant:
        _collect_unknown_predicates(p.conditions, scenario.values, unknown_atoms, vague_keys)
        for exc in p.exceptions:
            _collect_unknown_predicates(exc, scenario.values, unknown_atoms, vague_keys)

    specs = _field_specs(relevant, scenario)
    atoms_by_field: dict[str, list[tuple[Atom, AtomKey, bool]]] = defaultdict(list)
    for key in sorted(unknown_atoms):
        atom, negated = unknown_atoms[key]
        atoms_by_field[key[1]].append((atom, key, negated))

    field_options: list[list[dict[AtomKey, bool]]] = []
    for field in sorted(atoms_by_field):
        field_options.append(
            _field_assignments(field, specs.get(field), atoms_by_field[field], scenario.values)
        )
    ordered_vague = sorted(vague_keys)
    field_choices = product(*field_options) if field_options else [()]

    # 同じ判定になる解釈が複数ある場合は、最上位として根拠になり得る
    # ポリシー ID の和集合を related とする（最初の充足例に依存させない）。
    outcomes: dict[Any, set[str]] = {}
    for field_choice in field_choices:
        base_assignment: dict[AtomKey, bool] = {}
        for part in field_choice:
            base_assignment.update(part)
        for vague_flags in product([False, True], repeat=len(ordered_vague)):
            assignment = {
                **base_assignment,
                **dict(zip(ordered_vague, vague_flags, strict=True)),
            }
            active = [p for p in relevant if _applicable_with_assignment(p, scenario.values, assignment)]
            outcome = _resolve(active)
            related_ids = outcomes.setdefault(outcome, set())
            if outcome is not NONE:
                top = max(p.priority for p in active)
                related_ids.update(p.id for p in active if p.priority == top)

    if len(outcomes) == 1:
        key, related_ids = next(iter(outcomes.items()))
        if key is CONFLICT:
            return Verdict(
                status=Status.CONFLICT,
                decision=None,
                category="conflicting_rules",
                related=tuple(sorted(related_ids)),
                reason="same_priority_conflicting_decisions",
            )
        if key is NONE:
            return _undefined_case(relevant, scenario)
        return Verdict(
            status=Status.RESOLVED,
            decision=key,
            category=None,
            related=tuple(sorted(related_ids)),
            reason="covered_by_policy" if not unknown else "same_decision_under_all_interpretations",
        )

    missing: set[str] = set()
    vague: set[str] = set()
    for _, e in unknown:
        missing |= set(e.missing_fields)
        vague |= set(e.vague_terms)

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
