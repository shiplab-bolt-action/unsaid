"""Scenario Generator。

ソフトウェアテストの技法を業務知識に適用してシナリオを作る。

* Boundary Value Analysis: 数値条件のしきい値の前後
* Equivalence Partitioning: 同じ判断になる値の代表
* Combinatorial Testing: 複数条件の同時成立（組み合わせ爆発を抑えるため 2 因子まで）
* Semantic Edge Cases: 属性が不明なケース

「規則に関係しない属性」にもランダムな値を入れてノイズにする。
これは、モデルが無関係な属性に反応しないことを学習させるため。
"""

from __future__ import annotations

import itertools
import random
from typing import Any

from ..domain import DOMAIN_KEYS, DomainSpec, FieldSpec, get_domain
from ..render import scenario_text
from ..schema import Atom, Scenario
from .policies import KnowledgeBase, atoms, random_value

Origin = str


def _rule_atoms(kb: KnowledgeBase) -> list[Atom]:
    out: list[Atom] = []
    for p in kb.policies:
        out.extend(atoms(p.conditions))
        for exc in p.exceptions:
            out.extend(atoms(exc))
    return out


def _thresholds(kb: KnowledgeBase, field: str) -> list[int]:
    vals = {
        a.value
        for a in _rule_atoms(kb)
        if a.field == field and isinstance(a.value, int) and not isinstance(a.value, bool)
    }
    return sorted(vals)


def _representatives(kb: KnowledgeBase, field: FieldSpec) -> list[Any]:
    if field.type == "int":
        assert field.minimum is not None and field.maximum is not None
        vals: list[int] = []
        for t in _thresholds(kb, field.name):
            for delta in (-1, 0, 1):
                v = t + delta
                if field.minimum <= v <= field.maximum:
                    vals.append(v)
        return sorted(set(vals)) or [field.minimum, field.maximum]
    if field.type == "bool":
        return [True, False]
    assert field.values
    return list(field.values)


def _fill(
    domain: DomainSpec,
    scope: str,
    partial: dict[str, Any],
    unknown: list[str],
    origin: Origin,
    sid: str,
    rng: random.Random,
) -> Scenario:
    values = dict(partial)
    for f in domain.fields:
        if f.name in values or f.name in unknown:
            continue
        values[f.name] = random_value(f, rng)
    scenario = Scenario(
        id=sid,
        domain=domain.key,
        scope=scope,
        values=values,
        unknown=list(unknown),
        origin=origin,  # type: ignore[arg-type]
    )
    for lang in ("ja", "en"):
        scenario.text[lang] = scenario_text(domain, scenario, lang)
    return scenario


def generate_scenarios(
    domain: DomainSpec,
    kb: KnowledgeBase,
    rng: random.Random,
    limit: int = 10,
) -> list[Scenario]:
    play_fields = [domain.field(n) for n in _ordered_fields(kb)]
    candidates: list[tuple[Origin, dict[str, Any], list[str]]] = []

    # 1. Boundary Value Analysis
    for field in play_fields:
        if field.type != "int":
            continue
        for t in _thresholds(kb, field.name):
            for delta in (-1, 0, 1):
                v = t + delta
                if (
                    field.minimum is not None
                    and field.maximum is not None
                    and not (field.minimum <= v <= field.maximum)
                ):
                    continue
                candidates.append(("bva", {field.name: v}, []))

    # 2. Equivalence Partitioning
    for field in play_fields:
        if field.type == "int":
            continue
        for v in _representatives(kb, field):
            candidates.append(("equivalence", {field.name: v}, []))

    # 3. Combinatorial (2 因子まで)
    for f1, f2 in itertools.combinations(play_fields, 2):
        reps1 = _representatives(kb, f1)[:2]
        reps2 = _representatives(kb, f2)[:2]
        for v1, v2 in itertools.product(reps1, reps2):
            candidates.append(("pairwise", {f1.name: v1, f2.name: v2}, []))

    # 4. Semantic edge cases: 判断に必要な属性が不明
    for field in play_fields:
        candidates.append(("semantic", {}, [field.name]))

    # 5. 数値の極端な値
    for field in play_fields:
        if field.type == "int" and field.minimum is not None and field.maximum is not None:
            candidates.append(("bva", {field.name: field.minimum}, []))
            candidates.append(("bva", {field.name: field.maximum}, []))

    # 同じ値の割り当ては 1 つにまとめる（完全重複データの原因になる）
    unique: dict[tuple[Any, ...], tuple[Origin, dict[str, Any], list[str]]] = {}
    for origin, partial, unknown in candidates:
        key = (tuple(sorted(partial.items())), tuple(sorted(unknown)))
        unique.setdefault(key, (origin, partial, unknown))

    selected = _select(list(unique.values()), limit, rng)
    scenarios: list[Scenario] = []
    seen: set[tuple[Any, ...]] = set()
    for origin, partial, unknown in selected:
        scenario = _fill(domain, kb.scope, partial, unknown, origin, "", rng)
        key = (tuple(sorted(scenario.values.items())), tuple(sorted(scenario.unknown)))
        if key in seen:
            continue
        seen.add(key)
        scenario.id = f"{kb.family}-S{len(scenarios):02d}"
        scenarios.append(scenario)
    return scenarios


def _select(
    candidates: list[tuple[Origin, dict[str, Any], list[str]]],
    limit: int,
    rng: random.Random,
) -> list[tuple[Origin, dict[str, Any], list[str]]]:
    """origin の偏りを抑えつつ limit 件に絞る。"""
    buckets: dict[str, list[tuple[Origin, dict[str, Any], list[str]]]] = {}
    for item in candidates:
        buckets.setdefault(item[0], []).append(item)
    for items in buckets.values():
        rng.shuffle(items)

    order = ["bva", "equivalence", "pairwise", "semantic"]
    picked: list[tuple[Origin, dict[str, Any], list[str]]] = []
    while len(picked) < limit and any(buckets.values()):
        for origin in order:
            if len(picked) >= limit:
                break
            if buckets.get(origin):
                picked.append(buckets[origin].pop())
    return picked


def _ordered_fields(kb: KnowledgeBase) -> list[str]:
    seen: list[str] = []
    for atom in _rule_atoms(kb):
        if atom.field not in seen:
            seen.append(atom.field)
    return seen


def foreign_scenarios(kb: KnowledgeBase, rng: random.Random, count: int = 1) -> list[Scenario]:
    """適用範囲外のシナリオ。別業務の相談が飛んできた状況を作る。"""
    out: list[Scenario] = []
    for i in range(count):
        others = [k for k in DOMAIN_KEYS if k != kb.domain]
        other = get_domain(rng.choice(others))
        actions = [a for a in other.actions if a.key != kb.scope]
        action = rng.choice(actions)
        values = {f.name: random_value(f, rng) for f in other.fields}
        scenario = Scenario(
            id=f"{kb.family}-X{i:02d}",
            domain=other.key,
            scope=action.key,
            values=values,
            unknown=[],
            origin="foreign",
        )
        for lang in ("ja", "en"):
            scenario.text[lang] = scenario_text(other, scenario, lang)
        out.append(scenario)
    return out
