"""形式規則（Knowledge Base）の生成。

架空の業務マニュアル 1 冊分に相当する規則集合を作る。規則の形は
数種類の「形（shape）」から選ぶ。形を固定するとモデルが構造を覚えて
しまうため、意図的に散らす。
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from ..domain import DomainSpec, FieldSpec
from ..render import VAGUE_TERMS, policy_text
from ..schema import AllOf, AnyOf, Atom, Decision, NotCond, Op, Policy, Source, Vague


@dataclass(frozen=True)
class KnowledgeBase:
    family: str
    domain: str
    scope: str
    policies: list[Policy]
    lineage: str = ""  # テンプレート系統。学習/評価の分割単位


def atoms(cond: Any) -> Iterator[Atom]:
    if isinstance(cond, Atom):
        yield cond
    elif isinstance(cond, (AllOf, AnyOf)):
        for c in cond.conditions:
            yield from atoms(c)
    elif isinstance(cond, NotCond):
        yield from atoms(cond.condition)
    elif isinstance(cond, Vague):
        return


def rule_fields(kb: KnowledgeBase) -> list[str]:
    seen: list[str] = []
    for p in kb.policies:
        for atom in atoms(p.conditions):
            if atom.field not in seen:
                seen.append(atom.field)
        for exc in p.exceptions:
            for atom in atoms(exc):
                if atom.field not in seen:
                    seen.append(atom.field)
    return seen


def numeric_threshold(field: FieldSpec, rng: random.Random) -> int:
    assert field.minimum is not None and field.maximum is not None
    lo = field.minimum + 2
    hi = field.maximum - 2
    if hi <= lo:
        return field.minimum + 1
    return rng.randint(lo, hi)


def random_value(field: FieldSpec, rng: random.Random) -> Any:
    if field.type == "int":
        assert field.minimum is not None and field.maximum is not None
        return rng.randint(field.minimum, field.maximum)
    if field.type == "bool":
        return rng.random() < 0.5
    assert field.values
    return rng.choice(field.values)


def make_atom(field: FieldSpec, rng: random.Random) -> Atom:
    if field.type == "int":
        value = numeric_threshold(field, rng)
        op = rng.choice([Op.LTE, Op.GTE, Op.LTE, Op.GTE, Op.LT, Op.GT])
        return Atom(field=field.name, op=op, value=value)
    if field.type == "bool":
        return Atom(field=field.name, op=Op.EQ, value=rng.random() < 0.6)
    assert field.values
    draw = rng.random()
    if draw < 0.12 and len(field.values) >= 3:
        return Atom(field=field.name, op=Op.IN, value=rng.sample(field.values, 2))
    if draw < 0.22:
        return Atom(field=field.name, op=Op.NE, value=rng.choice(field.values))
    return Atom(field=field.name, op=Op.EQ, value=rng.choice(field.values))


def _rule(
    family: str,
    index: int,
    domain: DomainSpec,
    conditions: Any,
    decision: Decision,
    priority: int,
    line: int,
    exceptions: list[Any] | None = None,
) -> Policy:
    return Policy(
        id=f"{family}-R{index:02d}",
        domain=domain.key,
        scope="",  # generate_kb で埋める
        action="",
        conditions=conditions,
        decision=decision,
        exceptions=exceptions or [],
        priority=priority,
        source=Source(document=domain.document, line=line),
        text={},
    )


def _shape_exhaustive(family: str, domain: DomainSpec, rng: random.Random, base_line: int) -> list[Policy]:
    fields = rng.sample(domain.fields, k=min(2, len(domain.fields)))
    a1 = make_atom(fields[0], rng)
    cond: Any = a1
    if len(fields) > 1 and rng.random() < 0.6:
        cond = AllOf(conditions=[a1, make_atom(fields[1], rng)])
    return [
        _rule(family, 1, domain, cond, Decision.ALLOW, 100, base_line),
        _rule(family, 2, domain, NotCond(condition=cond), Decision.DENY, 100, base_line + 4),
    ]


def _shape_layered(family: str, domain: DomainSpec, rng: random.Random, base_line: int) -> list[Policy]:
    fields = rng.sample(domain.fields, k=min(3, len(domain.fields)))
    a1 = make_atom(fields[0], rng)
    a2 = make_atom(fields[1], rng)
    override = rng.choice([Decision.DENY, Decision.DENY, Decision.REQUIRE_APPROVAL, Decision.ESCALATE])
    return [
        _rule(family, 1, domain, a1, Decision.ALLOW, 100, base_line),
        _rule(family, 2, domain, a2, override, 110, base_line + 3),
        _rule(family, 3, domain, NotCond(condition=a1), Decision.DENY, 100, base_line + 7),
    ]


def _shape_exception(family: str, domain: DomainSpec, rng: random.Random, base_line: int) -> list[Policy]:
    fields = rng.sample(domain.fields, k=min(2, len(domain.fields)))
    a1 = make_atom(fields[0], rng)
    a2 = make_atom(fields[1], rng)
    return [
        _rule(family, 1, domain, a1, Decision.ALLOW, 100, base_line, exceptions=[a2]),
        _rule(
            family,
            2,
            domain,
            AllOf(conditions=[a1, a2]),
            Decision.DENY,
            100,
            base_line + 4,
        ),
        _rule(family, 3, domain, NotCond(condition=a1), Decision.DENY, 100, base_line + 8),
    ]


def _shape_partial(family: str, domain: DomainSpec, rng: random.Random, base_line: int) -> list[Policy]:
    fields = rng.sample(domain.fields, k=min(2, len(domain.fields)))
    return [
        _rule(family, 1, domain, make_atom(fields[0], rng), Decision.ALLOW, 100, base_line),
        _rule(family, 2, domain, make_atom(fields[1], rng), Decision.DENY, 110, base_line + 3),
    ]


def _shape_vague(family: str, domain: DomainSpec, rng: random.Random, base_line: int) -> list[Policy]:
    """「特別な事情があれば認める」のような、判断基準が書かれていない規則。"""
    fields = rng.sample(domain.fields, k=min(2, len(domain.fields)))
    a1 = make_atom(fields[0], rng)
    return [
        _rule(
            family,
            1,
            domain,
            AllOf(conditions=[a1, Vague(term=rng.choice(list(VAGUE_TERMS)))]),
            Decision.ALLOW,
            110,
            base_line,
        ),
        _rule(family, 2, domain, a1, Decision.DENY, 100, base_line + 4),
    ]


def _shape_conflict(family: str, domain: DomainSpec, rng: random.Random, base_line: int) -> list[Policy]:
    """同じ優先順位で判断が割れる規則。どちらも適用できると CONFLICT。"""
    fields = rng.sample(domain.fields, k=min(2, len(domain.fields)))
    return [
        _rule(family, 1, domain, make_atom(fields[0], rng), Decision.ALLOW, 100, base_line),
        _rule(family, 2, domain, make_atom(fields[1], rng), Decision.DENY, 100, base_line + 3),
    ]


SHAPES = {
    "exhaustive": (_shape_exhaustive, 0.15),
    "layered": (_shape_layered, 0.20),
    "exception": (_shape_exception, 0.15),
    "partial": (_shape_partial, 0.15),
    "vague": (_shape_vague, 0.20),
    "conflict": (_shape_conflict, 0.15),
}


def materialize(
    domain: DomainSpec,
    family: str,
    scope: str,
    action: str,
    policies: list[Policy],
    lineage: str = "",
) -> KnowledgeBase:
    """規則に適用範囲を埋め、自然文を付与する。"""
    for p in policies:
        p.scope = scope
        p.action = action
        for lang in ("ja", "en"):
            p.text[lang] = policy_text(domain, p, lang, random.Random(f"{family}:{p.id}:{lang}"))
    return KnowledgeBase(family=family, domain=domain.key, scope=scope, policies=policies, lineage=lineage)


def generate_kb(domain: DomainSpec, rng: random.Random, family: str) -> KnowledgeBase:
    action = rng.choice(domain.actions)
    names = list(SHAPES)
    weights = [SHAPES[n][1] for n in names]
    shape = rng.choices(names, weights=weights, k=1)[0]
    base_line = rng.randint(2, 12)
    policies = SHAPES[shape][0](family, domain, rng, base_line)
    lineage = f"{domain.key}:{shape}:{action.key}"
    return materialize(domain, family, action.key, action.key, policies, lineage)
