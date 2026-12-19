"""Policy Mutator。

規則集合を意図的に壊し、知識の欠落・矛盾・曖昧さを人工的に作る。
正解ラベルは壊した後の規則集合に対して Ground Truth Engine で計算する
ので、ラベルは常に自己整合している（手作業のラベル付けが不要）。
"""

from __future__ import annotations

import copy
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..domain import DomainSpec
from ..render import VAGUE_TERMS
from ..schema import AllOf, AnyOf, Atom, Decision, NotCond, Op, Policy, Vague
from .policies import KnowledgeBase, materialize, rule_fields

OPPOSITE: dict[Decision, Decision] = {
    Decision.ALLOW: Decision.DENY,
    Decision.DENY: Decision.ALLOW,
    Decision.REQUIRE_APPROVAL: Decision.ALLOW,
    Decision.ESCALATE: Decision.ALLOW,
}

VAGUE_KEYS = list(VAGUE_TERMS)


@dataclass(frozen=True)
class Variant:
    kind: str
    kb: KnowledgeBase


def _next_id(policies: list[Policy]) -> str:
    nums = [int(p.id.rsplit("R", 1)[-1]) for p in policies]
    return f"{policies[0].id.rsplit('R', 1)[0]}R{max(nums) + 1:02d}"


def _walk_atoms(cond: Any) -> list[Atom]:
    if isinstance(cond, Atom):
        return [cond]
    if isinstance(cond, (AllOf,)):
        out: list[Atom] = []
        for c in cond.conditions:
            out.extend(_walk_atoms(c))
        return out
    if isinstance(cond, NotCond):
        return _walk_atoms(cond.condition)
    return []


def delete_rule(policies: list[Policy], rng: random.Random) -> list[Policy] | None:
    if len(policies) <= 1:
        return None
    # 「〜でない場合は認めない」という受け皿を消すと、未定義ケースが生まれる。
    fallbacks = [p for p in policies if isinstance(p.conditions, NotCond)]
    target = rng.choice(fallbacks) if fallbacks and rng.random() < 0.7 else rng.choice(policies)
    return [p for p in policies if p.id != target.id]


def add_conflict(policies: list[Policy], rng: random.Random) -> list[Policy] | None:
    target = rng.choice(policies)
    twin = copy.deepcopy(target)
    twin.id = _next_id(policies)
    twin.decision = OPPOSITE[target.decision]
    twin.priority = target.priority
    twin.exceptions = []
    return [*policies, twin]


def add_vague_exception(policies: list[Policy], rng: random.Random) -> list[Policy] | None:
    candidates = [p for p in policies if not isinstance(p.conditions, NotCond)]
    if not candidates:
        return None
    target = rng.choice(candidates)
    out = []
    for p in policies:
        if p.id == target.id:
            p = copy.deepcopy(p)
            p.exceptions = [*p.exceptions, Vague(term=rng.choice(VAGUE_KEYS))]
        out.append(p)
    return out


def shift_threshold(policies: list[Policy], rng: random.Random) -> list[Policy] | None:
    targets: list[tuple[Policy, Atom]] = []
    for p in policies:
        for atom in _walk_atoms(p.conditions):
            if atom.op in (Op.LT, Op.LTE, Op.GT, Op.GTE) and isinstance(atom.value, int):
                targets.append((p, atom))
    if not targets:
        return None
    policy, atom = rng.choice(targets)
    delta = rng.choice([-1, 1, -5, 5])
    replacement = atom.model_copy(update={"value": atom.value + delta})
    out = []
    for p in policies:
        if p.id != policy.id:
            out.append(p)
            continue
        p = copy.deepcopy(p)
        p.conditions = _replace_atom(p.conditions, atom, replacement)
        p.exceptions = [_replace_atom(e, atom, replacement) for e in p.exceptions]
        out.append(p)
    return out


def _replace_atom(node: Any, old: Atom, new: Atom) -> Any:
    """条件木の中の old を new に置き換えて返す（根が Atom の場合も扱う）。"""
    if node == old:
        return new
    if isinstance(node, (AllOf, AnyOf)):
        node.conditions = [_replace_atom(c, old, new) for c in node.conditions]
    elif isinstance(node, NotCond):
        node.condition = _replace_atom(node.condition, old, new)
    return node


def flip_decision(policies: list[Policy], rng: random.Random) -> list[Policy] | None:
    target = rng.choice(policies)
    out = []
    for p in policies:
        if p.id == target.id:
            p = copy.deepcopy(p)
            p.decision = OPPOSITE[p.decision]
        out.append(p)
    return out


def drop_exceptions(policies: list[Policy], rng: random.Random) -> list[Policy] | None:
    candidates = [p for p in policies if p.exceptions]
    if not candidates:
        return None
    target = rng.choice(candidates)
    out = []
    for p in policies:
        if p.id == target.id:
            p = copy.deepcopy(p)
            p.exceptions = []
        out.append(p)
    return out


def lower_priority(policies: list[Policy], rng: random.Random) -> list[Policy] | None:
    candidates = [p for p in policies if p.priority > 100]
    if not candidates:
        return None
    target = rng.choice(candidates)
    out = []
    for p in policies:
        if p.id == target.id:
            p = copy.deepcopy(p)
            p.priority = 100
        out.append(p)
    return out


MUTATORS: dict[str, tuple[Callable[[list[Policy], random.Random], list[Policy] | None], float]] = {
    "delete_rule": (delete_rule, 0.22),
    "add_conflict": (add_conflict, 0.24),
    "add_vague_exception": (add_vague_exception, 0.30),
    "shift_threshold": (shift_threshold, 0.10),
    "flip_decision": (flip_decision, 0.06),
    "drop_exceptions": (drop_exceptions, 0.05),
    "lower_priority": (lower_priority, 0.11),
}


def _fingerprint(policies: list[Policy]) -> str:
    return "|".join(
        f"{p.id}:{p.decision.value}:{p.priority}:"
        f"{p.conditions.model_dump_json()}:{[e.model_dump_json() for e in p.exceptions]}"
        for p in policies
    )


def mutate(kb: KnowledgeBase, domain: DomainSpec, rng: random.Random, count: int = 3) -> list[Variant]:
    """同じ知識ベースから、異なる壊し方をした変種を作る。"""
    names = list(MUTATORS)
    weights = [MUTATORS[n][1] for n in names]
    chosen = rng.choices(names, weights=weights, k=count * 2)

    variants: list[Variant] = []
    used: set[str] = set()
    for name in chosen:
        if name in used:
            continue
        fn = MUTATORS[name][0]
        result = fn(copy.deepcopy(kb.policies), rng)
        if result is None:
            continue
        # 見かけ上なにも変わっていない変異は捨てる（重複データの原因になる）
        if _fingerprint(result) == _fingerprint(kb.policies):
            continue
        used.add(name)
        variants.append(
            Variant(
                kind=name,
                kb=materialize(domain, kb.family, kb.scope, kb.policies[0].action, result, kb.lineage),
            )
        )
        if len(variants) >= count:
            break
    return variants


def fields_in_play(kb: KnowledgeBase) -> list[str]:
    return rule_fields(kb)
