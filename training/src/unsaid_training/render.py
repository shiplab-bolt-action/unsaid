"""形式規則・シナリオを自然文へ変換するレンダラー。

同じ形式規則から複数の文型を選べるようにしてある。1 つの文型だけを
使うと、モデルが文型を手がかりにラベルを当ててしまい（テンプレート
過学習）、実データで性能が出なくなるため。
"""

from __future__ import annotations

import random
from typing import Any

from .domain import DECISION_PHRASES, DomainSpec, FieldSpec
from .ground_truth import Verdict
from .schema import (
    AllOf,
    AnyOf,
    Atom,
    Decision,
    Label,
    NotCond,
    Op,
    Policy,
    PolicyRef,
    Scenario,
    Status,
    Vague,
)

# 数値属性の単位。シナリオ文（"購入から12日"）で使う。
INT_UNIT: dict[tuple[str, str], dict[str, str]] = {
    ("ec_return", "days_since_purchase"): {"ja": "日", "en": "days"},
    ("event_registration", "days_before_event"): {"ja": "日", "en": "days"},
    ("event_registration", "seats_remaining"): {"ja": "席", "en": "seats"},
    ("it_support", "attempts"): {"ja": "回", "en": "attempts"},
    ("facility_booking", "days_ahead"): {"ja": "日", "en": "days"},
    ("facility_booking", "expected_attendees"): {"ja": "人", "en": "people"},
    ("school_attendance", "absence_days"): {"ja": "日", "en": "days"},
    ("customer_support", "hours_since_ticket"): {"ja": "時間", "en": "hours"},
}

# bool 属性の値表現。シナリオ文で使う。
BOOL_VALUE_TEXT: dict[tuple[str, str], dict[str, str]] = {
    ("ec_return", "opened"): {
        "ja:true": "開封済み",
        "ja:false": "未開封",
        "en:true": "opened",
        "en:false": "unopened",
    },
    ("event_registration", "is_member"): {
        "ja:true": "会員登録済み",
        "ja:false": "未入会",
        "en:true": "a registered member",
        "en:false": "not a member",
    },
    ("it_support", "asset_owner"): {
        "ja:true": "会社支給",
        "ja:false": "私物",
        "en:true": "company-issued",
        "en:false": "personally owned",
    },
    ("it_support", "business_hours"): {
        "ja:true": "営業時間内",
        "ja:false": "営業時間外",
        "en:true": "within business hours",
        "en:false": "outside business hours",
    },
    ("facility_booking", "is_affiliated"): {
        "ja:true": "所属者",
        "ja:false": "所属外",
        "en:true": "affiliated",
        "en:false": "not affiliated",
    },
    ("facility_booking", "has_permit"): {
        "ja:true": "あり",
        "ja:false": "なし",
        "en:true": "held",
        "en:false": "not held",
    },
    ("school_attendance", "has_medical_note"): {
        "ja:true": "あり",
        "ja:false": "なし",
        "en:true": "present",
        "en:false": "absent",
    },
    ("customer_support", "is_repeat"): {
        "ja:true": "再問い合わせ",
        "ja:false": "初回",
        "en:true": "a repeat contact",
        "en:false": "a first contact",
    },
}

CONJ: dict[str, tuple[str, str]] = {"ja": ("かつ", "または"), "en": (" and ", " or ")}

# 曖昧表現。Vague.term にはこのキーを入れ、表示時に言語別の文へ展開する。
VAGUE_TERMS: dict[str, dict[str, str]] = {
    "special_circumstances": {"ja": "特別な事情がある", "en": "special circumstances apply"},
    "unavoidable": {"ja": "やむを得ない事情がある", "en": "unavoidable circumstances exist"},
    "reasonable_reason": {"ja": "合理的な理由がある", "en": "a reasonable justification exists"},
    "flexible": {
        "ja": "柔軟な対応が必要な事情がある",
        "en": "circumstances require flexible handling",
    },
}


def vague_text(key: str, lang: str) -> str:
    return VAGUE_TERMS.get(key, {}).get(lang, key)


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def value_text(domain: DomainSpec, field: FieldSpec, value: Any, lang: str) -> str:
    """属性値をシナリオ文中の表現に変換する。"""
    if field.type == "int":
        unit = INT_UNIT.get((domain.key, field.name), {}).get(lang, "")
        return f"{value}{unit}" if lang == "ja" else f"{value} {unit}".strip()
    if field.type == "bool":
        key = f"{lang}:{'true' if value else 'false'}"
        return BOOL_VALUE_TEXT.get((domain.key, field.name), {}).get(key, _fmt(value))
    assert field.value_labels is not None
    return field.value_labels[lang].get(str(value), str(value))


def atom_phrase(domain: DomainSpec, atom: Atom, lang: str) -> str:
    field = domain.field(atom.field)
    templates = field.phrases[lang]

    key = f"{atom.op.value}:{'true' if atom.value else 'false'}" if field.type == "bool" else atom.op.value

    template = templates.get(key) or templates.get("eq")
    if template is None:  # pragma: no cover - 設定漏れ時のみ
        return f"{field.label[lang]}={_fmt(atom.value)}"

    if atom.op in (Op.IN, Op.NOT_IN):
        assert isinstance(atom.value, list)
        joiner = "または" if lang == "ja" else " or "
        rendered = joiner.join(value_text(domain, field, v, lang) for v in atom.value)
        return template.format(value=rendered, value_label=rendered, label=field.label[lang])

    value_label = value_text(domain, field, atom.value, lang) if field.type == "enum" else _fmt(atom.value)

    return template.format(
        value=_fmt(atom.value),
        value_label=value_label,
        label=field.label[lang],
    )


def condition_phrase(domain: DomainSpec, cond: Any, lang: str) -> str:
    if isinstance(cond, Atom):
        return atom_phrase(domain, cond, lang)
    if isinstance(cond, Vague):
        text = vague_text(cond.term, lang)
        return f"「{text}」" if lang == "ja" else text
    if isinstance(cond, AllOf):
        joiner = CONJ[lang][0]
        return joiner.join(condition_phrase(domain, c, lang) for c in cond.conditions)
    if isinstance(cond, AnyOf):
        joiner = CONJ[lang][1]
        return joiner.join(condition_phrase(domain, c, lang) for c in cond.conditions)
    if isinstance(cond, NotCond):
        inner = condition_phrase(domain, cond.condition, lang)
        return f"{inner}ではない" if lang == "ja" else f"not ({inner})"
    raise TypeError(f"unknown condition: {type(cond)!r}")


def decision_phrase(domain: DomainSpec, action: str, decision: Decision, lang: str) -> str:
    noun = domain.action(action).noun[lang]
    return DECISION_PHRASES[lang][decision.value].format(noun=noun)


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def policy_text(domain: DomainSpec, policy: Policy, lang: str, rng: random.Random) -> str:
    """形式規則を自然文にする。文型はシードで選ぶ。"""
    cond = condition_phrase(domain, policy.conditions, lang)
    decision = decision_phrase(domain, policy.action, policy.decision, lang)

    if lang == "ja":
        patterns = [
            f"「{cond}」の場合、{decision}。",
            f"「{cond}」に該当する場合に限り、{decision}。",
            f"{decision}。条件は「{cond}」である。",
            f"{decision}。ただし「{cond}」の場合に限る。",
        ]
    else:
        patterns = [
            f"If {cond}, {decision}.",
            f"{_capitalize(decision)} when {cond}.",
            f"{_capitalize(decision)}. The condition is: {cond}.",
        ]
    body = rng.choice(patterns)

    if policy.exceptions:
        exc = "、".join(condition_phrase(domain, e, lang) for e in policy.exceptions)
        if lang == "ja":
            body += f"ただし、{exc}の場合は適用しない。"
        else:
            body += f" This does not apply if {exc}."

    # 優先順位は原文に現れる形にする。入力に現れない情報で判断させないため。
    if policy.priority > 100:
        body += "本規定は他の規定より優先する。" if lang == "ja" else " This rule takes precedence over other rules."

    return body


def scenario_text(domain: DomainSpec, scenario: Scenario, lang: str) -> str:
    """シナリオを状況説明の自然文にする。"""
    parts: list[str] = []
    for name, value in scenario.values.items():
        field = domain.field(name)
        rendered = value_text(domain, field, value, lang)
        parts.append(f"{field.label[lang]}は{rendered}" if lang == "ja" else f"{field.label[lang]}: {rendered}")

    noun = domain.action(scenario.scope).noun[lang]

    if lang == "ja":
        body = "、".join(parts) + "である。"
        for name in scenario.unknown:
            body += f"{domain.field(name).label[lang]}は不明である。"
        return body + f"この場合、{noun}はどうなるか。"
    body = "; ".join(parts) + "."
    for name in scenario.unknown:
        body += f" The {domain.field(name).label[lang]} is unknown."
    return body + f" What should happen with {noun}?"


def _labels(domain: DomainSpec, names: tuple[str, ...], lang: str) -> str:
    joiner = "、" if lang == "ja" else ", "
    return joiner.join(domain.field(n).label[lang] for n in names)


def build_label(domain: DomainSpec, verdict: Verdict, scenario: Scenario, lang: str) -> Label:
    """Verdict から、モデルの期待出力（Label）を組み立てる。

    ``domain`` は規則側のドメイン（属性名の表示に使う）。シナリオが別業務
    （OUT_OF_SCOPE）の場合は、アクション名だけシナリオ側のドメインで解決する。
    """
    from .domain import get_domain

    scenario_domain = get_domain(scenario.domain)
    noun = scenario_domain.action(scenario.scope).noun[lang]
    status = verdict.status

    if status is Status.RESOLVED or status is Status.OUT_OF_SCOPE:
        return Label(status=status, category=verdict.category, related_policies=list(verdict.related))

    if status is Status.MISSING and verdict.category == "missing_attribute":
        fields = _labels(domain, verdict.missing_fields, lang)
        if lang == "ja":
            return Label(
                status=status,
                category="missing_attribute",
                related_policies=list(verdict.related),
                missing_information=f"{fields}が不明な場合に{noun}をどう判断するか",
                clarification_question=f"{fields}が分からないケースでは、{noun}をどう判断すべきですか？",
            )
        return Label(
            status=status,
            category="missing_attribute",
            related_policies=list(verdict.related),
            missing_information=f"how to decide {noun} when the {fields} is unknown",
            clarification_question=f"When the {fields} is unknown, how should {noun} be decided?",
        )

    if status is Status.MISSING:
        if lang == "ja":
            return Label(
                status=status,
                category="undefined_case",
                related_policies=list(verdict.related),
                missing_information=f"この状況での{noun}の可否を定めた規則",
                clarification_question=f"この状況で{noun}を行ってよいかが規定されていません。どう判断すべきですか？",
            )
        return Label(
            status=status,
            category="undefined_case",
            related_policies=list(verdict.related),
            missing_information=f"a rule that covers {noun} in this situation",
            clarification_question=f"This situation is not covered by any rule. How should {noun} be decided?",
        )

    if status is Status.AMBIGUOUS:
        terms = "、".join(f"「{vague_text(t, 'ja')}」" for t in verdict.vague_terms)
        if lang == "ja":
            return Label(
                status=status,
                category="vague_criterion",
                related_policies=list(verdict.related),
                missing_information=f"{terms}の判断基準",
                clarification_question=f"{terms}に該当する条件を具体的に定義できますか？",
            )
        terms_en = ", ".join(f'"{vague_text(t, "en")}"' for t in verdict.vague_terms)
        return Label(
            status=status,
            category="vague_criterion",
            related_policies=list(verdict.related),
            missing_information=f"a concrete criterion for {terms_en}",
            clarification_question=f"Can you define exactly when {terms_en} applies?",
        )

    # CONFLICT
    ids = "、".join(verdict.related)
    if lang == "ja":
        return Label(
            status=status,
            category="conflicting_rules",
            related_policies=list(verdict.related),
            missing_information=f"{ids}のどちらを優先するか",
            clarification_question=f"{ids}が同じ優先順位で相反しています。どちらを優先しますか？",
        )
    return Label(
        status=status,
        category="conflicting_rules",
        related_policies=list(verdict.related),
        missing_information=f"which of {ids} takes precedence",
        clarification_question=f"{ids} conflict at the same priority. Which one takes precedence?",
    )


def policy_refs(policies: list[Policy], lang: str, structured: bool = False) -> list[PolicyRef]:
    refs: list[PolicyRef] = []
    for p in policies:
        ref = PolicyRef(id=p.id, text=p.text[lang])
        if structured:
            ref.structured = {
                "action": p.action,
                "conditions": p.conditions.model_dump(mode="json", exclude_none=True),
                "decision": p.decision.value,
                "exceptions": [e.model_dump(mode="json", exclude_none=True) for e in p.exceptions],
                "priority": p.priority,
                "scope": p.scope,
            }
        refs.append(ref)
    return refs
