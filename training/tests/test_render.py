"""自然文化で比較演算子の意味が保たれることのテスト。"""

from __future__ import annotations

from unsaid_training.domain import DOMAIN_KEYS, get_domain
from unsaid_training.render import atom_phrase
from unsaid_training.schema import Atom, Op


def test_all_numeric_operators_have_distinct_phrases() -> None:
    for key in DOMAIN_KEYS:
        domain = get_domain(key)
        for field in domain.fields:
            if field.type != "int":
                continue
            for lang in ("ja", "en"):
                phrases = [
                    atom_phrase(domain, Atom(field=field.name, op=op, value=5), lang)
                    for op in (Op.LTE, Op.LT, Op.GTE, Op.GT)
                ]
                assert len(set(phrases)) == 4, (key, field.name, lang, phrases)
                for phrase in phrases:
                    assert "5" in phrase
                    assert "=" not in phrase


def test_operator_fallback_preserves_symbolic_meaning() -> None:
    domain = get_domain("ec_return")
    field = domain.field("payment_method")
    ja = atom_phrase(
        domain,
        Atom(field=field.name, op=Op.IN, value=["credit_card", "bank_transfer"]),
        "ja",
    )
    assert "∈" in ja and "クレジットカード" in ja and "銀行振込" in ja
    en = atom_phrase(
        domain,
        Atom(field=field.name, op=Op.NOT_IN, value=["credit_card", "bank_transfer"]),
        "en",
    )
    assert "∉" in en and "credit card" in en
    assert "=" not in ja and "=" not in en


def test_attempts_lte_is_not_rendered_as_equality() -> None:
    domain = get_domain("it_support")
    ja = atom_phrase(domain, Atom(field="attempts", op=Op.LTE, value=2), "ja")
    en = atom_phrase(domain, Atom(field="attempts", op=Op.LTE, value=2), "en")
    assert "以下" in ja
    assert "at most" in en
