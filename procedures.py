"""Training-only procedure families. Cross a limit with an unavailable prerequisite."""

import json
from itertools import product

from engine import atom, evaluate, rule
from inference import validate

DOMAINS = [
    (
        "返品受付",
        "return intake",
        "購入後日数",
        "days elapsed",
        "レシートを提示できる",
        "receipt available",
    ),
    (
        "入場受付",
        "entry",
        "予約後日数",
        "days since booking",
        "チケットを提示できる",
        "ticket available",
    ),
    (
        "経費申請",
        "expense claim",
        "申請経過日数",
        "filing age in days",
        "証憑がある",
        "proof available",
    ),
    (
        "商品出荷",
        "dispatch",
        "保管日数",
        "days in storage",
        "配送先を確認できる",
        "address verified",
    ),
]


def procedures():
    for domain, limit, delta, available, mode in product(
        DOMAINS, [3, 7, 14, 30, 60], [-1, 0, 1], [True, False], range(4)
    ):
        ja = (limit + delta + int(available) + mode + DOMAINS.index(domain)) % 2 == 0
        action, field, flag = domain[::2] if ja else domain[1::2]
        facts = {field: limit + delta, flag: available}
        threshold = atom(field, "<=", limit)
        rules = [
            rule("R1", action, {"all": [threshold, atom(flag, "=", True)]}, "allow")
        ]
        policies = {
            "R1": f"{field}が{limit}日以下で、{flag}場合は許可する。"
            if ja
            else f"Allow when {field} is at most {limit} and {flag} is true."
        }
        if mode:
            rules.append(
                rule(
                    "R2",
                    action,
                    {"all": [threshold, atom(flag, "=", False)]},
                    "escalate",
                )
            )
            policies["R2"] = (
                f"{field}が{limit}日以下でも「{flag}」を満たさなければ責任者に相談する。"
                if ja
                else f"Within the {limit}-day limit, refer to a supervisor if the requirement '{flag}' fails."
            )
        if mode >= 2:
            rules.append(
                rule("R3", action, atom(flag, "=", False), "deny", int(mode == 3))
            )
            policies["R3"] = (
                f"「{flag}」が成立しない場合は禁止。"
                if ja
                else f"Deny if '{flag}' is false."
            ) + (" P1" if mode == 3 else "")
        result = evaluate(rules, action, facts)
        conflict = not available and mode == 2 and delta <= 0
        missing = delta > 0 and (available or mode < 2) or not available and mode == 0
        status = "CONFLICT" if conflict else "MISSING" if missing else "RESOLVED"
        assert (
            result["status"] == status
            and str(limit) in policies["R1"]
            and flag in policies["R1"]
        )
        question = ""
        if conflict:
            question = (
                "禁止と責任者への相談のどちらを優先しますか？"
                if ja
                else "Does denial override referral to a supervisor?"
            )
        elif missing and delta > 0:
            question = (
                f"{limit}日を過ぎた場合、{action}を認めますか？"
                if ja
                else f"Can {action} proceed beyond {limit} days?"
            )
        elif missing:
            question = (
                f"「{flag}」を満たせない場合、代替手続きを認めますか？"
                if ja
                else f"What alternative is allowed when '{flag}' fails?"
            )
        prompt = {
            "action": action,
            "facts": facts,
            "scope": "default",
            "policies": policies,
        }
        answer = validate(
            {
                "status": status,
                "category": "priority"
                if conflict
                else "deadline"
                if missing and delta > 0
                else "fallback_procedure"
                if missing
                else "",
                "related_policies": result["evidence"],
                "missing_information": (field if delta > 0 else flag)
                if question
                else "",
                "clarification_question": question,
            },
            policies,
        )
        yield [
            json.dumps(x, ensure_ascii=False, sort_keys=True) for x in (prompt, answer)
        ]
