import hashlib
import json
import re

from engine import Record, atom, rule


def identity(x: object) -> str:
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:12]


def expression(s: str) -> Record:
    s = s.strip()
    if s == "*":
        return {"all": []}
    for delim, key in [(" | ", "any"), (" & ", "all")]:
        if delim in s:
            return {key: [expression(t) for t in s.split(delim)]}
    if s.startswith("!"):
        return {"not": expression(s[1:])}
    if re.fullmatch(r"\w+\?", s):
        return atom(s[:-1], "exists", True)
    m = re.fullmatch(r"(\w+)\s*(<=|>=|!=|=|<|>)\s*(-?\w+)", s)
    if not m:
        raise ValueError()
    field, op, raw = m.groups()
    value = {"true": True, "false": False}.get(
        raw, int(raw) if re.fullmatch("-?[0-9]+", raw) else raw
    )
    if op not in ("=", "!=") and type(value) != int:
        raise ValueError()
    return atom(field, op, value)


def parse_line(line: str) -> Record:
    s = line.strip().removeprefix("- ").rstrip("。.")
    if " || " in s:
        _, s = s.rsplit(" || ", 1)
    # Restricted patterns keep unsupported qualifiers in the review queue.
    match = re.fullmatch(
        r"購入後(\d+)日(以内|以下|を超えた|を過ぎた)(?:の場合|場合|の商品|商品)?(?:は|なら)?[、 ]*返品を(認める|認めない|禁止する|許可する)",
        s,
    )
    if match:
        comparison = "<=" if match[2] in ("以内", "以下") else ">"
        decision = "allow" if match[3] in ("認める", "許可する") else "deny"
        s = f"返品: 経過日数{comparison}{match[1]} => {decision}"
    match = re.fullmatch(
        r"(未開封|開封済み)(?:の)?商品(?:は|なら)[、 ]*返品を(認める|認めない|禁止する|許可する)",
        s,
    )
    if match:
        decision = "allow" if match[2] in ("認める", "許可する") else "deny"
        opened = "true" if match[1] == "開封済み" else "false"
        s = f"返品: 開封済={opened} => {decision}"
    match = re.fullmatch(
        r"(Allow|Deny|Escalate|Approve) (\w+) if (\w+) is (at least|at most|above|below|equal to) (\w+)",
        s,
        re.IGNORECASE,
    )
    if match:
        op = {
            "at least": ">=",
            "at most": "<=",
            "above": ">",
            "below": "<",
            "equal to": "=",
        }[match[4].lower()]
        s = f"{match[2]}: {match[3]}{op}{match[5]} => {match[1].lower()}"
    m = re.fullmatch(r"購入後(\d+)日以内の未開封商品に限り返品を認める", s)
    if m:
        s = f"返品: 経過日数<={m[1]} & 開封済=false => allow"
    m = re.fullmatch(
        r"(\w+)(?:@(\w+))?[:：]\s*(.+?)\s*=>\s*(allow|deny|approve|escalate|review)(?: P(\d+))?",
        s,
    )
    if m:
        action, scope, cond, d, p = m.groups()
        main, _, exc = cond.partition(" except ")
        r = rule(
            "",
            action,
            expression(main),
            None if d == "review" else d,
            int(p or 0),
            scope or "default",
        )
        if exc:
            r["exceptions"] = expression(exc)
        return r
    m = re.fullmatch(
        r"(.+?)(?:が|は)(\d+)(日|時間|円|人)?(以内|以下|以上|未満|超)(?:の場合|なら|であれば|は)?[、, ]*(\w+?)を(認める|許可する|禁止する|認めない|上長に確認する)",
        s,
    )
    if (
        m
        and re.fullmatch(r"\w{1,18}", m[1])
        and not re.search("かつ|または|原則|通常|ただし|を|が|は|[0-9]", m[1])
    ):
        return rule(
            "",
            m[5],
            atom(
                m[1] + (m[3] or ""),
                {"以内": "<=", "以下": "<=", "以上": ">=", "未満": "<", "超": ">"}[
                    m[4]
                ],
                int(m[2]),
            ),
            {
                "認める": "allow",
                "許可する": "allow",
                "禁止する": "deny",
                "認めない": "deny",
                "上長に確認する": "escalate",
            }[m[6]],
        )
    raise ValueError()


def parse(name: str, body: str, version: int) -> list[Record]:
    rules = []
    for i, line in enumerate(body.splitlines(), 1):
        if not line.strip() or line.strip().startswith("# "):
            continue
        try:
            r = parse_line(line)
        except (ValueError, RecursionError):
            r = rule("", "", {"all": []}, None)
        r.update(
            id="R-" + identity([name, i, line])[:9],
            source={"document": name, "line": i, "text": line},
            version=version,
            review="approved" if r["decision"] else "pending",
            parse_status="parsed"
            if r["action"]
            else "ambiguous"
            if re.search(
                "必要に応じ|柔軟|速やか|原則|適宜|通常|高額|reasonable|usually", line
            )
            else "unparsed",
        )
        rules.append(r)
    return rules
