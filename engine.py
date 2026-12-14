import operator
from typing import Any

Record = dict[str, Any]
OPS = {
    "<=": operator.le,
    ">=": operator.ge,
    "=": operator.eq,
    "<": operator.lt,
    ">": operator.gt,
    "!=": operator.ne,
}
STATUSES = ["RESOLVED", "MISSING", "CONFLICT", "AMBIGUOUS", "OUT_OF_SCOPE"]


def test(c: Record, f: Record) -> bool | None:
    if "not" in c:
        v = test(c["not"], f)
        return None if v is None else not v
    for key in ("all", "any"):
        if key in c:
            values = [test(x, f) for x in c[key]]
            decisive = key == "any"
            return (
                decisive
                if decisive in values
                else None
                if None in values
                else not decisive
            )
    k = c["field"]
    if c["op"] == "exists":
        return k in f
    if k not in f or type(f[k]) is not type(c["value"]):
        return None
    return OPS[c["op"]](f[k], c["value"])


def evaluate(
    rules: list[Record], action: str, f: Record, scope: str = "default"
) -> Record:
    pool = [r for r in rules if r["action"] == action and r["scope"] in (scope, "*")]
    hits = []
    trace = {}
    for r in pool:
        matched = test({"all": [r["conditions"], {"not": r["exceptions"]}]}, f)
        trace[r["id"]] = matched
        if matched is not False:
            hits.append(r)
    priority = max((x["priority"] for x in hits), default=None)
    top = [r for r in hits if r["priority"] == priority]
    decisions = {r["decision"] for r in top if trace[r["id"]] is True and r["decision"]}
    status = "RESOLVED"
    if not pool:
        status = "OUT_OF_SCOPE"
    elif len(decisions) > 1:
        status = "CONFLICT"
    elif any(not r["decision"] for r in top):
        status = "AMBIGUOUS"
    elif not decisions or any(r["decision"] not in decisions for r in top):
        status = "MISSING"
    return {
        "status": status,
        "decision": next(iter(decisions)) if status == "RESOLVED" else None,
        "evidence": [r["id"] for r in top],
        "trace": trace,
    }


def rule(
    i: str, a: str, c: Record, d: str | None, p: int = 0, s: str = "default"
) -> Record:
    return {
        "id": i,
        "action": a,
        "conditions": c,
        "decision": d,
        "priority": p,
        "scope": s,
        "exceptions": {"any": []},
    }


def atom(field: str, op: str, value: Any) -> Record:
    return {"field": field, "op": op, "value": value}
