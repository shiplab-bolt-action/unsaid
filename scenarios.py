from copy import deepcopy
from itertools import combinations, islice, product

from engine import Record, evaluate
from policy import identity


def leaves(c: Record):
    if "field" in c:
        yield c
    elif "not" in c:
        yield from leaves(c["not"])
    else:
        for x in c.get("any") or c.get("all") or []:
            yield from leaves(x)


def case(action: str, scope: str, facts: Record, method: str) -> Record:
    return {
        "id": "T-" + identity([action, scope, facts]),
        "action": action,
        "scope": scope,
        "facts": facts,
        "method": method,
    }


def generate(rules: list[Record], previous: list[Record]) -> list[Record]:
    cases = {x["id"]: x for x in previous if x["method"] != "source"}

    def add(c: Record):
        if len(cases) < 240:
            cases.setdefault(c["id"], c)

    for r in rules:
        if not r["action"]:
            c = case("", r["id"], {}, "source")
            add(c)
    groups = sorted({(r["action"], r["scope"]) for r in rules if r["action"]})
    for a, s in groups:
        domain: dict[str, list] = {}
        for r in rules:
            if r["action"] != a or r["scope"] != s:
                continue
            for leaf in leaves(r["conditions"]):
                domain.setdefault(leaf["field"], [])
            for leaf in list(leaves(r["conditions"])) + list(leaves(r["exceptions"])):
                k, v = leaf["field"], leaf["value"]
                options = (
                    [True, None]
                    if leaf["op"] == "exists"
                    else [v, not v]
                    if type(v) == bool
                    else [v, v - 1, v + 1]
                    if type(v) == int
                    else [v, "OTHER"]
                )
                for x in options:
                    if x not in domain.setdefault(k, []):
                        domain[k].append(x)
        if len(domain) > 32:
            raise ValueError("規則の項目は業務ごとに32個までです")
        base = {k: v[0] for k, v in domain.items()}

        def emit(f: Record, m: str, a=a, s=s):
            add(case(a, s, {k: v for k, v in f.items() if v is not None}, m))

        emit(base, "partition")
        for k, values in domain.items():
            for x in values:
                if len(cases) >= 240:
                    break
                emit({**base, k: x}, "boundary" if type(x) == int else "partition")
        add(case(a, "__outside__", base, "scope"))
        for u, v in islice(combinations(domain, 2), 100):
            for x, y in islice(product(domain[u], domain[v]), 64):
                if len(cases) >= 240:
                    break
                emit({**base, u: x, v: y}, "pair")
        for vs in islice(product(*domain.values()), 80):
            emit(dict(zip(domain, vs)), "combination")
    return list(cases.values())


def run(rules: list[Record], previous: list[Record]) -> list[Record]:
    old = {x["id"]: x for x in previous}
    rows = []
    for c in generate(rules, previous):
        prev = old.get(c["id"], {})
        result = evaluate(rules, c["action"], c["facts"], c["scope"])
        if c["method"] == "source":
            source = next(r for r in rules if r["id"] == c["scope"])
            result = {
                "status": "UNPARSED"
                if source["parse_status"] == "unparsed"
                else "AMBIGUOUS",
                "decision": None,
                "evidence": [c["scope"]],
                "trace": {},
            }
        before = prev.get("decision") or prev.get("status")
        after = result["decision"] or result["status"]
        expected = prev.get("expected") or prev.get("decision")
        rows.append(
            {
                **c,
                **result,
                "before": before,
                "expected": expected,
                "changed": bool(before and before != after),
                "regression": bool(expected and expected != after),
            }
        )
    return rows


def mutation(rules: list[Record], rows: list[Record]) -> Record:
    def signature(rs: list[Record]):
        for c in rows:
            d = evaluate(rs, c["action"], c["facts"], c["scope"])
            yield d["status"], d["decision"]

    base = list(signature(rules))

    def variants():
        for i, r in enumerate(rules):
            if not r["action"]:
                continue
            yield rules[:i] + rules[i + 1 :]
            if r["exceptions"] != {"any": []}:
                yield [*rules[:i], {**r, "exceptions": {"any": []}}, *rules[i + 1 :]]
            yield [
                *rules[:i],
                {**r, "conditions": {"not": r["conditions"]}},
                *rules[i + 1 :],
            ]
            copy = deepcopy(r)
            for leaf in leaves(copy["conditions"]):
                if type(leaf["value"]) == int:
                    leaf["value"] += 1
                    yield [*rules[:i], copy, *rules[i + 1 :]]
                    leaf["value"] -= 1

    results = [list(signature(v)) != base for v in islice(variants(), 60)]
    return {"detected": sum(results), "total": len(results)}
