import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from engine import atom, evaluate, rule
from inference import validate
from procedures import procedures

ROOT = Path("training/data")
FAMILIES = [
    ("返品", "returns", "購入後の日数", "days since purchase", "<="),
    ("参加申込", "registration", "年齢", "age", ">="),
    ("購入承認", "purchases", "合計金額", "total cost", "<"),
    ("在庫補充", "restocking", "残数", "units remaining", ">"),
    ("施設予約", "booking", "利用人数", "group size", "<="),
    ("研修修了", "graduation", "出席時間", "hours attended", ">="),
    ("IT対応", "IT support", "待機時間", "minutes waiting", ">"),
    ("返金", "refund", "請求額", "amount requested", "<"),
]


def dump(x: object) -> str:
    return json.dumps(x, ensure_ascii=False, sort_keys=True)


def generate(split: str, n: int, rng: random.Random, seen: set) -> dict:
    ids = {"train": [0, 1, 2, 3], "validation": [4, 5], "test": [6, 7]}[split]
    counts: Counter = Counter()
    with (ROOT / f"{split}.csv").open("w", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(["instruction", "response"])
        if split == "train" and n >= 1000:
            for text, response in procedures():
                assert text not in seen
                seen.add(text)
                writer.writerow([text, response])
                counts[json.loads(response)["status"]] += 1
        while counts.total() < n:
            i = rng.choice(ids)
            ja = rng.choice([True, False])
            a, b, x, y, op = FAMILIES[i]
            action, field = (a, x) if ja else (b, y)
            t = rng.randint(2, [90, 75, 50000, 500, 200, 200, 240, 10000][i])
            value = t + rng.choice([-2, -1, 0, 1, 2])
            scope = rng.choice(["A", "B", "C"])
            mode = rng.randrange(5)
            alt = rng.choice(["A", "B", "C"])
            decision = rng.choice(["allow", "deny", "escalate"])
            rules = [rule("R1", action, atom(field, op, t), decision, 0, scope)]
            if mode == 1:
                rules[0]["exceptions"] = atom(field, "=", t)
            if mode >= 2:
                rules.append(
                    rule(
                        "R2",
                        action,
                        atom(
                            field,
                            rng.choice(["<", ">=", "<=", ">"]),
                            t + rng.randint(-2, 2),
                        ),
                        rng.choice(["allow", "deny"]),
                        int(mode == 3),
                        scope,
                    )
                )
            requested = alt if mode == 4 else scope
            key = (i, t, value, scope, requested, mode, decision)
            if key in seen:
                continue
            seen.add(key)
            result = evaluate(rules, action, {field: value}, requested)
            lines = {}
            check = []
            for r in rules:
                c = r["conditions"]
                term = (
                    {"<=": "以下", ">=": "以上", "<": "未満", ">": "超"}[c["op"]]
                    if ja
                    else {
                        "<=": "at most",
                        ">=": "at least",
                        "<": "below",
                        ">": "above",
                    }[c["op"]]
                )
                word = (
                    {"allow": "許可", "deny": "禁止", "escalate": "上長に確認"}[
                        r["decision"]
                    ]
                    if ja
                    else r["decision"]
                )
                exc = "（境界値を除く）" if ja else " except at the threshold"
                phrase = (
                    f"{field}が{c['value']}{term}なら{word}"
                    if ja
                    else f"If {field} is {term} {c['value']}, {word}"
                )
                if rng.randrange(2):
                    phrase = (
                        f"{word}の条件は{field}{c['value']}{term}"
                        if ja
                        else f"{word} when {field} is {term} {c['value']}"
                    )
                if split == "validation":
                    phrase = (
                        f"{field}が{c['value']}{term}の場合に限り{word}"
                        if ja
                        else f"Apply {word} for {field} {term} {c['value']}"
                    )
                elif split == "test":
                    phrase = (
                        f"処理方針は{word}。対象は{field}{c['value']}{term}"
                        if ja
                        else f"Outcome: {word}. Applicable to {field} {term} {c['value']}"
                    )
                    if i == 7:
                        phrase = (
                            f"{field}が{c['value']}{term}に該当する案件：{word}"
                            if ja
                            else f"For claims with {field} {term} {c['value']}, use {word}"
                        )
                line = (
                    f"[{scope} / P{r['priority']}] "
                    + phrase
                    + (exc if "field" in r["exceptions"] else "")
                )
                lines[r["id"]] = line
                num = int(re.findall(r"\d+", line)[1])
                terms = {
                    "以下": "<=",
                    "以上": ">=",
                    "未満": "<",
                    "超": ">",
                    "at most": "<=",
                    "at least": ">=",
                    "below": "<",
                    "above": ">",
                }
                verbs = {
                    "許可": "allow",
                    "禁止": "deny",
                    "上長に確認": "escalate",
                    "allow": "allow",
                    "deny": "deny",
                    "escalate": "escalate",
                }
                assert [v for k, v in terms.items() if k in line] == [c["op"]]
                assert [v for k, v in verbs.items() if k in line] == [r["decision"]]
                assert (
                    num == c["value"]
                    and field in line
                    and line.startswith(f"[{scope} / P{r['priority']}]")
                )
                assert (exc in line) == ("field" in r["exceptions"])
                if (
                    requested == scope
                    and eval_comparison(value, c["op"], num)
                    and not (exc in line and value == num)
                ):
                    check.append(r)
            best = [
                r for r in check if r["priority"] == max(z["priority"] for z in check)
            ]
            expected = (
                "OUT_OF_SCOPE"
                if requested != scope
                else "MISSING"
                if not best
                else "CONFLICT"
                if len({z["decision"] for z in best}) > 1
                else "RESOLVED"
            )
            assert result["status"] == expected
            q = ""
            if expected == "MISSING":
                q = (
                    f"{field}が{value}の場合、{action}をどう扱いますか？"
                    if ja
                    else f"What applies to {action} at {field} = {value}?"
                )
            if expected == "CONFLICT":
                q = "どの規則を優先しますか？" if ja else "Which rule takes precedence?"
            prompt = {
                "action": action,
                "policies": lines,
                "scope": requested,
                "facts": {field: value},
            }
            answer = {
                "status": expected,
                "category": {"CONFLICT": "priority", "MISSING": "coverage"}.get(
                    expected, ""
                ),
                "related_policies": result["evidence"],
                "missing_information": (field + "=" + str(value)) if q else "",
                "clarification_question": q,
            }
            validate(answer, lines)
            assert result["evidence"] == [z["id"] for z in best]
            fingerprint = dump(prompt)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            writer.writerow([fingerprint, dump(answer)])
            counts[expected] += 1
    return dict(counts)


def eval_comparison(v: int, op: str, t: int) -> bool:
    return {"<": v < t, ">": v > t, "<=": v <= t, ">=": v >= t}[op]


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
    seen: set = set()
    stats = {
        k: generate(k, n, random.Random(f"{seed}/{k}"), seen)
        for k, n in zip(["train", "validation", "test"], [5000, 500, 500])
    }
    fingerprints: set[str] = set()
    metadata = {}
    for split, counts in stats.items():
        path = ROOT / f"{split}.csv"
        languages: Counter = Counter()
        labels: Counter = Counter()
        with path.open() as stream:
            for row in csv.DictReader(stream):
                prompt = json.loads(row["instruction"])
                answer = validate(json.loads(row["response"]), prompt["policies"])
                languages["en" if prompt["action"].isascii() else "ja"] += 1
                labels[answer["status"]] += 1
                fingerprint = dump(prompt)
                if fingerprint in fingerprints:
                    raise ValueError("Duplicate input")
                fingerprints.add(fingerprint)
        if labels != counts:
            raise ValueError("Label mismatch")
        metadata[split] = {
            "languages": dict(languages),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    report = dump(
        {
            "seed": seed,
            "splits": stats,
            "unique_inputs": len(fingerprints),
            "files": metadata,
        }
    )
    print(report)
    (ROOT / "manifest.json").write_text(report)
