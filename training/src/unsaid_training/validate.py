"""Dataset Validator。

生成したデータセットが「学習に使える品質か」を機械的に検査する。

* スキーマ妥当性（Pydantic で再検証）
* 完全重複
* 近似重複（MinHash + LSH。O(n^2) を避ける）
* ラベル分布
* 学習/評価のリーク（知識ベース系統単位で分割されているか）
* 自然文化による意味の変化（しきい値・属性値が文中に残っているか）
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .domain import get_domain
from .prompts import build_completion, build_prompt
from .schema import Sample, Status

_WS = re.compile(r"\s+")
_SIG_SIZE = 16


def _shingles(text: str, k: int = 5) -> set[int]:
    compact = _WS.sub("", text)
    return {
        int.from_bytes(hashlib.blake2b(compact[i : i + k].encode(), digest_size=8).digest(), "big")
        for i in range(max(0, len(compact) - k + 1))
    }


def _signature(shingles: set[int]) -> tuple[int, ...]:
    """bottom-k シグネチャ。全ペア比較を避けるための候補生成に使う。"""
    return tuple(sorted(shingles)[:_SIG_SIZE])


def _jaccard(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def find_near_duplicates(
    texts: list[tuple[str, str]], threshold: float = 0.9, max_df_ratio: float = 0.2
) -> list[tuple[str, str, float]]:
    """近似重複ペアを返す。

    texts は (id, 比較対象テキスト)。テンプレート由来の共通表現で
    候補が爆発しないよう、多くの文書に現れる shingle は捨ててから
    bottom-k シグネチャで候補を作る。
    """
    shingle_sets = {tid: _shingles(text) for tid, text in texts}
    if len(shingle_sets) < 2:
        return []

    df: Counter[int] = Counter()
    for shingles in shingle_sets.values():
        df.update(shingles)
    limit = max(5, int(len(shingle_sets) * max_df_ratio))
    filtered = {tid: {h for h in shingles if df[h] <= limit} for tid, shingles in shingle_sets.items()}

    buckets: dict[int, list[str]] = defaultdict(list)
    for tid, shingles in filtered.items():
        for value in _signature(shingles):
            buckets[value].append(tid)

    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str, float]] = []
    for members in buckets.values():
        if len(members) < 2 or len(members) > 200:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = sorted((members[i], members[j]))
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                score = _jaccard(filtered[a], filtered[b])
                if score >= threshold:
                    out.append((a, b, round(score, 4)))
    return out


def _walk_atoms(cond: dict[str, Any]) -> Iterable[dict[str, Any]]:
    kind = cond.get("kind")
    if kind == "atom":
        yield cond
    elif kind in ("all", "any"):
        for c in cond.get("conditions", []):
            yield from _walk_atoms(c)
    elif kind == "not":
        yield from _walk_atoms(cond["condition"])


def fidelity_issues(sample: Sample) -> list[str]:
    """自然文化でしきい値・属性値が失われていないかを確認する。"""
    issues: list[str] = []
    texts = sample.input.policies

    for policy in sample.meta["policies"]:
        body = texts.get(policy["id"], "")
        for atom in _walk_atoms(policy["conditions"]):
            value = atom.get("value")
            if isinstance(value, int) and not isinstance(value, bool) and str(value) not in body:
                issues.append(f"policy {policy['id']}: threshold {value} missing from text")

    scenario = sample.meta["scenario"]
    scenario_domain = get_domain(scenario["domain"])
    for name in sample.input.facts:
        try:
            scenario_domain.field(name)
        except KeyError:
            issues.append(f"fact {name}: unknown field for domain {scenario_domain.key}")

    return issues


def validate(samples: list[Sample], *, near_dup_limit: int = 50) -> dict[str, Any]:
    by_split: dict[str, Counter[str]] = defaultdict(Counter)
    by_lang: Counter[str] = Counter()
    by_mutation: Counter[str] = Counter()
    by_origin: Counter[str] = Counter()

    for s in samples:
        by_split[s.split][s.output.status.value] += 1
        by_lang[s.lang] += 1
        by_mutation[s.meta.get("mutation", "?")] += 1
        by_origin[s.meta.get("origin", "?")] += 1

    # 完全重複（prompt + completion）
    seen: dict[str, str] = {}
    exact: list[tuple[str, str]] = []
    for s in samples:
        key = build_prompt(s.input) + "\x00" + build_completion(s.output)
        digest = hashlib.sha256(key.encode()).hexdigest()
        if digest in seen:
            exact.append((seen[digest], s.id))
        else:
            seen[digest] = s.id

    # 近似重複（入力が同じなら、期待出力も同じになるはず）
    near = find_near_duplicates(
        [(s.id, json.dumps(s.input.model_dump(mode="json"), ensure_ascii=False)) for s in samples]
    )

    # リーク: 同一テンプレート系統が複数 split に現れていないか
    lineage_splits: dict[str, set[str]] = defaultdict(set)
    family_splits: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        lineage_splits[s.meta.get("lineage", "?")].add(s.split)
        family_splits[s.family].add(s.split)
    leaks = {f: sorted(v) for f, v in lineage_splits.items() if len(v) > 1}
    family_leaks = {f: sorted(v) for f, v in family_splits.items() if len(v) > 1}

    split_of = {s.id: s.split for s in samples}
    cross_split_near = [p for p in near if split_of[p[0]] != split_of[p[1]]]

    # 自然文の忠実性
    violations: list[str] = []
    for s in samples:
        violations.extend(f"{s.id}: {msg}" for msg in fidelity_issues(s))

    # 出力のスキーマ整合性（round-trip）
    invalid: list[str] = []
    for s in samples:
        try:
            from .schema import ModelOutput

            ModelOutput.model_validate_json(build_completion(s.output))
        except Exception as exc:  # pragma: no cover - 生成バグ時のみ
            invalid.append(f"{s.id}: {exc}")

    return {
        "total": len(samples),
        "by_split": {k: dict(v) for k, v in by_split.items()},
        "by_lang": dict(by_lang),
        "by_mutation": dict(by_mutation),
        "by_origin": dict(by_origin),
        "exact_duplicates": {"count": len(exact), "sample": exact[:10]},
        "near_duplicates": {
            "count": len(near),
            "cross_split_count": len(cross_split_near),
            "sample": near[:near_dup_limit],
            "cross_split_sample": cross_split_near[:near_dup_limit],
        },
        "lineage_leaks": {"count": len(leaks), "sample": dict(list(leaks.items())[:10])},
        "family_leaks": {
            "count": len(family_leaks),
            "sample": dict(list(family_leaks.items())[:10]),
        },
        "render_fidelity": {"violations": len(violations), "sample": violations[:10]},
        "schema_invalid": {"count": len(invalid), "sample": invalid[:10]},
        "label_balance": {
            split: {status: round(count / max(1, sum(counter.values())), 4) for status, count in counter.items()}
            for split, counter in by_split.items()
        },
        "missing_statuses": [
            status.value for status in Status if not any(status.value in counter for counter in by_split.values())
        ],
    }


_REQUIRED_REPORT_KEYS = (
    "total",
    "by_split",
    "by_lang",
    "by_mutation",
    "by_origin",
    "exact_duplicates",
    "near_duplicates",
    "lineage_leaks",
    "family_leaks",
    "render_fidelity",
    "schema_invalid",
    "label_balance",
    "missing_statuses",
)


def dataset_digest(manifest: dict[str, Any]) -> str:
    """manifest の split ごとの sha256 から、データセット全体の照合用ハッシュを作る。"""
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("manifest.files is missing")
    digests: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        info = files.get(split)
        digest = info.get("sha256") if isinstance(info, dict) else None
        if not isinstance(digest, str) or not digest:
            raise ValueError(f"manifest.files.{split}.sha256 is missing")
        digests[split] = digest
    payload = json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def fatal_issues(report: dict[str, Any]) -> list[str]:
    """データセットを学習・評価に使ってはいけない致命的な問題を列挙する。"""
    if not isinstance(report, dict):
        return ["validation report is not an object"]
    issues: list[str] = []
    missing = [key for key in _REQUIRED_REPORT_KEYS if key not in report]
    if missing:
        issues.append("missing report fields: " + ", ".join(missing))

    total = report.get("total")
    if not isinstance(total, int) or isinstance(total, bool) or total <= 0:
        issues.append("total samples must be a positive integer")
    by_split = report.get("by_split")
    if not isinstance(by_split, dict) or not by_split:
        issues.append("by_split is missing or empty")
    elif isinstance(total, int) and not isinstance(total, bool):
        counted = 0
        for counts in by_split.values():
            if isinstance(counts, dict):
                counted += sum(v for v in counts.values() if isinstance(v, int) and not isinstance(v, bool))
        if counted != total:
            issues.append(f"by_split counts ({counted}) do not match total ({total})")

    def _count(key: str, field: str = "count") -> int | None:
        section = report.get(key)
        if not isinstance(section, dict):
            return None
        value = section.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            return None
        return value

    checks = (
        ("exact_duplicates", "count", "exact duplicates"),
        ("near_duplicates", "cross_split_count", "cross-split near duplicates"),
        ("lineage_leaks", "count", "lineage leaks"),
        ("family_leaks", "count", "family leaks"),
        ("render_fidelity", "violations", "render fidelity violations"),
        ("schema_invalid", "count", "schema invalid rows"),
    )
    for key, field_name, label in checks:
        count = _count(key, field_name)
        if count is None:
            issues.append(f"{key}.{field_name} is missing or invalid")
        elif count > 0:
            issues.append(f"{label}: {count}")
    if "near_duplicates" in report and _count("near_duplicates", "count") is None:
        issues.append("near_duplicates.count is missing or invalid")
    missing_statuses = report.get("missing_statuses")
    if not isinstance(missing_statuses, list):
        issues.append("missing_statuses is missing or invalid")
    elif missing_statuses:
        issues.append(f"missing statuses: {', '.join(str(x) for x in missing_statuses)}")
    return issues


def write_report(report: dict[str, Any], path: Path) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
