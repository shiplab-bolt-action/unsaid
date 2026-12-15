#!/usr/bin/env python3
"""テストセットから層化サブセットを作る。

T4 で 4B モデルを全 2,502 行回すと 2 時間かかるので、
ベース・学習後・比較用ホステッドモデルを「同じ行」で測るための共通サブセットを切る。

層化の単位は (lang, status)。各行の選び方は id の sha256 順で決めるので、
実行環境・乱数実装に依存せず何度でも同じ行が出る。

    uv run python scripts/make_eval_subset.py --input data/test.full.jsonl --out data/test.sub600.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

# (lang, status) ごとの件数。ja/en で同じ分布になるよう揃えてある。
TARGET_PER_LANG = {
    "RESOLVED": 138,
    "MISSING": 89,
    "OUT_OF_SCOPE": 36,
    "CONFLICT": 21,
    "AMBIGUOUS": 16,
}
LANGS = ("ja", "en")


def pick_key(row_id: str) -> str:
    return hashlib.sha256(row_id.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("data/test.full.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/test.sub600.jsonl"))
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line]

    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        status = json.loads(row["response"])["status"]
        buckets[(row["lang"], status)].append(row)

    picked: list[dict] = []
    for lang in LANGS:
        for status, want in TARGET_PER_LANG.items():
            pool = sorted(buckets[(lang, status)], key=lambda r: pick_key(r["id"]))
            if len(pool) < want:
                print(f"層が足りません: {lang}/{status} は {len(pool)} 行しかありません")
                return 1
            picked.extend(pool[:want])

    # 元の並びを保って出力する（評価ログを突き合わせやすくするため）。
    order = {row["id"]: index for index, row in enumerate(rows)}
    picked.sort(key=lambda r: order[r["id"]])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for row in picked:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in picked:
        counts[(row["lang"], json.loads(row["response"])["status"])] += 1
    print(f"wrote {args.out} ({len(picked)} rows)")
    for key in sorted(counts):
        print(f"  {key[0]}/{key[1]:14s} {counts[key]:4d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
