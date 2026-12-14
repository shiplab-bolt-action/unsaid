#!/usr/bin/env python3
"""学習データセットを生成する。

    uv run python scripts/build_dataset.py --families 300

出力:
    data/train.jsonl          prompt / completion（Adaption に投入）
    data/validation.jsonl
    data/test.jsonl
    data/*.full.jsonl         評価用の全情報つき
    data/manifest.json        生成条件と件数
    data/validation_report.json
    data/sample.jsonl         目視確認用
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unsaid_training.build import BuildConfig, build_samples
from unsaid_training.export import to_full_row, write_jsonl, write_split_files
from unsaid_training.schema import Sample
from unsaid_training.validate import validate, write_report


def _balance(samples: list[Sample], max_per_class: int, seed: int) -> list[Sample]:
    if max_per_class <= 0:
        return samples
    rng = random.Random(f"{seed}:balance")
    buckets: dict[tuple[str, str], list[Sample]] = {}
    for s in samples:
        buckets.setdefault((s.split, s.output.status.value), []).append(s)
    out: list[Sample] = []
    for (split, _), items in buckets.items():
        if split != "train" or len(items) <= max_per_class:
            out.extend(items)
        else:
            out.extend(rng.sample(items, max_per_class))
    out.sort(key=lambda s: s.id)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--families", type=int, default=300, help="知識ベース（架空マニュアル）の数")
    ap.add_argument("--scenarios-per-kb", type=int, default=8)
    ap.add_argument("--mutations", type=int, default=3, help="1 知識ベースあたりの変異数")
    ap.add_argument("--structured", action="store_true", help="入力に構造化条件を含める")
    ap.add_argument("--max-per-class", type=int, default=0, help="train のクラス上限（0 で無効）")
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    cfg = BuildConfig(
        seed=args.seed,
        families=args.families,
        scenarios_per_kb=args.scenarios_per_kb,
        mutations_per_kb=args.mutations,
        structured=args.structured,
    )

    started = time.time()
    print(f"generating {cfg.families} knowledge bases (seed={cfg.seed}) ...", file=sys.stderr)
    samples = build_samples(cfg)
    print(f"  {len(samples)} raw samples in {time.time() - started:.1f}s", file=sys.stderr)

    samples = _balance(samples, args.max_per_class, cfg.seed)

    counts = write_split_files(samples, args.out)
    write_jsonl(args.out / "sample.jsonl", (to_full_row(s) for s in samples[:20]))

    report = validate(samples)
    write_report(report, args.out / "validation_report.json")

    manifest = {
        "seed": cfg.seed,
        "families": cfg.families,
        "scenarios_per_kb": cfg.scenarios_per_kb,
        "mutations_per_kb": cfg.mutations_per_kb,
        "structured_input": cfg.structured,
        "langs": list(cfg.langs),
        "counts": counts,
        "total": len(samples),
        "status_counts": {
            split: dict(Counter(s.output.status.value for s in samples if s.split == split))
            for split in ("train", "validation", "test")
        },
        "families_per_split": {
            split: len({s.family for s in samples if s.split == split}) for split in ("train", "validation", "test")
        },
        "build_seconds": round(time.time() - started, 1),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(manifest["counts"], ensure_ascii=False))
    print(json.dumps(manifest["status_counts"], ensure_ascii=False, indent=2))
    print(f"report: {args.out / 'validation_report.json'}")
    print(
        "duplicates:",
        report["exact_duplicates"]["count"],
        "near:",
        report["near_duplicates"]["count"],
        "leaks:",
        report["family_leaks"]["count"],
        "fidelity:",
        report["render_fidelity"]["violations"],
        "invalid:",
        report["schema_invalid"]["count"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
