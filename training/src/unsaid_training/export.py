"""データセットの書き出し。"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .prompts import build_completion, build_prompt
from .schema import Sample


def to_training_row(sample: Sample) -> dict[str, str]:
    """Adaption に渡す prompt / completion の 2 列。"""
    return {
        "prompt": build_prompt(sample.input, sample.lang),
        "completion": build_completion(sample.output),
    }


def to_full_row(sample: Sample) -> dict[str, Any]:
    """評価・デバッグ用の全情報つき 1 行。"""
    return {
        "id": sample.id,
        "family": sample.family,
        "lang": sample.lang,
        "split": sample.split,
        **to_training_row(sample),
        "input": sample.input.model_dump(mode="json", exclude_none=True),
        "output": sample.output.model_dump(mode="json"),
        "meta": sample.meta,
    }


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_split_files(samples: list[Sample], out_dir: Path, *, full: bool = True) -> dict[str, int]:
    """train / validation / test を prompt-completion 形式で書き出す。

    評価用に全情報つきの ``*.full.jsonl`` も同時に出す。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split in ("train", "validation", "test"):
        rows = [s for s in samples if s.split == split]
        counts[split] = write_jsonl(out_dir / f"{split}.jsonl", (to_training_row(s) for s in rows))
        if full:
            write_jsonl(out_dir / f"{split}.full.jsonl", (to_full_row(s) for s in rows))
    return counts
