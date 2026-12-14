"""データセットの書き出し。

アプリ側の ``dataset.py`` / ``training/train.py`` と同じ形式にする。

    data/train.csv         instruction / response（Adaption に投入）
    data/train.full.jsonl  評価用の全情報つき
    data/manifest.json     split ごとの件数・言語・sha256
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .prompts import build_completion, build_prompt
from .schema import Sample


def to_training_row(sample: Sample) -> dict[str, str]:
    """Adaption に渡す instruction / response の 2 列。"""
    return {
        "instruction": build_prompt(sample.input),
        "response": build_completion(sample.output),
    }


def to_full_row(sample: Sample) -> dict[str, Any]:
    """評価・デバッグ用の全情報つき 1 行。"""
    return {
        "id": sample.id,
        "family": sample.family,
        "lang": sample.lang,
        "split": sample.split,
        **to_training_row(sample),
        "input": sample.input.model_dump(mode="json"),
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


def write_csv(path: Path, rows: Iterable[dict[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["instruction", "response"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            n += 1
    return n


def write_split_files(
    samples: list[Sample], out_dir: Path, meta: dict[str, Any] | None = None
) -> dict[str, Any]:
    """train / validation / test を CSV と full JSONL で書き、manifest を返す。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    splits: dict[str, dict[str, int]] = {}
    unique_inputs = 0

    for split in ("train", "validation", "test"):
        rows = [s for s in samples if s.split == split]
        write_csv(out_dir / f"{split}.csv", (to_training_row(s) for s in rows))
        write_jsonl(out_dir / f"{split}.full.jsonl", (to_full_row(s) for s in rows))
        unique_inputs += len({build_prompt(s.input) for s in rows})
        files[split] = {
            "languages": dict(Counter(s.lang for s in rows)),
            "sha256": hashlib.sha256((out_dir / f"{split}.csv").read_bytes()).hexdigest(),
        }
        splits[split] = dict(Counter(s.output.status.value for s in rows))

    manifest = {
        **(meta or {}),
        "splits": splits,
        "unique_inputs": unique_inputs,
        "files": files,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    return manifest
