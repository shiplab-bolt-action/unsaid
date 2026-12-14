#!/usr/bin/env python3
"""Adaption の接続確認。クレジットを消費しない読み取りだけを行う。

    uv run python scripts/check_adaption.py

確認する内容:
    - .env / 環境変数から API キーが読めるか
    - そのキーで利用できる学習用ベースモデル
    - 既存のデータセットと run（二重投入の防止）
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unsaid_training.env import load_dotenv, mask  # noqa: E402


def _get(obj, *names, default=None):
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def main() -> int:
    load_dotenv()
    key = os.environ.get("ADAPTION_API_KEY")
    print(f"ADAPTION_API_KEY: {mask(key)}")
    if not key:
        print("→ training/.env に ADAPTION_API_KEY=... を書いてください", file=sys.stderr)
        return 2

    try:
        from adaption import Adaption
    except ImportError:
        print('adaption SDK がありません: uv sync --extra adaption', file=sys.stderr)
        return 2

    client = Adaption()

    try:
        models = client.autoscientist.list_models()
        print("\n[学習に使えるベースモデル]")
        for m in _get(models, "models", "data", default=[]):
            print(
                f"  {_get(m, 'id'):45s} size={_get(m, 'api_model_size', default='?'):>6} "
                f"min_rows={_get(m, 'min_rows', default='?')} methods={_get(m, 'methods')}"
            )
    except Exception as exc:
        print(f"モデル一覧の取得に失敗: {exc}", file=sys.stderr)
        return 1

    try:
        datasets = client.datasets.list()
        items = _get(datasets, "data", "datasets", default=[])
        print(f"\n[既存データセット] {len(items)} 件")
        for d in items[:5]:
            print(f"  {_get(d, 'id', 'dataset_id')} rows={_get(d, 'row_count')} {_get(d, 'name', default='')}")
    except Exception as exc:
        print(f"データセット一覧の取得に失敗: {exc}", file=sys.stderr)

    try:
        runs = client.autoscientist.list()
        items = _get(runs, "data", "runs", default=[])
        print(f"\n[既存 run] {len(items)} 件")
        for r in items[:5]:
            print(
                f"  {_get(r, 'id')} status={_get(r, 'status')} "
                f"win_rate={_get(r, 'best_win_rate')} model={_get(r, 'model')}"
            )
    except Exception as exc:
        print(f"run 一覧の取得に失敗: {exc}", file=sys.stderr)

    print("\nOK: キーは有効です（クレジットは消費していません）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
