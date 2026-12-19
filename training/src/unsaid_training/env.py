"""最小限の .env ローダー。

追加依存を増やさないため自前で読む。既存の環境変数を上書きしない
（シェルで export した値のほうを優先する）。
"""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: Path | str | None = None) -> dict[str, str]:
    """``KEY=VALUE`` 形式の .env を読み、未設定の環境変数だけ埋める。"""
    candidates = [Path(path)] if path else [Path.cwd() / ".env", Path(__file__).parents[2] / ".env"]
    loaded: dict[str, str] = {}
    for candidate in candidates:
        if not candidate.is_file():
            continue
        for raw in candidate.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip("'\"")
            if not key:
                continue
            loaded[key] = value
            os.environ.setdefault(key, value)
        break
    return loaded


def mask(secret: str | None) -> str:
    if not secret:
        return "(未設定)"
    if len(secret) <= 10:
        return secret[:2] + "***"
    return f"{secret[:7]}…{secret[-4:]}"
