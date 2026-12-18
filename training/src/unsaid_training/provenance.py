"""推論結果の入力・実行条件を照合するためのハッシュ。"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def sha256_json(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def input_digest(row: dict[str, Any]) -> str:
    """推論入力（正解ラベルを除く）のハッシュ。ラベルだけの変更なら再採点できる。"""
    payload: dict[str, Any] = {
        "id": row.get("id"),
        "instruction": row.get("instruction", ""),
    }
    if "input" in row:
        payload["input"] = row["input"]
    return sha256_json(payload)


def config_payload(
    model: str,
    system: str,
    max_tokens: int,
    temperature: float,
    extra: dict[str, Any] | None,
    *,
    base_url: str = "",
    model_revision: str = "",
) -> dict[str, Any]:
    """モデル・エンドポイント・プロンプト・推論パラメータを表す実行構成。"""
    return {
        "base_url": base_url.rstrip("/"),
        "model": model,
        "model_revision": model_revision,
        "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "extra": extra or {},
    }


def config_digest(
    model: str,
    system: str,
    max_tokens: int,
    temperature: float,
    extra: dict[str, Any] | None,
    *,
    base_url: str = "",
    model_revision: str = "",
) -> str:
    return sha256_json(
        config_payload(
            model,
            system,
            max_tokens,
            temperature,
            extra,
            base_url=base_url,
            model_revision=model_revision,
        )
    )
