#!/usr/bin/env python3
"""OpenAI 互換エンドポイントで評価データを推論する。

ベースモデル（vLLM / 各社 API）とファインチューニング後のモデルを
同じコードパスで測るための薄いクライアント。

    # vLLM（学習済みモデル）
    uv run python scripts/predict.py \
        --input data/test.full.jsonl \
        --output results/pred-finetuned.jsonl \
        --base-url http://localhost:8000/v1 --model unsaid

    # Adaption のホステッドモデル（比較用の高性能 LLM）
    uv run python scripts/predict.py \
        --input data/test.full.jsonl \
        --output results/pred-gemma.jsonl \
        --base-url https://api.prod.adaptionlabs.ai/api/v1 \
        --model gemma-4-31b-it --api-key-env ADAPTION_API_KEY
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unsaid_training.env import load_dotenv  # noqa: E402
from unsaid_training.prompts import APP_SYSTEM_OPTIMIZED  # noqa: E402
from unsaid_training.provenance import (  # noqa: E402, F401 - config_digest はテスト・互換用に再公開
    config_digest,
    config_payload,
    input_digest,
    sha256_json,
)
from unsaid_training.schema import ModelOutput, validate_output  # noqa: E402

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def strip_fences(text: str) -> str:
    return _FENCE.sub("", text).strip()


def fetch_model_revision(base_url: str, api_key: str | None, model: str) -> str:
    """配信サーバのモデル情報から、チェックポイント差を検出するための指紋を作る。"""
    request = urllib.request.Request(base_url.rstrip("/") + "/models")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            payload = json.loads(response.read())
    except Exception:  # noqa: BLE001 - 取得できなければ URL と明示 revision だけで照合する
        return ""
    for entry in payload.get("data", []):
        if entry.get("id") == model:
            stable = {k: v for k, v in entry.items() if k != "created"}
            return sha256_json(stable)
    return ""


def _valid_record_output(record: dict, policies: dict[str, str] | None) -> bool:
    if record.get("error"):
        return False
    raw = record.get("raw")
    if not isinstance(raw, str) or not raw.strip():
        return False
    text = record.get("json")
    if not isinstance(text, str) or not text.strip():
        text = strip_fences(raw)
    try:
        output = ModelOutput.model_validate_json(text)
        if policies is not None:
            validate_output(output, policies)
    except Exception:  # noqa: BLE001 - 不正な出力は再利用しない
        return False
    return True


def is_reusable(
    record: dict,
    *,
    run_id: str,
    input_hash: str,
    policies: dict[str, str] | None = None,
) -> bool:
    """--skip-existing で再利用してよい予測か。旧形式・不正な出力も再利用しない。"""
    if record.get("run_id") != run_id or record.get("input_sha256") != input_hash:
        return False
    run_config = record.get("run_config")
    if not isinstance(run_config, dict) or sha256_json(run_config) != run_id:
        return False
    if record.get("model") != run_config.get("model"):
        return False
    return _valid_record_output(record, policies)


PROTECTED_EXTRA_KEYS = frozenset({"model", "messages", "temperature", "max_tokens"})


def validate_extra_body(extra: object) -> dict | None:
    """--extra-body は JSON オブジェクトのみ許可し、専用引数の上書きを拒否する。"""
    if extra is None:
        return None
    if not isinstance(extra, dict):
        raise ValueError("must be a JSON object")
    conflicts = sorted(PROTECTED_EXTRA_KEYS.intersection(extra))
    if conflicts:
        raise ValueError("cannot override dedicated arguments: " + ", ".join(conflicts))
    return extra


def build_body(
    model: str,
    prompt: str,
    system: str,
    temperature: float,
    max_tokens: int,
    extra: dict | None = None,
) -> bytes:
    """リクエスト本文。extra はそのまま上書きマージする（chat_template_kwargs など）。"""
    messages = [{"role": "user", "content": prompt}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    validated = validate_extra_body(extra)
    if validated:
        body.update(validated)
    return json.dumps(body).encode()


def chat(
    base_url: str,
    model: str,
    prompt: str,
    api_key: str | None,
    max_tokens: int,
    temperature: float,
    system: str = "",
    extra: dict | None = None,
) -> tuple[str, float]:
    body = build_body(model, prompt, system, temperature, max_tokens, extra)
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
        },
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        payload = json.loads(resp.read())
    elapsed_ms = (time.perf_counter() - started) * 1000
    return payload["choices"][0]["message"]["content"], elapsed_ms


def predict_one(
    row: dict,
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    max_tokens: int,
    temperature: float,
    retries: int,
    system: str = "",
    extra: dict | None = None,
) -> dict:
    last_error = ""
    attempt = 0
    while attempt <= retries:
        try:
            raw, latency = chat(
                base_url, model, row["instruction"], api_key, max_tokens, temperature, system, extra
            )
            return {
                "id": row["id"],
                "raw": raw,
                "json": strip_fences(raw),
                "latency_ms": round(latency, 1),
                "model": model,
            }
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
            if exc.code == 429:
                # レート制限は待てば通る。Retry-After があれば従う。
                wait = float(exc.headers.get("Retry-After") or 0) or min(30.0, 2.0 ** min(attempt, 5))
                time.sleep(wait)
                attempt += 1
                continue
            if exc.code in (500, 502, 503, 504) and attempt < retries:
                time.sleep(2 * (attempt + 1))
                attempt += 1
                continue
            break
        except Exception as exc:  # noqa: BLE001 - 接続断・タイムアウト・パース失敗をまとめて再試行
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
                attempt += 1
                continue
            break
        attempt += 1
    return {"id": row["id"], "raw": None, "error": last_error, "model": model}


def check_server(base_url: str, api_key: str | None, model: str) -> str | None:
    """推論サーバに到達できるか確認する。到達できれば None、駄目なら理由を返す。

    到達できないまま本番ループに入ると、全件が同じエラーで失敗して
    「0 点」の結果ファイルだけが残る。それを防ぐための事前確認。
    """
    url = base_url.rstrip("/") + "/models"
    request = urllib.request.Request(url)
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError:
        # 応答自体は返っている。認証などの問題はこの後の推論で表面化する。
        return None
    except Exception as exc:  # noqa: BLE001 - 接続拒否・DNS 失敗などをまとめて扱う
        return f"{type(exc).__name__}: {exc}"

    served = [item.get("id") for item in payload.get("data", [])]
    if served and model not in served:
        print(
            f"警告: モデル {model!r} が配信一覧にありません。配信中: {served}",
            file=sys.stderr,
        )
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument(
        "--system",
        default=APP_SYSTEM_OPTIMIZED,
        help='システムプロンプト。空文字で無効。既定はアプリ側 inference と同じ',
    )
    ap.add_argument(
        "--extra-body",
        default="",
        help='リクエストに上書きマージする JSON。例: \'{"chat_template_kwargs": {"enable_thinking": false}}\'',
    )
    ap.add_argument(
        "--model-revision",
        default="",
        help="チェックポイント等を明示的に区別する識別子（未指定なら配信サーバの /models から指紋を作る）",
    )
    args = ap.parse_args()

    extra: dict | None = None
    if args.extra_body:
        try:
            extra = validate_extra_body(json.loads(args.extra_body))
        except (json.JSONDecodeError, ValueError) as exc:
            print(f"--extra-body が不正です: {exc}", file=sys.stderr)
            return 2

    load_dotenv()
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not api_key:
        print(f"{args.api_key_env} is not set", file=sys.stderr)
        return 2

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line]
    if args.limit:
        rows = rows[: args.limit]
    input_hashes = {row["id"]: input_digest(row) for row in rows}
    policies_by_id = {
        row["id"]: (row.get("input") or {}).get("policies") for row in rows
    }

    reason = check_server(args.base_url, api_key, args.model)
    if reason:
        print(
            f"推論サーバに到達できません: {args.base_url}\n  {reason}\n"
            "vLLM が起動しているか確認してください（Colab なら /content/vllm.log）。",
            file=sys.stderr,
        )
        return 3
    model_revision = args.model_revision or fetch_model_revision(args.base_url, api_key, args.model)
    run_config = config_payload(
        args.model,
        args.system,
        args.max_tokens,
        args.temperature,
        extra,
        base_url=args.base_url,
        model_revision=model_revision,
    )
    run_id = sha256_json(run_config)

    all_ids = [row["id"] for row in rows]
    done: dict[str, dict] = {}
    if args.skip_existing and args.output.exists():
        discarded = 0
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            record = json.loads(line)
            rid = record.get("id")
            # 同じ実行条件・同じ入力で成功した行だけ再利用する。失敗や旧形式は再試行する。
            if rid in input_hashes and is_reusable(
                record,
                run_id=run_id,
                input_hash=input_hashes[rid],
                policies=policies_by_id.get(rid),
            ):
                done[rid] = record
            else:
                discarded += 1
        rows = [r for r in rows if r["id"] not in done]
        print(
            f"resume: {len(done)} done, {len(rows)} to run, {discarded} discarded",
            file=sys.stderr,
        )

    order = {rid: index for index, rid in enumerate(all_ids)}
    merged: dict[str, dict] = dict(done)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def flush() -> None:
        tmp = args.output.with_suffix(args.output.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as out:
            for rid in sorted(merged, key=lambda x: order.get(x, 0)):
                out.write(json.dumps(merged[rid], ensure_ascii=False) + "\n")
        tmp.replace(args.output)

    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futures = {
            pool.submit(
                predict_one,
                row,
                base_url=args.base_url,
                model=args.model,
                api_key=api_key,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                retries=args.retries,
                system=args.system,
                extra=extra,
            ): row["id"]
            for row in rows
        }
        for i, future in enumerate(as_completed(futures), 1):
            record = future.result()
            record["run_id"] = run_id
            record["input_sha256"] = input_hashes[record["id"]]
            record["run_config"] = run_config
            merged[record["id"]] = record
            if i % 100 == 0 or i == len(futures):
                flush()
                rate = i / max(1e-9, time.time() - started)
                print(f"  {i}/{len(futures)}  {rate:.1f}/s", file=sys.stderr)

    flush()
    results = [merged[rid] for rid in merged if rid not in done]

    failed = sum(1 for r in results if r.get("raw") is None)
    print(f"wrote {args.output} ({len(results)} rows, {failed} failed)", file=sys.stderr)
    if results and failed == len(results):
        print(
            "全件失敗しました。この予測ファイルは採点に使えません。",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
