#!/usr/bin/env python3
"""Adaption AutoScientist で SFT を実行する。

前提:
    pip install "adaption>=0.7.0"  (or: uv add adaption)
    export ADAPTION_API_KEY="..."

クレジットを消費する操作なので、実行には --yes が必要。
まず --dry-run で設定を確認し、少ないデータで 1 回回して消費量を実測してから
本番データで回すこと。

    # 1. 設定確認（API キー不要）
    uv run python scripts/train_adaption.py --dry-run

    # 2. 学習（raw データセット + 汎用データ混合）
    ADAPTION_API_KEY=... uv run python scripts/train_adaption.py \
        --dataset data/train.jsonl \
        --model Qwen/Qwen3.5-4B \
        --yes

    # 3. 中断・再開（既存 run の監視とダウンロード）
    uv run python scripts/train_adaption.py --resume <run_id> --out adaption
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unsaid_training.env import load_dotenv  # noqa: E402

SUPPORTED_SFT_MODELS = {
    "Qwen/Qwen3.5-0.8B": {"min_rows": 1000, "size": "0.8B"},
    "Qwen/Qwen3.5-4B": {"min_rows": 1000, "size": "4B"},
    "Qwen/Qwen3.5-9B": {"min_rows": 1000, "size": "9B"},
    "google/gemma-3-4b-it": {"min_rows": 1000, "size": "4B"},
    "meta-llama/Llama-3.2-3B-Instruct": {"min_rows": 1000, "size": "3B"},
}


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def plan_augmentation(domain_rows: int, general_ratio: float) -> tuple[int, int]:
    """汎用データが全体の general_ratio を占めるように行数を計算する。"""
    domain_to_add = max(0, 0)
    total = domain_rows + domain_to_add
    general = math.ceil(general_ratio * total / (1 - general_ratio)) if general_ratio > 0 else 0
    return domain_to_add, general


def upload_and_wait(client: Any, dataset_path: Path) -> tuple[str, int]:
    dataset = client.datasets.upload_file(
        str(dataset_path),
        processing_mode="raw",
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    dataset_id = _get(dataset, "dataset_id", "id")
    print(f"dataset_id={dataset_id}", file=sys.stderr)

    started = time.time()
    while True:
        status = client.datasets.get_status(dataset_id)
        state = _get(status, "status")
        if state == "failed":
            err = _get(status, "error_data")
            raise RuntimeError(f"Ingestion failed: {_get(err, 'message', default=err)}")
        row_count = _get(status, "row_count")
        if row_count is not None:
            return dataset_id, int(row_count)
        if time.time() - started > 3600:
            raise TimeoutError("dataset ingestion did not finish within 1h")
        time.sleep(5)


def create_run(
    client: Any,
    *,
    dataset_id: str,
    model: str,
    max_iterations: int,
    general_ratio: float,
    row_count: int,
    idempotency_key: str,
) -> Any:
    domain_to_add, general = plan_augmentation(row_count, general_ratio)
    print(
        f"rows={row_count} domain_aug={domain_to_add} general_aug={general} "
        f"effective={row_count + domain_to_add + general}",
        file=sys.stderr,
    )
    return client.autoscientist.create(
        dataset_id=dataset_id,
        model=model,
        training_method="instruction",
        max_iterations=max_iterations,
        augmentation_domain_rows=domain_to_add,
        augmentation_general_rows=general,
        idempotency_key=idempotency_key,
    )


def download(client: Any, run_id: str, out_dir: Path) -> Path:
    target = out_dir / "artifacts" / f"{run_id}.tgz"
    target.parent.mkdir(parents=True, exist_ok=True)
    with client.autoscientist.with_streaming_response.download(run_id) as response:
        response.stream_to_file(str(target))
    return target


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("data/train.jsonl"))
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--max-iterations", type=int, default=2)
    ap.add_argument("--general-ratio", type=float, default=0.4)
    ap.add_argument("--out", type=Path, default=Path("adaption"))
    ap.add_argument("--run-id", default=None, help="既存の AutoScientist run を監視する")
    ap.add_argument("--resume", default=None, help="既存 run の ID（--run-id と同じ）")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="クレジット消費を承認する")
    args = ap.parse_args()
    load_dotenv()

    run_id_existing = args.resume or args.run_id
    row_count = 0
    if not run_id_existing:
        if not args.dataset.exists():
            print(f"dataset not found: {args.dataset}", file=sys.stderr)
            return 2
        row_count = sum(1 for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip())
        if args.model not in SUPPORTED_SFT_MODELS:
            print(f"warning: {args.model} is not in the known model list", file=sys.stderr)
        elif row_count < SUPPORTED_SFT_MODELS[args.model]["min_rows"]:
            print(
                f"error: {args.model} requires at least "
                f"{SUPPORTED_SFT_MODELS[args.model]['min_rows']} rows, got {row_count}",
                file=sys.stderr,
            )
            return 2

    domain_aug, general = plan_augmentation(row_count, args.general_ratio)
    plan = {
        "dataset": str(args.dataset),
        "rows": row_count,
        "model": args.model,
        "training_method": "instruction",
        "max_iterations": args.max_iterations,
        "augmentation_domain_rows": domain_aug,
        "augmentation_general_rows": general,
        "effective_rows": row_count + domain_aug + general,
        "general_ratio": args.general_ratio,
        "resume_run_id": run_id_existing,
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2))

    if args.dry_run:
        print("dry-run: nothing was sent to Adaption.", file=sys.stderr)
        return 0
    if not args.yes:
        print("refusing to start a credit-consuming run without --yes", file=sys.stderr)
        return 3
    if not os.environ.get("ADAPTION_API_KEY"):
        print("ADAPTION_API_KEY is not set", file=sys.stderr)
        return 2

    try:
        from adaption import Adaption
    except ImportError:
        print('adaption SDK is not installed. Run: uv add "adaption>=0.7.0"', file=sys.stderr)
        return 2

    client = Adaption()
    args.out.mkdir(parents=True, exist_ok=True)
    meta_path = args.out / "run.json"

    if run_id_existing:
        run_id = run_id_existing
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else plan
    else:
        dataset_id, ingested = upload_and_wait(client, args.dataset)
        domain_aug, general = plan_augmentation(ingested, args.general_ratio)
        run = create_run(
            client,
            dataset_id=dataset_id,
            model=args.model,
            max_iterations=args.max_iterations,
            general_ratio=args.general_ratio,
            row_count=ingested,
            idempotency_key=f"unsaid-{dataset_id}-{args.model}-{args.max_iterations}",
        )
        run_id = _get(run, "id")
        meta = {
            **plan,
            "dataset_id": dataset_id,
            "ingested_rows": ingested,
            "augmentation_domain_rows": domain_aug,
            "augmentation_general_rows": general,
            "effective_rows": ingested + domain_aug + general,
            "run_id": run_id,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        _write_json(meta_path, meta)

    print(f"waiting for run {run_id} ...", file=sys.stderr)
    final = client.autoscientist.wait_for_completion(run_id)

    result = dict(meta)
    result.update(
        {
            "status": _get(final, "status"),
            "best_win_rate": _get(final, "best_win_rate"),
            "iterations_completed": _get(final, "iterations_completed"),
            "max_iterations": _get(final, "max_iterations"),
            "download_available": _get(final, "download_available"),
            "resolved_model": _get(final, "model"),
            "training_method": _get(final, "training_method"),
            "error": str(_get(final, "error")) if _get(final, "error") else None,
        }
    )
    _write_json(meta_path, result)

    if _get(final, "status") == "succeeded" and result["download_available"] and not args.skip_download:
        target = download(client, run_id, args.out)
        result["artifact"] = str(target)
        _write_json(meta_path, result)
        print(f"checkpoint saved: {target}", file=sys.stderr)

    print(
        json.dumps(
            {k: result.get(k) for k in ("run_id", "status", "best_win_rate", "iterations_completed", "artifact")},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if result.get("status") == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
