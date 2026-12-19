"""Explicitly invoked, paid step. Run from the repository root."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from unsaid_training.env import load_dotenv  # noqa: E402
from unsaid_training.validate import dataset_digest, fatal_issues  # noqa: E402

MODEL = "Qwen/Qwen3.5-4B"


def validate_training_data(data_dir: Path = Path("training/data")) -> str:
    """学習に使う CSV と検証結果を確認し、問題があれば開始しない。"""
    path = data_dir / "train.csv"
    if not path.is_file():
        raise SystemExit(f"Training file not found: {path}")
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit("Training data manifest missing; run training-data")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads(manifest_path.read_text())
    expected = manifest.get("files", {}).get("train", {}).get("sha256")
    if digest != expected:
        raise SystemExit("Training file changed since validation")
    report_path = data_dir / "validation_report.json"
    if not report_path.is_file():
        raise SystemExit("Training data validation report missing; run training-data")
    report = json.loads(report_path.read_text())
    issues = fatal_issues(report)
    if issues:
        raise SystemExit("Training data validation failed: " + "; ".join(issues))
    try:
        expected_digest = dataset_digest(manifest)
    except ValueError as exc:
        raise SystemExit(f"Invalid dataset manifest: {exc}") from exc
    if report.get("dataset_sha256") != expected_digest:
        raise SystemExit("Validation report does not match dataset manifest")
    if isinstance(manifest.get("total"), int) and report.get("total") != manifest["total"]:
        raise SystemExit("Validation report total does not match manifest")

    row_counts: dict[str, int] = {}
    for split in ("train", "validation", "test"):
        split_path = data_dir / f"{split}.csv"
        split_expected = manifest.get("files", {}).get(split, {}).get("sha256")
        if not split_path.is_file():
            raise SystemExit(f"{split}.csv not found")
        split_digest = hashlib.sha256(split_path.read_bytes()).hexdigest()
        if split_digest != split_expected:
            raise SystemExit(f"{split}.csv changed since validation")
        with split_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["instruction", "response"]:
                raise SystemExit(f"{split}.csv header must be instruction,response")
            count = 0
            for row in reader:
                if not (row.get("instruction") or "").strip() or not (row.get("response") or "").strip():
                    raise SystemExit(f"{split}.csv contains an empty row")
                count += 1
        if count == 0:
            raise SystemExit("Training data is empty" if split == "train" else f"{split}.csv is empty")
        row_counts[split] = count

    splits = manifest.get("splits")
    if isinstance(splits, dict):
        for split, counts in splits.items():
            if not isinstance(counts, dict):
                raise SystemExit(f"Invalid manifest splits for {split}")
            expected_count = sum(v for v in counts.values() if isinstance(v, int) and not isinstance(v, bool))
            if split in row_counts and row_counts[split] != expected_count:
                raise SystemExit(f"Manifest {split} count does not match {split}.csv")
        manifest_total = sum(row_counts.values())
        if isinstance(manifest.get("total"), int) and manifest["total"] != manifest_total:
            raise SystemExit("Manifest total does not match split row counts")
    return digest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "launch", "download"])
    parser.add_argument("--run-id")
    parser.add_argument("--approve-cost", action="store_true")
    parser.add_argument("--max-iterations", type=int, default=1)
    parser.add_argument("--general-ratio", type=float, default=0.4)
    args = parser.parse_args()

    if args.command == "download" and not args.run_id:
        parser.error("--run-id required")
    if args.command == "launch":
        if not args.approve_cost:
            parser.error("Confirm credits before --approve-cost")
        # 課金 API を呼ぶ前にローカルの検証結果を確認する。
        validate_training_data()

    load_dotenv()
    from adaption import Adaption

    client = Adaption()
    jobs = client.autoscientist
    if args.command == "download":
        run = jobs.get(args.run_id)
        print(run.id, run.status, run.best_win_rate)
        if run.status == "succeeded" and run.download_available:
            with jobs.with_streaming_response.download(run.id) as response:
                response.stream_to_file("training/Unsaid.tgz")
        return 0

    available = jobs.list_models().models
    model = next((m for m in available if m.id == MODEL), None)
    if (
        not model
        or "sft" not in [s.lower() for s in model.methods]
        or "lora" not in model.training_types
    ):
        raise SystemExit("Model not available for SFT/LoRA")
    print(model)
    if args.command == "launch":
        digest = validate_training_data()
        path = Path("training/data/train.csv")
        rows = sum(1 for _ in path.open()) - 1
        general = (
            math.ceil(args.general_ratio * rows / (1 - args.general_ratio))
            if args.general_ratio
            else 0
        )
        print("rows", rows, "general", general, "iterations", args.max_iterations)
        ds = client.datasets.upload_file(
            str(path),
            processing_mode="raw",
            column_mapping={"prompt": "instruction", "completion": "response"},
        )
        client.datasets.wait_for_completion(ds.dataset_id)
        job = jobs.create(
            dataset_id=ds.dataset_id,
            model=MODEL,
            training_method="instruction",
            max_iterations=args.max_iterations,
            augmentation_general_rows=general,
            idempotency_key="unsaid-" + digest[:32],
        )
        print(job.id, job.status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
