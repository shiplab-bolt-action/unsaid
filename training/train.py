"""Explicitly invoked, paid step. Run from the repository root."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from adaption import Adaption  # noqa: E402
from unsaid_training.env import load_dotenv  # noqa: E402

load_dotenv()

MODEL = "Qwen/Qwen3.5-4B"
parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["check", "launch", "download"])
parser.add_argument("--run-id")
parser.add_argument("--approve-cost", action="store_true")
parser.add_argument("--max-iterations", type=int, default=1)
parser.add_argument("--general-ratio", type=float, default=0.4)
args = parser.parse_args()
client = Adaption()
jobs = client.autoscientist
if args.command == "download":
    if not args.run_id:
        parser.error("--run-id required")
    run = jobs.get(args.run_id)
    print(run.id, run.status, run.best_win_rate)
    if run.status == "succeeded" and run.download_available:
        with jobs.with_streaming_response.download(run.id) as response:
            response.stream_to_file("training/Unsaid.tgz")
else:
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
        if not args.approve_cost:
            parser.error("Confirm credits before --approve-cost")
        path = Path("training/data/train.csv")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if (
            digest
            != json.loads(Path("training/data/manifest.json").read_text())["files"][
                "train"
            ]["sha256"]
        ):
            raise SystemExit("Training file changed since validation")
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
