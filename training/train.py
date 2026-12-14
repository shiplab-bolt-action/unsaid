"""Explicitly invoked, paid step. Run from the repository root."""

import argparse
import hashlib
import json
from pathlib import Path

from adaption import Adaption

MODEL = "Qwen/Qwen3.5-4B"
parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["check", "launch", "download"])
parser.add_argument("--run-id")
parser.add_argument("--approve-cost", action="store_true")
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
            max_iterations=1,
            idempotency_key="unsaid-" + digest[:32],
        )
        print(job.id, job.status)
