import csv
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

from baseline import Control
from engine import STATUSES, Record
from inference import config, infer, validate


def score(rows: list[Record]) -> Record:
    def ratio(a, b):
        return a / b if b else None

    def metric(label):
        tp = sum(r["gold"] == r["prediction"] == label for r in rows)
        n = sum(r["gold"] == label for r in rows)
        m = sum(r["prediction"] == label for r in rows)
        return {
            "precision": ratio(tp, m),
            "recall": ratio(tp, n),
            "f1": ratio(2 * tp, n + m),
            "support": n,
        }

    labels = {k: metric(k) for k in STATUSES}
    gaps = set(STATUSES[1:4])
    positives = [r for r in rows if r["gold"] in gaps]
    negatives = [r for r in rows if r["gold"] not in gaps]
    n = len(rows)
    return {
        "n": n,
        "accuracy": sum(r["gold"] == r["prediction"] for r in rows) / n,
        "macro_f1": statistics.mean(v["f1"] for v in labels.values() if v["support"]),
        "classes": labels,
        "gap_recall": ratio(
            sum(r["prediction"] in gaps for r in positives), len(positives)
        ),
        "false_positive_rate": ratio(
            sum(r["prediction"] in gaps for r in negatives), len(negatives)
        ),
        "unsupported_decision_rate": ratio(
            sum(
                r["prediction"] == "RESOLVED" and r["gold"] != "RESOLVED" for r in rows
            ),
            sum(r["prediction"] == "RESOLVED" for r in rows),
        ),
        "validity": sum(r["prediction"] in STATUSES for r in rows) / n,
        "evidence_accuracy": sum(r["evidence"] for r in rows) / n,
        "latency_ms": statistics.mean(r["ms"] for r in rows),
    }


if __name__ == "__main__":
    control = (
        Control(Path("training/data/train.csv")) if "--control" in sys.argv else None
    )
    if not control and not config()["enabled"]:
        sys.exit("MODEL_URL and MODEL_ID required")
    path = Path("training/data/test.csv")
    rows: list[Record] = []
    optimized = "--plain" not in sys.argv
    for i, item in enumerate(csv.DictReader(path.open())):
        prompt = json.loads(item["instruction"])
        gold = validate(json.loads(item["response"]), prompt["policies"])
        start = time.perf_counter()
        try:
            out = control.predict(prompt) if control else infer(prompt, optimized)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            out = {"status": "INVALID"}
        rows.append(
            {
                "index": i,
                "gold": gold["status"],
                "prediction": out["status"],
                "evidence": out["status"] != "INVALID"
                and sorted(out["related_policies"]) == sorted(gold["related_policies"]),
                "ms": (time.perf_counter() - start) * 1000,
                "output": out,
            }
        )
        if i == 4 and all(r["prediction"] == "INVALID" for r in rows):
            sys.exit("First five calls failed. Check endpoint and schema.")
    report = {
        "provider": {"kind": "Local control", "model": "Multinomial NB"}
        if control
        else config(),
        "train_sha256": hashlib.sha256(
            Path("training/data/train.csv").read_bytes()
        ).hexdigest()
        if control
        else None,
        "optimized": None if control else optimized,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "metrics": score(rows),
    }
    print(json.dumps(report))
    Path("benchmarks/results").mkdir(exist_ok=True, parents=True)
    if control:
        Path("benchmarks/control.json").write_text(json.dumps(report, indent=2))
    else:
        Path(f"benchmarks/results/{time.time_ns()}.json").write_text(
            json.dumps(dict(**report, rows=rows), ensure_ascii=False)
        )
