"""scripts/ の安全装置。

推論サーバが落ちているのに学習後の評価を回すと、全件が同じエラーで失敗し、
0 点の JSON だけが「測定値」として残る。それを防ぐ仕組みを検証する。
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from unsaid_training.provenance import config_payload, input_digest, sha256_json

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _gold_row() -> dict:
    return {
        "id": "x1",
        "input": {
            "action": "return",
            "scope": "return",
            "policies": {"R1": "30日以内なら返品できる。"},
            "facts": {"days_since_purchase": "10"},
        },
        "output": {
            "status": "RESOLVED",
            "category": "coverage",
            "related_policies": ["R1"],
            "missing_information": "",
            "clarification_question": "",
        },
    }


def _provenance(
    row: dict,
    *,
    model: str = "model-a",
    base_url: str = "http://localhost:8000/v1",
    model_revision: str = "rev1",
    system: str = "system-a",
    max_tokens: int = 512,
    temperature: float = 0.0,
    extra: dict | None = None,
) -> dict:
    config = config_payload(
        model,
        system,
        max_tokens,
        temperature,
        extra,
        base_url=base_url,
        model_revision=model_revision,
    )
    return {
        "model": model,
        "run_id": sha256_json(config),
        "input_sha256": input_digest(row),
        "run_config": config,
    }


def _dead_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_check_server_reports_unreachable() -> None:
    sys.path.insert(0, str(SCRIPTS))
    try:
        from predict import check_server  # noqa: PLC0415 - scripts はパッケージではない
    finally:
        sys.path.pop(0)

    reason = check_server(f"http://127.0.0.1:{_dead_port()}/v1", None, "any")
    assert reason, "接続できないのに None を返した"


def test_build_body_merges_extra() -> None:
    """--extra-body は本文に上書きマージされる。

    Qwen3.5 は既定で thinking が有効で、JSON を出す前に max_tokens に達する。
    chat_template_kwargs を渡すためにこの経路が要る。
    """
    sys.path.insert(0, str(SCRIPTS))
    try:
        from predict import build_body  # noqa: PLC0415 - scripts はパッケージではない
    finally:
        sys.path.pop(0)

    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    body = json.loads(build_body("m", "p", "s", 0.0, 512, extra))
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][0] == {"role": "system", "content": "s"}
    assert body["max_tokens"] == 512

    plain = json.loads(build_body("m", "p", "", 0.0, 512))
    assert [m["role"] for m in plain["messages"]] == ["user"], "system が空なら入れない"
    assert "chat_template_kwargs" not in plain

    for bad in (
        ["not", "an", "object"],
        "string",
        {"model": "model-b"},
        {"messages": [{"role": "user", "content": "changed"}]},
        {"temperature": 0.5},
        {"max_tokens": 10},
    ):
        with pytest.raises(ValueError):
            build_body("m", "p", "s", 0.0, 512, bad)  # type: ignore[arg-type]


def test_predict_rejects_extra_body_override(tmp_path: Path) -> None:
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text(json.dumps({"id": "x1", "instruction": "hello"}) + "\n", encoding="utf-8")
    for extra_body in (
        "[]",
        '"string"',
        '{"model":"model-b"}',
        '{"messages":[{"role":"user","content":"Different prompt"}]}',
        '{"temperature":0.5}',
        '{"max_tokens":10}',
    ):
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "predict.py"),
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--base-url",
                "http://127.0.0.1:1/v1",
                "--model",
                "model-a",
                "--extra-body",
                extra_body,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 2, result.stderr
        assert not output_path.exists()


def _run_evaluate(gold: Path, preds: Path, out: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "evaluate.py"),
            "--gold",
            str(gold),
            "--predictions",
            str(preds),
            "--out",
            str(out),
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_evaluate_refuses_all_failed_predictions(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    preds = tmp_path / "pred.jsonl"
    out = tmp_path / "out.json"
    row = _gold_row()
    gold.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    preds.write_text(
        json.dumps(
            {"id": "x1", "raw": None, "error": "URLError: Connection refused", **_provenance(row)}
        )
        + "\n",
        encoding="utf-8",
    )

    result = _run_evaluate(gold, preds, out, "--model", "model-a")
    assert result.returncode == 3, result.stderr
    assert not out.exists(), "失敗した予測から結果ファイルを作ってしまった"


def _write_minimal_gold(path: Path) -> dict:
    row = _gold_row()
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return row


def _valid_output_json(related: list[str] | None = None) -> str:
    return json.dumps(
        {
            "status": "RESOLVED",
            "category": "coverage",
            "related_policies": related or ["R1"],
            "missing_information": "",
            "clarification_question": "",
        },
        ensure_ascii=False,
    )


def test_evaluate_refuses_empty_prediction_rows(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    preds = tmp_path / "pred.jsonl"
    out = tmp_path / "out.json"
    row = _write_minimal_gold(gold)

    cases = [
        {"id": "x1", "raw": "", "json": "", "error": None},
        {"id": "x1", "raw": "", "json": None},
        {"id": "x1", "raw": "", "json": "{}"},
        {"id": "x1", "raw": "", "json": _valid_output_json()},
        {"id": "x1", "raw": _valid_output_json(["R2"]), "json": _valid_output_json(["R2"])},
    ]
    for case in cases:
        payload = {**_provenance(row), **case}
        preds.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        if out.exists():
            out.unlink()
        result = _run_evaluate(gold, preds, out, "--model", "model-a")
        assert result.returncode == 3, (case, result.stderr)
        assert not out.exists(), "無効な予測から結果ファイルを作ってしまった"


def test_evaluate_accepts_valid_prediction(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    preds = tmp_path / "pred.jsonl"
    out = tmp_path / "out.json"
    row = _write_minimal_gold(gold)
    valid = _valid_output_json()
    preds.write_text(
        json.dumps(
            {
                "id": "x1",
                "raw": valid,
                "json": valid,
                "latency_ms": 12.5,
                **_provenance(row),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    result = _run_evaluate(gold, preds, out, "--model", "model-a", "--label", "Test Model")
    assert result.returncode == 0, result.stderr
    metrics = json.loads(out.read_text(encoding="utf-8"))
    assert metrics["model"] == "Test Model"
    assert metrics["served_model"] == "model-a"
    assert metrics["run_id"] == _provenance(row)["run_id"]
    assert metrics["run_config"] == _provenance(row)["run_config"]
    assert len(metrics["gold_sha256"]) == 64
    assert metrics["parse_error_rate"] == 0.0
    assert metrics["valid_predictions"] == 1
    assert metrics["evidence_accuracy"] == 1.0
    assert metrics["evidence_accuracy_valid_only"] == 1.0


def test_evaluate_rejects_provenance_mismatch(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    preds = tmp_path / "pred.jsonl"
    out = tmp_path / "out.json"
    row = _write_minimal_gold(gold)
    valid = _valid_output_json()
    base = {"id": "x1", "raw": valid, "json": valid, **_provenance(row, model="model-a")}
    bad_cases = [
        {**base, "input_sha256": "wrong", "model": "model-a"},
        {**base, "run_id": "tampered", "model": "model-a"},
        {**base, "model": "new-model"},
        {k: v for k, v in base.items() if k != "run_config"},
    ]
    for payload in bad_cases:
        preds.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        if out.exists():
            out.unlink()
        expected_model = "new-model" if payload["model"] == "new-model" else "model-a"
        result = _run_evaluate(gold, preds, out, "--model", expected_model)
        assert result.returncode == 3, (payload, result.stderr)
        assert not out.exists()
        assert "来歴" in result.stderr


def test_evaluate_rejects_inconsistent_runs_across_rows(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    preds = tmp_path / "pred.jsonl"
    out = tmp_path / "out.json"
    rows = [_gold_row(), {**_gold_row(), "id": "x2"}]
    gold.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    valid = _valid_output_json()
    records = [
        {"id": "x1", "raw": valid, "json": valid, **_provenance(rows[0], model_revision="rev1")},
        {"id": "x2", "raw": valid, "json": valid, **_provenance(rows[1], model_revision="rev2")},
    ]
    preds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    result = _run_evaluate(gold, preds, out, "--model", "model-a")
    assert result.returncode == 3, result.stderr
    assert not out.exists()


def test_evaluate_allows_label_only_rescore(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    preds = tmp_path / "pred.jsonl"
    out = tmp_path / "out.json"
    original = _write_minimal_gold(gold)
    valid = _valid_output_json()
    preds.write_text(
        json.dumps({"id": "x1", "raw": valid, "json": valid, **_provenance(original)}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    # 正解ラベルだけを変える（入力は同じなので既存予測を再採点できる）。
    changed = {
        **original,
        "output": {
            "status": "MISSING",
            "category": "coverage",
            "related_policies": [],
            "missing_information": "x",
            "clarification_question": "q",
        },
    }
    gold.write_text(json.dumps(changed, ensure_ascii=False) + "\n", encoding="utf-8")
    result = _run_evaluate(gold, preds, out, "--model", "model-a")
    assert result.returncode == 0, result.stderr
    metrics = json.loads(out.read_text(encoding="utf-8"))
    assert metrics["accuracy"] == 0.0


def test_input_digest_ignores_gold_labels() -> None:
    row = {**_gold_row(), "instruction": "hello", "response": "old"}
    same = {**row, "output": {"status": "OUT_OF_SCOPE"}, "response": "new"}
    assert input_digest(row) == input_digest(same)
    assert input_digest(row) != input_digest({**row, "instruction": "changed"})


def test_predict_reuse_requires_matching_provenance() -> None:
    sys.path.insert(0, str(SCRIPTS))
    try:
        from predict import config_digest, input_digest, is_reusable  # noqa: PLC0415
    finally:
        sys.path.pop(0)

    row = {"id": "x1", "instruction": "hello"}
    valid = _valid_output_json()
    run_config = config_payload("model-a", "system-a", 512, 0.0, None)
    run_id = config_digest("model-a", "system-a", 512, 0.0, None)
    assert sha256_json(run_config) == run_id
    digest = input_digest(row)
    record = {
        "id": "x1",
        "model": "model-a",
        "raw": valid,
        "json": valid,
        "run_id": run_id,
        "input_sha256": digest,
        "run_config": run_config,
    }

    assert is_reusable(record, run_id=run_id, input_hash=digest)
    assert not is_reusable({**record, "raw": "not JSON", "json": None}, run_id=run_id, input_hash=digest)
    assert not is_reusable({**record, "raw": "{}", "json": "{}"}, run_id=run_id, input_hash=digest)
    assert not is_reusable({**record, "error": "boom"}, run_id=run_id, input_hash=digest)
    assert not is_reusable({"id": "x1", "raw": valid}, run_id=run_id, input_hash=digest)
    assert not is_reusable({k: v for k, v in record.items() if k != "run_config"}, run_id=run_id, input_hash=digest)
    assert not is_reusable({**record, "model": "model-b"}, run_id=run_id, input_hash=digest)
    assert not is_reusable(
        {**record, "run_config": config_payload("model-b", "system-a", 512, 0.0, None)},
        run_id=run_id,
        input_hash=digest,
    )
    assert not is_reusable(
        record, run_id=run_id, input_hash=digest, policies={"R2": "not R1"}
    )
    assert not is_reusable(
        record, run_id=config_digest("model-a", "system-a", 512, 0.0, None, base_url="http://a/v1"),
        input_hash=digest,
    )
    assert not is_reusable(
        record,
        run_id=config_digest("model-a", "system-a", 512, 0.0, None, model_revision="rev2"),
        input_hash=digest,
    )
    assert config_digest("m", "s", 1, 0.0, None, base_url="http://a/v1") != config_digest(
        "m", "s", 1, 0.0, None, base_url="http://b/v1"
    )
    assert not is_reusable(
        record, run_id=config_digest("model-b", "system-a", 512, 0.0, None), input_hash=digest
    )
    assert not is_reusable(
        record, run_id=config_digest("model-a", "system-b", 512, 0.0, None), input_hash=digest
    )
    assert not is_reusable(
        record, run_id=config_digest("model-a", "system-a", 256, 0.0, None), input_hash=digest
    )
    assert not is_reusable(
        record, run_id=config_digest("model-a", "system-a", 512, 0.1, None), input_hash=digest
    )
    assert not is_reusable(
        record,
        run_id=config_digest("model-a", "system-a", 512, 0.0, {"chat_template_kwargs": {"enable_thinking": False}}),
        input_hash=digest,
    )
    assert not is_reusable(
        record, run_id=run_id, input_hash=input_digest({"id": "x1", "instruction": "changed"})
    )


def test_predict_skip_existing_discards_mismatched_records(tmp_path: Path) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: PLC0415

    calls: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            body = json.dumps({"data": [{"id": "model-a"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            calls.append(json.loads(self.rfile.read(length)))
            body = json.dumps({"choices": [{"message": {"content": _valid_output_json()}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        input_path = tmp_path / "input.jsonl"
        output_path = tmp_path / "output.jsonl"
        input_path.write_text(json.dumps({"id": "x1", "instruction": "hello"}) + "\n", encoding="utf-8")
        output_path.write_text(
            json.dumps({"id": "x1", "raw": "old", "json": "old"}) + "\n", encoding="utf-8"
        )
        cmd = [
            sys.executable,
            str(SCRIPTS / "predict.py"),
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--base-url",
            f"http://127.0.0.1:{server.server_address[1]}/v1",
            "--model",
            "model-a",
            "--concurrency",
            "1",
            "--retries",
            "0",
            "--skip-existing",
        ]
        first = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert first.returncode == 0, first.stderr
        assert len(calls) == 1, "条件が不明な旧形式の予測を再利用してしまった"
        records = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
        assert len(records) == 1
        assert records[0]["raw"] == _valid_output_json()
        assert records[0]["run_id"] and records[0]["input_sha256"] and records[0]["run_config"]

        second = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert second.returncode == 0, second.stderr
        assert len(calls) == 1, "同じ条件・入力の成功済み予測を再利用しなかった"

        third = subprocess.run([*cmd, "--model-revision", "rev2"], capture_output=True, text=True, check=False)
        assert third.returncode == 0, third.stderr
        assert len(calls) == 2, "モデルリビジョンが変わったのに旧予測を再利用してしまった"
    finally:
        server.shutdown()
        server.server_close()
