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

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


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


def test_evaluate_refuses_all_failed_predictions(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    preds = tmp_path / "pred.jsonl"
    out = tmp_path / "out.json"

    gold.write_text(
        json.dumps(
            {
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
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    preds.write_text(
        json.dumps({"id": "x1", "raw": None, "error": "URLError: Connection refused"}) + "\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "evaluate.py"),
            "--gold",
            str(gold),
            "--predictions",
            str(preds),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 3, result.stderr
    assert not out.exists(), "失敗した予測から結果ファイルを作ってしまった"
