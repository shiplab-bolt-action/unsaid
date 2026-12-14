import json
import os
import re
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine import Record
from inference import config, edge, extract, infer
from policy import parse
from scenarios import case, mutation, run

DB = os.getenv("UNSAID_DB", "unsaid.sqlite")
samples = {x.name: x.read_text() for x in Path("examples").glob("*.md")}


def connect():
    db = sqlite3.connect(DB)
    db.execute(
        "CREATE TABLE IF NOT EXISTS history (name TEXT, v INTEGER, note TEXT, data TEXT, at TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(name,v))"
    )
    return db


def load(db, name: str, v: int = 0) -> Record:
    row = db.execute(
        "SELECT data FROM history WHERE name=? AND (?=0 OR v=?) ORDER BY v DESC LIMIT 1",
        (name, v, v),
    ).fetchone()
    return (
        json.loads(row[0])
        if row
        else {
            "name": name,
            "v": 0,
            "body": "",
            "rules": [],
            "rows": [],
            "dismissed": [],
        }
    )


def update(db, p: Record) -> Record:
    name = p["name"]
    if type(name) != str or not re.fullmatch(r"[\w .()-]{1,80}\.(md|txt)", name):
        raise ValueError("ファイル名は .md / .txt を使用してください")
    state = load(db, name)
    op = p["op"]
    if op == "read":
        return load(db, name, p.get("v", 0))
    if p["v"] != state["v"]:
        raise ValueError("版が更新されました。再読み込みしてください")
    v = state["v"] + 1
    if op in ("save", "preview", "run", "extract"):
        body = state["body"] if op == "run" else p["body"]
        if (
            type(body) != str
            or not body.strip()
            or len(body.encode()) > 65536
            or "\0" in body
            or len(body.splitlines()) > 100
            or any(len(l) > 600 for l in body.splitlines())
        ):
            raise ValueError("64 KB・100 行・各行 600 字以内で入力してください")
        if op == "extract":
            if not config()["enabled"]:
                raise ValueError()
            return {"draft": extract(body)}
        rules = parse(name, body, v)
        if not rules:
            raise ValueError("規則を入力してください")
        if op == "preview":
            return {"rules": rules}
        rows = run(rules, state["rows"])
        for row in rows:
            row.pop("model", None)
        state.update(
            body=body,
            rules=rules,
            rows=rows,
            dismissed=[] if body != state["body"] else state["dismissed"],
        )
    elif op == "expect":
        if p["decision"] not in ("deny", "allow", "escalate", "approve", None):
            raise ValueError()
        row = next(x for x in state["rows"] if x["id"] == p["id"])
        row["expected"] = p["decision"]
        row["regression"] = bool(p["decision"] and p["decision"] != row["decision"])
    elif op == "dismiss":
        if not any(x["id"] == p["id"] for x in state["rows"]):
            raise ValueError()
        if p["id"] not in state["dismissed"]:
            state["dismissed"].append(p["id"])
    elif op == "mutation":
        state["mutation"] = mutation(state["rules"], state["rows"])
    elif op in ("infer", "edge") and config()["enabled"]:
        row = next(x for x in state["rows"] if x["id"] == p["id"])
        prompt = {
            "action": row["action"],
            "facts": row["facts"],
            "scope": row["scope"],
            "policies": {r["id"]: r["source"]["text"] for r in state["rules"]},
        }
        if op == "edge":
            c = case(row["action"], row["scope"], edge(prompt), "semantic")
            if len(state["rows"]) >= 240:
                raise ValueError("生成上限に達しました")
            state["rows"] = run(state["rules"], state["rows"] + [c])
            row = next(x for x in state["rows"] if x["id"] == c["id"])
            prompt["facts"] = row["facts"]
        row["model"] = dict(provider=config(), **infer(prompt))
    else:
        raise ValueError()
    if op in ("save", "run", "edge"):
        state.pop("mutation", None)
    state["v"] = v
    db.execute(
        "INSERT INTO history(name,v,note,data) VALUES(?,?,?,?)",
        (name, v, op, json.dumps(state, ensure_ascii=False)),
    )
    return state


def api(p: Record) -> Record:
    db = connect()
    try:
        with db:
            if p["op"] == "init":
                if not db.execute("SELECT 1 FROM history").fetchone():
                    update(
                        db,
                        {
                            "name": "returns.md",
                            "v": 0,
                            "op": "save",
                            "body": samples["returns.md"],
                        },
                    )
                p = {
                    "op": "read",
                    "name": db.execute(
                        "SELECT name FROM history ORDER BY rowid DESC LIMIT 1"
                    ).fetchone()[0],
                }
            state = update(db, p)
            if p["op"] in ("preview", "extract"):
                return state
            docs = list(db.execute("SELECT name,max(v) FROM history GROUP BY name"))
            history = list(
                db.execute(
                    "SELECT v,note,at FROM history WHERE name=? ORDER BY v DESC LIMIT 50",
                    (p["name"],),
                )
            )
            manifest = Path("training/data/manifest.json")
            control = Path("benchmarks/control.json")
            reports = [json.loads(control.read_text())] if control.exists() else []
            for f in sorted(Path("benchmarks/results").glob("*.json"))[-10:]:
                result = json.loads(f.read_text())
                result.pop("rows", None)
                reports.append(result)
            return dict(
                **state,
                docs=docs,
                history=history,
                provider=config(),
                samples=samples,
                manifest=json.loads(manifest.read_text())
                if manifest.exists()
                else None,
                reports=reports,
            )
    finally:
        db.close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        mime = {
            "/": "text/html",
            "/app.js": "text/javascript",
            "/style.css": "text/css",
        }
        if self.path not in mime:
            return self.reply(404, b"{}")
        self.reply(
            200,
            Path(
                "web" + ("/index.html" if self.path == "/" else self.path)
            ).read_bytes(),
            mime[self.path],
        )

    def do_POST(self):
        try:
            host = self.headers.get("Host")
            address = self.server.server_address
            if not isinstance(address, tuple):
                raise TypeError()
            port = address[1]
            if (
                self.path != "/api"
                or host not in [f"localhost:{port}", f"127.0.0.1:{port}"]
                or self.headers.get("Origin") not in (None, "http://" + str(host))
                or self.headers.get("Content-Type") != "application/json"
            ):
                return self.reply(403, b"{}")
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 150000:
                raise ValueError()
            result = api(json.loads(self.rfile.read(size)))
            self.reply(200, json.dumps(result, ensure_ascii=False).encode())
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            StopIteration,
            sqlite3.Error,
            OSError,
            RecursionError,
            OverflowError,
            AttributeError,
        ) as e:
            msg = (
                str(e)
                if type(e) == ValueError and str(e) and str(e)[0] in "フ版6規生"
                else "入力・版・モデル接続または出力形式を確認してください"
            )
            self.reply(400, json.dumps({"error": msg}).encode())


if __name__ == "__main__":
    ThreadingHTTPServer(
        ("127.0.0.1", int(os.getenv("PORT", "8765"))), Handler
    ).serve_forever()
