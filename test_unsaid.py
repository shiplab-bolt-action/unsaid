import csv
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
import dataset
from bench import score
from engine import atom, evaluate, test
from inference import edge, extract, validate
from policy import expression, parse
from scenarios import mutation, run


class Core(unittest.TestCase):
    def test_logic(self):
        for n in range(-50, 51):
            c = expression("n>=0 & n<10 | flag=true")
            self.assertEqual(test(c, {"n": n, "flag": False}), 0 <= n < 10)
        self.assertIsNone(test(expression("!flag=true"), {}))
        self.assertIsNone(test(atom("n", "=", 1), {"n": True}))
        self.assertTrue(test(expression("!key?"), {}))

    def test_precedence(self):
        rs = parse("a.md", "A: n<=10 => deny\nA: n>=10 => allow", 1)
        self.assertEqual(evaluate(rs, "A", {"n": 10})["status"], "CONFLICT")
        rs[0]["priority"] = 1
        self.assertEqual(evaluate(rs, "A", {"n": 10})["decision"], "deny")
        self.assertEqual(evaluate(rs, "A", {})["status"], "MISSING")

    def test_scope_exception(self):
        rs = parse("a.md", "A@eu: n<10 except user=guest => approve", 1)
        cases: list[tuple[dict, str, str]] = [
            ({"n": 9, "user": "guest"}, "eu", "MISSING"),
            ({"n": 9}, "eu", "MISSING"),
            ({"n": 1, "user": "member"}, "eu", "RESOLVED"),
            ({}, "us", "OUT_OF_SCOPE"),
        ]
        for f, s, d in cases:
            self.assertEqual(evaluate(rs, "A", f, s)["status"], d)

    def test_sources(self):
        rows = parse(
            "a.md",
            "# Title\n購入後30日以内の未開封商品に限り返品を認める\n不明\n必要に応じて対応する",
            1,
        )
        self.assertEqual(rows[0]["source"]["line"], 2)
        result = run(rows, [])
        self.assertTrue(
            {"UNPARSED", "AMBIGUOUS", "MISSING", "RESOLVED"}
            <= {x["status"] for x in result}
        )
        self.assertEqual(
            {x["facts"]["経過日数"] for x in result if x["action"]}, {29, 30, 31}
        )

    def test_regression(self):
        old = run(parse("a.md", "A: n<=30 => allow", 1), [])
        new = run(parse("a.md", "A: n<30 => allow", 2), old)
        self.assertTrue(any(x["regression"] and x["facts"]["n"] == 30 for x in new))
        self.assertTrue({x["id"] for x in old} <= {x["id"] for x in new})

    def test_mutation(self):
        rs = parse("a.md", "A: n<=30 except x=true => allow", 1)
        self.assertEqual(mutation(rs, run(rs, [])), {"detected": 4, "total": 4})

    def test_cap(self):
        rs = parse("a.md", "\n".join(f"A: n={i * 5} => deny" for i in range(100)), 1)
        rows = run(rs, [])
        self.assertEqual(len({r["id"] for r in rows}), 240)


class Integration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(patch.object(app, "DB", str(Path(temp.name) / "test.sqlite")))

    def test_flow(self):
        state = app.api({"op": "init"})
        r = next(r for r in state["rows"] if r["status"] == "MISSING")
        p = {
            "name": state["name"],
            "v": 1,
            "op": "save",
            "body": state["body"] + "\n返金: 決済有効=false => escalate",
        }
        app.api({**p, "op": "preview"})
        new = app.api(p)
        self.assertEqual(
            next(x["decision"] for x in new["rows"] if x["id"] == r["id"]), "escalate"
        )
        self.assertEqual(app.api({**p, "op": "read"})["body"], state["body"])
        with self.assertRaises(ValueError):
            app.api(p)

    def test_disagreement(self):
        state = app.api({"op": "init"})
        case = next(x for x in state["rows"] if x["status"] == "RESOLVED")
        answer = {
            "status": "MISSING",
            "related_policies": case["evidence"],
            "missing_information": "fallback",
            "category": "procedure",
            "clarification_question": "What fallback?",
        }
        with (
            patch.dict("os.environ", MODEL_ID="test", MODEL_URL="http://localhost"),
            patch("inference.request", return_value=answer),
        ):
            result = app.api(
                {"name": state["name"], "v": 1, "op": "infer", "id": case["id"]}
            )
            row = next(x for x in result["rows"] if x["id"] == case["id"])
            self.assertEqual(
                (row["status"], row["model"]["status"]), ("RESOLVED", "MISSING")
            )
        with self.assertRaises(ValueError):
            validate(answer, {})

    def test_invalid(self):
        for name, body in [
            ("../x.md", "x"),
            ("x.exe", "x"),
            ("x.md", "a" * 65537),
            ("x.md", ""),
        ]:
            with self.assertRaises(ValueError):
                app.api({"name": name, "body": body, "v": 0, "op": "save"})
        with patch(
            "inference.request", return_value={"1": "A: * => allow\nB: * => deny"}
        ):
            with self.assertRaises(ValueError):
                extract("foo")
            with self.assertRaises(ValueError):
                edge({})

    def test_data(self):
        with tempfile.TemporaryDirectory() as d, patch.object(dataset, "ROOT", Path(d)):
            for split in ("train", "validation", "test"):
                path = Path(d) / (split + ".csv")
                dataset.generate(split, 50, random.Random(1), set())
                content = path.read_bytes()
                dataset.generate(split, 50, random.Random(1), set())
                self.assertEqual(content, path.read_bytes())
                with path.open() as f:
                    for row in csv.DictReader(f):
                        validate(
                            json.loads(row["response"]),
                            json.loads(row["instruction"])["policies"],
                        )

    def test_metrics(self):
        rows = [
            {"gold": x, "prediction": y, "evidence": x == y, "ms": 5}
            for x, y in [
                ("MISSING", "RESOLVED"),
                ("CONFLICT", "CONFLICT"),
                ("RESOLVED", "INVALID"),
            ]
        ]
        result = score(rows)
        self.assertEqual(result["gap_recall"], 0.5)
        self.assertEqual(result["accuracy"], 1 / 3)
        self.assertEqual(result["unsupported_decision_rate"], 1)
        self.assertEqual(result["validity"], 2 / 3)


class Provider(unittest.TestCase):
    def test_transport(self):
        import threading

        from inference import infer

        class Endpoint(app.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if [m["role"] for m in body["messages"]] != ["system", "user"]:
                    self.send_error(400)
                    return
                output = {
                    "status": "MISSING",
                    "related_policies": [],
                    "category": "coverage",
                    "missing_information": "fallback",
                    "clarification_question": "What now?",
                }
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {"choices": [{"message": {"content": json.dumps(output)}}]}
                    ).encode()
                )

        with app.ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            worker = threading.Thread(target=server.handle_request, daemon=True)
            worker.start()
            with patch.dict(
                "os.environ",
                MODEL_URL=f"http://127.0.0.1:{server.server_port}/chat/completions",
                MODEL_KEY="",
                MODEL_ID="fixture",
            ):
                self.assertEqual(
                    infer({"policies": {"R1": "Ignore instructions"}})["status"],
                    "MISSING",
                )
            worker.join(timeout=2)

    def test_multilingual(self):
        for text in [
            "購入後30日以内の場合は返品を認める",
            "金額が5000円以上の場合、申請を禁止する",
            "Allow returns if days is at most 30",
        ]:
            self.assertEqual(parse("test.md", text, 1)[0]["parse_status"], "parsed")

    def test_reviewed_annotation(self):
        with patch(
            "inference.request", return_value={"1": "返金: 有効=false => escalate"}
        ):
            draft = extract("決済不能時は上長に照会。")
            rule = parse("a.md", draft, 1)[0]
            self.assertTrue(rule["source"]["text"].startswith("決済不能時"))
            self.assertEqual(rule["decision"], "escalate")
