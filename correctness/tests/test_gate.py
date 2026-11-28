import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from correctness import eval as E
from correctness import gate


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.answer = {"choices": [{"message": {"content": "ordinary answer"}, "finish_reason": "stop"}]}

    def evaluator(self):
        args = E.build_parser().parse_args(["--label", "test", "--no-lock"])
        with patch.object(E, "server_identity", return_value={"model_id": "fixture"}):
            return E.Evaluator(args, "http://fixture")

    def test_no_tool_can_only_pass_on_a_real_reply(self):
        ev = self.evaluator()
        for reply in ({}, {"choices": []}, {"choices": [3]}, {"choices": [{"message": {}}]},
                      {"choices": [{"message": {"content": "<think>still thinking"}}]},
                      {"choices": [{"message": {"content": "ok"}, "finish_reason": "tool_calls"}]}, self.answer):
            with (self.subTest(reply=reply), patch.object(E.T, "TOOL_CASES", [E.T.TOOL_CASES[-1]]),
                  patch.object(E, "http_post_json", return_value=reply)):
                result = ev.task_tools()
                self.assertEqual(result["correct"], int(reply == self.answer))
                self.assertEqual(result["errors"], int(reply != self.answer))
        with (patch.object(E.T, "TOOL_CASES", [E.T.TOOL_CASES[-1]]),
              patch.object(E, "http_post_json", side_effect=OSError("offline"))):
            self.assertEqual(ev.task_tools()["correct"], 0)

    def test_report_publication_preserves_evidence(self):
        path = self.root / "fixed.json"
        gate.write_json(path, {"first": True})
        with self.assertRaises(FileExistsError):
            gate.write_json(path, {"second": True})
        self.assertEqual(json.loads(path.read_text()), {"first": True})
        with self.assertRaises(ValueError):
            gate.write_json(path, {"bad": float("nan")}, overwrite=True)
        self.assertEqual(list(self.root.iterdir()), [path])
        gate.write_json(path, {"new": True}, overwrite=True)
        self.assertEqual(json.loads(path.read_text()), {"new": True})

    def test_infrastructure_error(self):
        ev = self.evaluator()
        ev.args.limit = 1
        with (patch.object(E, "http_post_json", return_value=self.answer),
              patch.object(E.G, "run_sandboxed", return_value={"status": "infrastructure-error", "stderr_tail": "missing runtime"})):
            self.assertEqual(ev.task_code()["errors"], 1)

    def test_needle_requires_local_and_server_counts(self):
        ev = self.evaluator()
        ev.args.limit = 1
        ev._tok = object()
        exact_prompt = {"messages": [], "exact": True, "prompt_tokens": 4096}
        with (patch("benchmarks.textgen.build_exact_prompt", return_value=exact_prompt),
              patch.object(E, "http_post_json", return_value=dict(self.answer, usage={"prompt_tokens": 4095}))):
            result = ev.task_needle()
        self.assertEqual((result["correct"], result["errors"]), (0, 1))

    def report(self):
        item = {"id": "x", "correct": True, "request_sha256": gate.fingerprint("request"),
                "case_sha256": gate.fingerprint("gold")}
        return {"schema": E.SCHEMA, "tasks": {"math": {"n": 1, "correct": 1, "accuracy": 1.0, "items": [item]}},
                "requested_tasks": ["math"], "server": {"model_id": "model"}, "dry_run": False,
                "sampling": {"seed": 1}, "run_id": "baseline", "reasoning_mode": "on", "gate": {"status": "measured"}}

    def test_compare(self):
        base = self.report()
        path = self.root / "baseline.json"
        path.write_text(json.dumps(base))
        candidate = copy.deepcopy(base)
        self.assertEqual(gate.compare(candidate)["status"], "measured")
        self.assertEqual(gate.compare(candidate, path)["status"], "passed")
        task = candidate["tasks"]["math"]
        task["items"][0]["correct"] = False
        task.update(correct=0, accuracy=0.0)
        self.assertEqual(gate.compare(candidate, path)["status"], "regressed")
        for key in ("id", "case_sha256", "request_sha256"):
            changed = copy.deepcopy(candidate)
            changed["tasks"]["math"]["items"][0][key] = gate.fingerprint("different")
            self.assertEqual(gate.compare(changed, path)["status"], "incomparable")
        candidate["server"]["model_id"] = "other"
        self.assertEqual(gate.compare(candidate, path)["status"], "incomparable")

    def test_invalid_baseline_and_incomplete_denominators(self):
        candidate = self.report()
        for change in ({"n": 0}, {"skipped": "missing tokenizer"}, {"accuracy": 0.0}):
            trial = copy.deepcopy(candidate)
            trial["tasks"]["math"].update(change)
            self.assertEqual(gate.compare(trial)["status"], "invalid")
        self.assertEqual(gate.compare(candidate, self.root / "missing")["status"], "incomparable")

    def test_cli_saves_invalid_endpoint_report_and_fails(self):
        with (patch.object(E, "server_identity", return_value={"error": "offline"}),
              patch.object(sys, "argv", ["eval.py", "--no-lock", "--label", "demo", "--run-id", "broken",
                                         "--out-dir", str(self.root), "--tasks", "tools"]),
              redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised):
            E.main()
        self.assertEqual(raised.exception.code, 1)
        self.assertEqual(json.loads((self.root / "broken.json").read_text())["gate"]["status"], "invalid")

    def test_cli_saves_regression_and_fails(self):
        args = ["eval.py", "--no-lock", "--label", "test", "--tasks", "tools", "--out-dir", str(self.root)]
        game = {"id": "tool", "prompt": "call f", "tools": [], "expect": {"name": "f", "args": {}}}
        good = {"choices": [{"message": {"content": "<tool_call><function=f></function></tool_call>"}}]}
        with (patch.object(E, "server_identity", return_value={"model_id": "fixture"}),
              patch.object(E.T, "TOOL_CASES", [game]), redirect_stdout(io.StringIO())):
            # Give the server-adapted path a real tool schema.
            game["tools"] = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
            good["choices"][0]["message"] = {"tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}
            with patch.object(sys, "argv", args + ["--run-id", "stock"]), patch.object(E, "http_post_json", return_value=good):
                E.main()
            baseline = self.root / "stock.json"
            self.assertEqual(json.loads(baseline.read_text())["gate"]["status"], "measured")
            with (patch.object(sys, "argv", args + ["--run-id", "candidate", "--baseline", str(baseline)]),
                  patch.object(E, "http_post_json", return_value=self.answer), self.assertRaises(SystemExit)):
                E.main()
        self.assertEqual(json.loads((self.root / "candidate.json").read_text())["gate"]["status"], "regressed")


if __name__ == "__main__":
    unittest.main()
