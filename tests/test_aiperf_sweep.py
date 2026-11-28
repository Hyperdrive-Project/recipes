"""Exercise the real sweep entry point against a CPU-only AIPerf stand-in."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "nemotron-super-vl/scripts"
FAKE = '''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = sys.argv
def opt(key): return args[args.index("--" + key) + 1]
def metric(n): return {"avg": n}
def lengths(count, size): return {"count": count, "min": size, "max": size}
mode = os.environ.get("FAKE_MODE", "")
if mode == "exit": sys.exit(17)
n, c, isl, osl, seed = map(int, map(opt, ["request-count", "concurrency", "isl", "osl", "random-seed"]))
entries = int(opt("num-dataset-entries")) if "--num-dataset-entries" in args else n
point = {"is_complete": True, "was_cancelled": False, "error_summary": [],
         "request_error_rate": metric(0), "request_count": metric(n), "completed_request_count": metric(n),
         "run_info": {"random_seed": seed}, "input_config": {"datasets": [{"entries": entries}],
         "phases": [{"kind": "warmup", "requests": c}, {"kind": "profiling", "requests": n, "concurrency": c}],
         "models": {"items": [{"name": "nemotron-3.5-super-vl"}]}},
         "input_sequence_length": lengths(n, isl), "total_isl": metric(isl*n),
         "usage_completion_tokens": lengths(n, osl), "total_usage_completion_tokens": metric(n*osl),
         "output_token_throughput": metric(5+c)}
if mode == "short": point["usage_completion_tokens"]["min"] -= 1
if mode == "missing": del point["completed_request_count"]
if mode == "wrong_count": point["completed_request_count"] = metric(n-1)
if mode == "wrong_seed": point["run_info"]["random_seed"] += 1
if mode == "zero_rate": point["output_token_throughput"] = metric(0)
if mode == "warmonly": phase = "warmup"
else: phase = "profiling"
dst = Path(opt("artifact-dir")) / "profile_runs/run_0001/phases" / phase
dst.mkdir(parents=True)
(dst / "profile_export_aiperf.json").write_text(json.dumps(point))
'''


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        fake = self.dir / "aiperf"
        fake.write_text(FAKE)
        fake.chmod(0o755)

    def launch(self, dest, *mode, env=None):
        return subprocess.run([str(SCRIPTS / "aiperf_sweep.sh"), *mode, "128", "16", "2", str(dest)],
                              cwd=self.dir, text=True, capture_output=True,
                              env=dict(os.environ, PATH=str(self.dir)+os.pathsep+os.environ["PATH"], **(env or {})))

    def test_binary_exit_and_invalid_exports(self):
        for failure in ["exit", "short", "missing", "wrong_count", "wrong_seed", "zero_rate", "warmonly"]:
            dest = self.dir / failure
            with self.subTest(failure=failure):
                result = self.launch(dest, env={"FAKE_MODE": failure})
                self.assertEqual(result.returncode, 17 if failure == "exit" else 1, result.stderr)
                self.assertEqual(list(dest.glob("curve-*.json")), [])

    def test_headline_geometry_and_summary(self):
        dest = self.dir / "out"
        result = self.launch(dest, "--headline")
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(next(dest.glob("headline-*.json")).read_text())
        row, = summary["results"]
        self.assertEqual(row["burst_mean_tok_s"], 7)
        self.assertEqual(row["sustained_tok_s"], 7)
        self.assertEqual([p["requests"] for p in row["points"]], [2, 4, 4, 4, 16])
        self.assertEqual(len({p["seed"] for p in row["points"]}), 5)
        for point in row["points"]:
            args = shlex.split(Path(point["export_directory"] + ".cmd.txt").read_text())
            self.assertEqual(int(args[args.index("--num-dataset-entries")+1]), 2 + point["requests"])
            self.assertTrue(Path(args[args.index("--tokenizer")+1]).is_absolute())

    def test_legacy_curve_and_stale_export(self):
        dest = self.dir / "out"
        ok = self.launch(dest, env={"UNIQUE": "0"})
        self.assertEqual(ok.returncode, 0, ok.stderr)
        summary = next(dest.glob("curve-*.json"))
        self.assertFalse(json.loads(summary.read_text())["unique"])
        summary.unlink()  # Simulate a prior interrupted sweep with a completed point.
        stale = self.launch(dest)
        self.assertNotEqual(stale.returncode, 0)
        self.assertFalse(summary.exists())
        replay = self.launch(self.dir / "invalid", "--headline", env={"UNIQUE": "0"})
        self.assertNotEqual(replay.returncode, 0)


if __name__ == "__main__":
    unittest.main()
