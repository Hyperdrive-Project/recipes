"""CPU regression checks for static-scale verification and serving readiness."""
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
NEMOTRON = ROOT / "nemotron-super-vl"
BOLT = ROOT / "bolt-flare-voice"
OVERLAY = ROOT / "qwen-flash-next/fancycake-48/nvfp4_csf.py"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def overlay_functions(*names):
    # Exercise the shipping code without importing the CUDA-only vLLM image.
    tree = ast.parse(OVERLAY.read_text())
    funcs = [node for node in ast.walk(tree)
             if isinstance(node, ast.FunctionDef) and node.name in names]
    env = {}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(OVERLAY), "exec"), env)
    return env


class Buffer:
    dtype = "byte"
    device = "cpu"

    def __init__(self, value):
        self.value = value

    def view(self, dtype):
        return self

    def fill_(self, value):
        self.value = value


class ScaleTests(unittest.TestCase):
    def test_compare_both_buffers_for_every_layer(self):
        env = overlay_functions("_hd_expand_verified")
        ref = SimpleNamespace(first=SimpleNamespace(num_experts=2))
        def decode(ids, first, second):
            self.assertEqual(list(ids), [0, 1])
            first.fill_(3)
            second.fill_(4)
        ref.decode = decode
        impl = SimpleNamespace(nvfp4_csf=ref, w1_blockscale=Buffer(0), w2_blockscale=Buffer(0))
        prepared = SimpleNamespace(_impl=impl)
        backend = ModuleType("b12x.moe")
        backend.fused_moe = Mock()
        env["torch"] = SimpleNamespace(
            uint8="byte", int32="integer", full_like=lambda _, n: Buffer(n),
            arange=lambda n, **_: range(n), equal=lambda a, b: a.value == b.value)
        def expand(value):
            value._impl.w1_blockscale.fill_(3)
            value._impl.w2_blockscale.fill_(4 if valid else 5)
            return True
        backend.fused_moe.expand_scales.side_effect = expand
        with patch.dict(sys.modules, {"b12x": ModuleType("b12x"), "b12x.moe": backend}):
            for layer, valid in [(0, True), (1, False), (2, True)]:
                with self.subTest(layer=layer):
                    self.assertEqual(env["_hd_expand_verified"](prepared, layer), valid)
            backend.fused_moe.expand_scales.side_effect = lambda _: False
            self.assertFalse(env["_hd_expand_verified"](prepared, 3))

    def test_partial_conversion_is_a_recipe_failure(self):
        env = overlay_functions("_hd_materialize_static")
        layers = [(SimpleNamespace(layer_index=i, _hd_make_static=Mock(return_value=i != 1)),
                   object()) for i in range(3)]
        env.update(_HD_PENDING=layers.copy(), _HD_EXPECT_LAYERS=3, _HD_MIN_GIB=6,
                   _hd_mem_available_gib=lambda: 10, time=SimpleNamespace(perf_counter=lambda: 1),
                   torch=SimpleNamespace(no_grad=contextlib.nullcontext))
        with self.assertRaisesRegex(RuntimeError, "verified 2/3"):
            env["_hd_materialize_static"]()
        self.assertTrue(all(m._hd_make_static.call_count == 1 for m, _ in layers))
        layers[2][0].layer_index = 5
        env["_HD_PENDING"] = layers.copy()
        with self.assertRaisesRegex(RuntimeError, "expected layers 0..2"):
            env["_hd_materialize_static"]()
        self.assertTrue(all(m._hd_make_static.call_count == 1 for m, _ in layers))

    def test_partial_conversion_can_keep_stock_for_non_strict_experiments(self):
        env = overlay_functions("_hd_materialize_static")
        convert = Mock()
        env.update(_HD_PENDING=[(SimpleNamespace(layer_index=0, _hd_make_static=convert), object())],
                   _HD_EXPECT_LAYERS=0, _HD_MIN_GIB=6, _hd_mem_available_gib=lambda: 1,
                   time=SimpleNamespace(perf_counter=lambda: 1),
                   torch=SimpleNamespace(no_grad=contextlib.nullcontext))
        env["_hd_materialize_static"]()
        convert.assert_not_called()


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.probe = load_file("probe", ROOT / "scripts/check_endpoint.py")

    def test_model_identity_and_container_ownership(self):
        for owns, model, expected in [(False, "right", False), (True, "wrong", False),
                                      (True, "right", True)]:
            body = io.BytesIO(json.dumps({"data": [{"id": model}]}).encode())
            with self.subTest(owns=owns, model=model), patch.object(
                self.probe, "owns_listener", return_value=owns), patch.object(
                    self.probe.urllib.request, "urlopen", return_value=body) as fetch:
                self.assertEqual(self.probe.ready(8000, "right"), expected)
                self.assertEqual(fetch.called, owns)

    def test_port_conflict_aborts(self):
        sock = Mock()
        sock.bind.side_effect = OSError("address in use")
        with patch.object(socket, "socket", return_value=contextlib.nullcontext(sock)):
            with self.assertRaisesRegex(SystemExit, "Cannot start"):
                self.probe.check_port_available(8000)

    def test_namespace_owns_loopback_listener(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            (proc / "net").mkdir()
            (proc / "net/tcp").write_text(
                "header\n0: 0100007F:1F40 00000000:0000 0A 0:0 00:00 0 0 0 12345\n")
            (proc / "23/fd").mkdir(parents=True)
            with patch.object(self.probe, "Path", side_effect=lambda x: proc / x.removeprefix("/proc").lstrip("/")):
                self.assertFalse(self.probe.owns_listener(8000))
                (proc / "23/fd/4").symlink_to("socket:[12345]")
                self.assertTrue(self.probe.owns_listener(8000))

    def test_wait_stops_on_wrong_port_and_dead_container(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            docker = Path(tmp) / "docker"
            docker.write_text("#!/bin/sh\ncase \"$*\" in\n"
                              "*'{{.Id}}'*) echo pinned-container-id;;\n"
                              "*'{{.State.Running}}'*) echo \"$RUNNING\";;\n"
                              "*) exit 1;;\nesac\n")
            docker.chmod(0o755)
            for running, code in [("false", 2), ("true", 3)]:
                with self.subTest(running=running):
                    run = subprocess.run(["bash", str(NEMOTRON / "scripts/wait_ready.sh"),
                                          "0", "nhd-sglang"], capture_output=True, text=True,
                                         env=dict(os.environ, DOCKER=str(docker), RUNNING=running))
                    self.assertEqual(run.returncode, code, run.stderr)

    def test_qwen_launch_requires_both_complete_markers_from_new_container(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docker = root / "docker"
            docker.write_text("""#!/bin/sh
case "$1" in
  ps) exit 0 ;;
  run) echo new-container ;;
  inspect) test "$4" = new-container || exit 1; echo true ;;
  exec) test "$3" = new-container && test "$8" = qwen3.8-flash-next ;;
  logs) test "$2" = new-container || exit 1; echo "$MARKERS" ;;
  *) exit 1 ;;
esac
""")
            docker.chmod(0o755)
            # The host port checker has its own tests. Avoid binding a real port here.
            for name, code in [("python3", "0"), ("sleep", "1")]:
                tool = root / name
                tool.write_text("#!/bin/sh\nexit " + code + "\n")
                tool.chmod(0o755)
            verified = "HD_CSF defer_done verified=48/48 example"
            released = "HD_CSF defer_freed released=48/48 example"
            for mode, markers, success in [
                ("1", verified, False), ("1", released, False),
                ("1", verified + "\n" + released.replace("48/48", "47/48"), False),
                ("1", verified + "\n" + released, True), ("0", "", True),
            ]:
                with self.subTest(mode=mode, markers=markers):
                    env = dict(os.environ, DOCKER=str(docker), FANCYCAKE=mode, MARKERS=markers,
                               HOME=tmp, PATH=tmp + os.pathsep + os.environ["PATH"])
                    run = subprocess.run(["bash", str(ROOT / "qwen-flash-next/serve.sh")],
                                         env=env, capture_output=True, text=True)
                    self.assertEqual(run.returncode == 0, success, run.stderr)
                    self.assertEqual("ready:" in run.stdout, success)

    def test_persona_warmup_checks_a_different_first_question(self):
        warm = load_file("warm", BOLT / "serve/warm_prompt.py")
        for cached in [0, 127]:
            calls = []
            def respond(request, timeout):
                calls.append(json.loads(request.data))
                return io.BytesIO(json.dumps({"usage": {"prompt_tokens_details":
                                                        {"cached_tokens": cached}}}).encode())
            with self.subTest(cached=cached), patch.object(warm.urllib.request, "urlopen", side_effect=respond):
                if cached:
                    self.assertEqual(warm.warm("some persona", 8000), cached)
                else:
                    with self.assertRaisesRegex(RuntimeError, "prefix-cache"):
                        warm.warm("some persona", 8000)
                self.assertEqual([c["max_tokens"] for c in calls], [1, 1])
                self.assertEqual(calls[0]["messages"][0], calls[1]["messages"][0])
                self.assertNotEqual(calls[0]["messages"][1], calls[1]["messages"][1])


if __name__ == "__main__":
    unittest.main()
