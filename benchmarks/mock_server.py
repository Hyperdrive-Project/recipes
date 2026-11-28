#!/usr/bin/env python3
"""Tiny OpenAI-compatible streaming mock server for CPU testing of bench.py / eval.py.

Standard library only (optionally uses benchmarks.textgen.ChatTokenizer for exact prompt_tokens).

Simulates:
  * prefill latency = prompt_tokens / --prefill-tok-s, decode steps of --step-ms
  * speculative decoding: per step, draft --draft-len tokens, accept each with prob --accept-prob until the
    first rejection, emit accepted + 1 tokens in ONE stream chunk (like vLLM / TRT-LLM)
  * ignore_eos / min_tokens (exact output length) unless --no-ignore-eos; natural "EOS" otherwise
  * reasoning: if chat_template_kwargs.enable_thinking is not False, the first ~25% of tokens are streamed
    as `reasoning_content` (template default is thinking ON, like the real chat template)
  * tool calls (first tool, required args filled with dummies), image parts (token estimate), logprobs
  * /metrics in vLLM Prometheus format (--flavor vllm), TRT-LLM JSON iteration stats drained per GET
    (--flavor trtllm), SGLang gauges (--flavor sglang) or 404 (--flavor none)

Run:  python benchmarks/mock_server.py --port 8011 [--tokenizer models/super-vl-nvfp4]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WORDS = ("the of and to in a is that for it as was with be by on not he this are or his from at which but "
         "have an they you were her she there one all we their been has would when if more no out so said what "
         "up its about into than them can only other new some could time these two may then do first any my now "
         "such like our over man me even most made after also did many before must through back years where much "
         "your way well down should because each just those people how too little state good very make world "
         "still own see men work long get here between both life being under never day same another know while "
         "last might us great old year off come since against go came right used take three").split()


class FixtureTokenizer:
    """One Unicode code point per token, shared only by the mock server and its test client."""
    path = "mock-codepoints-v1"

    def encode(self, text):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))

    def render(self, messages, template_kwargs=None, tools=None):
        return "".join(f"<{m['role']}>{m['content']}\n" for m in messages) + "<assistant>"

    def count_chat(self, messages, template_kwargs=None):
        return len(self.render(messages, template_kwargs))

    def chat_ids(self, messages, template_kwargs=None):
        return self.encode(self.render(messages, template_kwargs))


def mock_tokenizer(path):
    if path:
        from benchmarks.textgen import ChatTokenizer
        return ChatTokenizer(path)
    return FixtureTokenizer()


class MockState:
    """Shared counters + configuration."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()
        self.counters = {"drafts": 0, "draft_tokens": 0, "accepted": 0, "prompt_tokens": 0,
                         "generation_tokens": 0, "requests": 0}
        self.per_pos = [0] * max(1, args.draft_len)
        self.iter_stats: list[dict[str, Any]] = []
        self.iter_no = 0
        self.tok = mock_tokenizer(args.tokenizer)

    def count_prompt(self, body: dict[str, Any], chat: bool) -> int:
        if not chat:
            p = body.get("prompt", "")
            if isinstance(p, list) and p and isinstance(p[0], int):
                return len(p)
            if isinstance(p, list):
                p = "".join(map(str, p))
            return len(self.tok.encode(p)) if self.tok else max(1, len(str(p)) // 4)
        msgs = body.get("messages", [])
        n_img = 0
        text_msgs = []
        for m in msgs:
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for part in c:
                    if part.get("type") in ("image_url", "image", "input_image"):
                        n_img += 1
                    elif part.get("type") in ("text", "input_text"):
                        parts.append(part.get("text", ""))
                text_msgs.append({**m, "content": "".join(parts)})
            else:
                text_msgs.append(m)
        img_tokens = n_img * self.args.image_tokens
        if self.tok:
            kw = dict(body.get("chat_template_kwargs") or {})
            return self.tok.count_chat(text_msgs, kw) + img_tokens
        return max(1, sum(len(str(m.get("content", ""))) for m in text_msgs) // 4) + img_tokens


def _thinking(body: dict[str, Any]) -> bool:
    kw = body.get("chat_template_kwargs") or {}
    return kw.get("enable_thinking", True) is not False


def _seed_of(body: dict[str, Any]) -> int:
    key = json.dumps(body.get("messages") or body.get("prompt"), sort_keys=True)[:200000]
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)


class Handler(BaseHTTPRequestHandler):
    server_version = "HyperdriveMock/0.1"
    protocol_version = "HTTP/1.1"

    @property
    def st(self) -> MockState:
        return self.server.state  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        if self.st.args.verbose:
            super().log_message(fmt, *args)

    # ---------------------------------------------------------------- helpers
    def _send(self, code: int, payload: Any, ctype: str = "application/json") -> None:
        data = payload if isinstance(payload, bytes) else (
            payload.encode() if isinstance(payload, str) else json.dumps(payload).encode())
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _metrics(self) -> None:
        a = self.st.args
        c = self.st.counters
        model = a.model
        if a.flavor == "none":
            self._send(404, {"error": "no metrics"})
            return
        if a.flavor == "trtllm":
            with self.st.lock:
                items, self.st.iter_stats = self.st.iter_stats, []
            self._send(200, items)
            return
        if a.flavor == "sglang":
            mean_len = 1 + (c["accepted"] / c["drafts"]) if c["drafts"] else 0.0
            text = ("# HELP sglang:spec_accept_length The average acceptance length of speculative decoding.\n"
                    "# TYPE sglang:spec_accept_length gauge\n"
                    f'sglang:spec_accept_length{{model_name="{model}"}} {mean_len}\n'
                    f'sglang:prompt_tokens_total{{model_name="{model}"}} {c["prompt_tokens"]}\n'
                    f'sglang:generation_tokens_total{{model_name="{model}"}} {c["generation_tokens"]}\n')
            self._send(200, text, "text/plain; version=0.0.4")
            return
        lbl = f'engine="0",model_name="{model}"'
        lines = [
            "# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.",
            "# TYPE vllm:spec_decode_num_drafts_total counter",
            f"vllm:spec_decode_num_drafts_total{{{lbl}}} {float(c['drafts'])}",
            "# TYPE vllm:spec_decode_num_draft_tokens_total counter",
            f"vllm:spec_decode_num_draft_tokens_total{{{lbl}}} {float(c['draft_tokens'])}",
            "# TYPE vllm:spec_decode_num_accepted_tokens_total counter",
            f"vllm:spec_decode_num_accepted_tokens_total{{{lbl}}} {float(c['accepted'])}",
            "# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter",
        ]
        for i, v in enumerate(self.st.per_pos):
            lines.append(f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{{lbl},position="{i}"}} {float(v)}')
        lines += [
            "# TYPE vllm:prompt_tokens_total counter",
            f"vllm:prompt_tokens_total{{{lbl}}} {float(c['prompt_tokens'])}",
            "# TYPE vllm:generation_tokens_total counter",
            f"vllm:generation_tokens_total{{{lbl}}} {float(c['generation_tokens'])}",
            "# TYPE vllm:request_success_total counter",
            f'vllm:request_success_total{{{lbl},finished_reason="length"}} {float(c["requests"])}',
            "# TYPE vllm:kv_cache_usage_perc gauge",
            f"vllm:kv_cache_usage_perc{{{lbl}}} 0.0",
        ]
        self._send(200, "\n".join(lines) + "\n", "text/plain; version=0.0.4")

    # ---------------------------------------------------------------- GET
    def do_GET(self) -> None:  # noqa: N802
        a = self.st.args
        if self.path.startswith("/v1/models"):
            self._send(200, {"object": "list", "data": [{"id": a.model, "object": "model", "owned_by": "mock",
                                                         "max_model_len": 131072}]})
        elif self.path in ("/health", "/healthz"):
            self._send(200, {"status": "ok"})
        elif self.path == "/version":
            self._send(200, {"version": "mock-0.1"})
        elif self.path in ("/metrics", "/prometheus/metrics"):
            if self.path == "/prometheus/metrics" and a.flavor != "trtllm":
                self._send(404, {"error": "not found"})
            elif self.path == "/prometheus/metrics":
                self._send(200, f'trtllm_request_success_total{{model_name="{a.model}"}} '
                                f'{float(self.st.counters["requests"])}\n', "text/plain")
            else:
                self._metrics()
        else:
            self._send(404, {"error": "not found"})

    # ---------------------------------------------------------------- POST
    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": {"message": "bad json"}})
            return
        if self.path == "/v1/chat/completions":
            self._complete(body, chat=True)
        elif self.path == "/v1/completions":
            self._complete(body, chat=False)
        else:
            self._send(404, {"error": "not found"})

    def _plan(self, body: dict[str, Any], prompt_tokens: int) -> int:
        """Number of output tokens this request will produce."""
        a = self.st.args
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 256)
        honor = not a.no_ignore_eos and (body.get("ignore_eos") or int(body.get("min_tokens") or 0) >= max_tokens)
        if honor:
            return max_tokens
        rng = random.Random(_seed_of(body))
        natural = rng.randint(a.natural_min, a.natural_max)
        return min(max_tokens, max(int(body.get("min_tokens") or 0) if not a.no_ignore_eos else 0, natural))

    def _complete(self, body: dict[str, Any], chat: bool) -> None:
        a, st = self.st.args, self.st
        if a.fail_rate and random.random() < a.fail_rate:
            self._send(500, {"error": {"message": "mock injected failure"}})
            return
        prompt_tokens = st.count_prompt(body, chat)
        if prompt_tokens > a.max_model_len:
            self._send(400, {"error": {"message": f"prompt too long ({prompt_tokens} > {a.max_model_len})"}})
            return
        out_n = self._plan(body, prompt_tokens)
        temp = float(body.get("temperature", 1.0) or 0.0)
        seed = _seed_of(body) if temp == 0.0 else random.getrandbits(48)
        rng = random.Random(seed ^ a.noise_seed)
        words = [rng.choice(WORDS) for _ in range(out_n)]
        think = chat and _thinking(body)
        n_reason = int(out_n * 0.25) if think else 0
        want_lp = bool(body.get("logprobs")) if chat else body.get("logprobs") is not None
        tools = body.get("tools") or []
        tool_call = None
        if chat and tools and body.get("tool_choice", "auto") != "none":
            fn = tools[0].get("function", tools[0])
            props = (fn.get("parameters") or {}).get("properties") or {}
            req = (fn.get("parameters") or {}).get("required") or list(props)
            args = {}
            for k in req:
                t = (props.get(k) or {}).get("type", "string")
                enum = (props.get(k) or {}).get("enum")
                args[k] = enum[0] if enum else {"integer": 1, "number": 1.5, "boolean": True}.get(t, "x")
            tool_call = {"id": "call_mock0", "type": "function",
                         "function": {"name": fn.get("name"), "arguments": json.dumps(args)}}
        with st.lock:
            st.counters["prompt_tokens"] += prompt_tokens
            st.counters["requests"] += 1
        created = int(time.time())
        rid = "mock-" + hashlib.md5(str(random.random()).encode()).hexdigest()[:12]
        obj = "chat.completion" if chat else "text_completion"
        scale = a.time_scale
        time.sleep(prompt_tokens / a.prefill_tok_s * scale)

        # decode with simulated speculation
        steps: list[int] = []
        produced = 0
        while produced < out_n:
            k = a.draft_len
            acc = 0
            if k > 0:
                while acc < k and rng.random() < a.accept_prob:
                    acc += 1
            emit = min(acc + 1, out_n - produced)
            steps.append(emit)
            produced += emit
            with st.lock:
                if k > 0:
                    st.counters["drafts"] += 1
                    st.counters["draft_tokens"] += k
                    st.counters["accepted"] += acc
                    for i in range(acc):
                        st.per_pos[i] += 1
                st.iter_no += 1
                st.iter_stats.append({"iter": st.iter_no, "iterLatencyMS": a.step_ms, "numActiveRequests": 1,
                                      "specDecodingStats": {"numDraftTokens": k, "numAcceptedTokens": acc,
                                                            "numRequestsWithDraftTokens": 1 if k else 0,
                                                            "acceptanceLength": acc + 1, "iterLatencyMS": a.step_ms,
                                                            "draftOverhead": 0.1}} if k else
                                     {"iter": st.iter_no, "iterLatencyMS": a.step_ms, "numActiveRequests": 1})
                if len(st.iter_stats) > 5000:
                    st.iter_stats = st.iter_stats[-5000:]
                st.counters["generation_tokens"] += emit
        finish = "length" if out_n >= int(body.get("max_completion_tokens") or body.get("max_tokens") or 256) else "stop"
        if tool_call:
            finish = "tool_calls"
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": out_n, "total_tokens": prompt_tokens + out_n}

        def lp_entries(ws: list[str]) -> list[dict[str, Any]]:
            return [{"token": w + " ", "logprob": -0.01 * (len(w) % 7), "bytes": list((w + " ").encode()),
                     "top_logprobs": []} for w in ws]

        if not body.get("stream"):
            time.sleep(len(steps) * a.step_ms / 1000.0 * scale)
            reasoning = " ".join(words[:n_reason])
            content = " ".join(words[n_reason:]) + (" " if words[n_reason:] else "")
            if chat:
                msg: dict[str, Any] = {"role": "assistant", "content": None if tool_call else content}
                if think:
                    msg["reasoning_content"] = reasoning
                if tool_call:
                    msg["tool_calls"] = [tool_call]
                choice: dict[str, Any] = {"index": 0, "message": msg, "finish_reason": finish}
                if want_lp:
                    choice["logprobs"] = {"content": lp_entries(words[n_reason:])}
            else:
                choice = {"index": 0, "text": content, "finish_reason": finish}
            self._send(200, {"id": rid, "object": obj, "created": created, "model": a.model,
                             "choices": [choice], "usage": usage})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        obj_chunk = "chat.completion.chunk" if chat else "text_completion"

        def emit_chunk(choice: dict[str, Any], usage_: dict[str, Any] | None = None) -> None:
            d: dict[str, Any] = {"id": rid, "object": obj_chunk, "created": created, "model": a.model,
                                 "choices": [choice] if choice else []}
            if usage_ is not None:
                d["usage"] = usage_
            self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())
            self.wfile.flush()

        try:
            if chat:
                emit_chunk({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None})
            pos = 0
            for i, emit in enumerate(steps):
                time.sleep(a.step_ms / 1000.0 * scale)
                ws = words[pos:pos + emit]
                last = i == len(steps) - 1
                if chat:
                    delta: dict[str, Any] = {}
                    r_ws = ws[:max(0, n_reason - pos)]
                    c_ws = ws[len(r_ws):]
                    if r_ws:
                        delta["reasoning_content"] = " ".join(r_ws) + " "
                    if c_ws and not tool_call:
                        delta["content"] = " ".join(c_ws) + " "
                    if tool_call and last:
                        delta["tool_calls"] = [{"index": 0, **tool_call}]
                    if not delta and tool_call:
                        delta["content"] = ""
                    ch: dict[str, Any] = {"index": 0, "delta": delta, "finish_reason": finish if last else None}
                    if want_lp and c_ws:
                        ch["logprobs"] = {"content": lp_entries(c_ws)}
                else:
                    ch = {"index": 0, "text": " ".join(ws) + " ", "finish_reason": finish if last else None}
                emit_chunk(ch)
                pos += emit
            so = body.get("stream_options") or {}
            if so.get("include_usage") and not a.no_usage:
                emit_chunk({}, usage)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True


def make_server(args: argparse.Namespace) -> ThreadingHTTPServer:
    """Construct (not start) the mock server; used by bench.py --dry-run."""
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    srv.state = MockState(args)  # type: ignore[attr-defined]
    return srv


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--model", default="mock-nemotron")
    p.add_argument("--flavor", choices=["vllm", "trtllm", "sglang", "none"], default="vllm")
    p.add_argument("--tokenizer", default=None, help="tokenizer dir for exact prompt_tokens (optional)")
    p.add_argument("--prefill-tok-s", type=float, default=4000.0)
    p.add_argument("--step-ms", type=float, default=20.0, help="decode step latency")
    p.add_argument("--draft-len", type=int, default=3, help="0 disables speculation")
    p.add_argument("--accept-prob", type=float, default=0.7)
    p.add_argument("--time-scale", type=float, default=1.0, help="multiply all simulated latencies")
    p.add_argument("--natural-min", type=int, default=20)
    p.add_argument("--natural-max", type=int, default=120)
    p.add_argument("--no-ignore-eos", action="store_true", help="simulate a server that ignores ignore_eos/min_tokens")
    p.add_argument("--no-usage", action="store_true", help="simulate a server that never sends usage")
    p.add_argument("--image-tokens", type=int, default=768)
    p.add_argument("--max-model-len", type=int, default=131072)
    p.add_argument("--fail-rate", type=float, default=0.0)
    p.add_argument("--noise-seed", type=int, default=0, help="change greedy outputs (determinism-diff tests)")
    p.add_argument("--verbose", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    srv = make_server(args)
    print(f"mock server on http://{args.host}:{srv.server_address[1]} flavor={args.flavor}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
