# Quality suite

Every Hyperdrive recipe has to pass the same quality gate before its speed counts. This suite runs against any
OpenAI-compatible server (TensorRT-LLM, vLLM, SGLang, Flare) and writes one JSON per run with per-item details.

```bash
python3 correctness/eval.py --label my-run --tasks math,code,tools --reasoning on             # measure this endpoint
python3 correctness/eval.py --label my-run --tasks math,code,tools,image,needle --base-url http://127.0.0.1:8000
python3 correctness/eval.py --dry-run                                                         # full pipeline against a mock server
```

| Task | What it checks | Pass rule |
|---|---|---|
| `math` | 50 GSM8K test problems ([`data/gsm8k_test_50.jsonl`](data/gsm8k_test_50.jsonl)) | exact numeric answer |
| `code` | 30 HumanEval problems ([`data/humaneval_30.jsonl`](data/humaneval_30.jsonl)) | generated code passes the tests in a sandbox (time and memory limits, no network) |
| `tools` | 11 hand-written function-calling cases | right tool name and JSON arguments |
| `image` | 8 procedurally drawn images (shapes, counting, digits, a word, a bar chart, position) | exact answer |
| `needle` | needle retrieval at 4K-32K prompt tokens, three depths | needle found |
| `determinism` | 8 fixed greedy prompts diffed token by token against a saved reference | identical tokens |

The datasets are pinned: exact revisions, indices and sha256s are in [`data/MANIFEST.json`](data/MANIFEST.json), and
[`data/regen.py`](data/regen.py) rebuilds them from the source datasets.

## Comparing a recipe with stock

Start the stock server, then capture a complete run. Switch to the candidate server using the same served model ID and rerun with that report as the baseline. A new run ID preserves each result.

```bash
python3 correctness/eval.py --label stock --tasks math,code,tools --reasoning on --run-id stock-v2
python3 correctness/eval.py --label candidate --tasks math,code,tools --reasoning on \
  --baseline correctness/results/stock-v2.json
```

A complete run without a baseline records `gate.status=measured`. A matched comparison passes when the number of correct answers holds or improves **in every task**. The report lists each previously correct answer lost and each new hit, including swaps at the same score. Selecting `determinism` also requires identical text and token sequences on every prompt. Needle items require the target, local tokenizer and server usage counts to agree.

Comparison checks the served model ID, reasoning and sampling settings, selected tasks, item IDs and denominators, and per-item hashes of the actual request and expected-answer fixture. Skips, transport or grader failures, and incomplete answers produce an invalid report. Incompatible workloads and regressions also exit nonzero. Capture a fresh stock report to compare older runs that lack these fingerprints. Each recipe's README and the recipe catalog retain its historical scores.

The public CLI runs the same three reasoning-on tasks with `./hyperdrive check --baseline correctness/results/stock-v2.json`.

Other checks:

- [`context_ladder.py`](context_ladder.py): needle retrieval one request at a time at growing prompt lengths (up to 120K).
- [`image_check.py`](image_check.py), [`mixed_image_text_check.py`](mixed_image_text_check.py): image understanding,
  and mixed image + text batches (catches vision regressions from text-only optimizations).
- [`lmeval_tasks/`](lmeval_tasks/): the lm-eval HumanEval task (all 164, reasoning on) used for the DGX Spark comparison.

Requirements: Python 3.10+, standard library only for most tasks; `transformers` for token-exact needle prompts and
the determinism check.

The HumanEval grader requires a working Linux bubblewrap installation with user namespaces, or a running Docker daemon with `python:3.12-alpine` available locally. For Docker, run `docker pull python:3.12-alpine` once. Each answer runs inside a fresh filesystem with network access disabled, a wall timeout and resource limits. An unavailable sandbox makes the evaluation incomplete. The mock dry-run uses an in-process HTTP server, Pillow for image fixtures, and a deterministic fixture tokenizer. It needs no checkpoint.
