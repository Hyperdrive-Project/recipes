# FancyCake 48: static NVFP4 expert scales (Qwen Flash-Next on DGX Spark)

Kernel work by **FancyCake**, a forthcoming Hyperdrive project. Only the finished change ships here; the FancyCake tool
is not part of this repo. Overlay of
`vllm/model_executor/layers/quantization/nvfp4_csf.py` in `eugr/spark-vllm-b12x@sha256:03a95654…`.

FP4-Local stores its expert scales compressed. The launcher expands them after model load. Before using permanent scales, the overlay compares both scale tensors on every layer with the stock routed decoder across all experts. A mismatching layer retains its compressed scales and stock decode path. The Qwen launcher requires 48 verified layers to report FancyCake ready. `FANCYCAKE=0` selects the stock decoder.

### Archived Spark measurements

On November 2, 2026, with one user and MTP 3, the deferred-and-free configuration used by the recipe had **54.10 ms between streamed chunks versus 56.88 ms** in the stock summary (4.9% lower). Keeping the compressed weights instead gave 53.95 ms. The free configuration reduced the test server’s KV cache from 20.5 to 16.1 GiB. Prefill for a 26K prompt was 11.3 s stock and 10.8 s with deferred conversion. The archived verification checked layer 0 and reported zero differing bytes. The per-layer verifier in this checkout awaits a Spark rerun.

At temperature zero with reasoning on, the optimized and stock configurations scored 98/100 and 99/100 on GSM8K, 27/30 each on shared HumanEval items, and 17/20 each on tool calls. Both retrieved 3/3 needles at 30,850 actual prompt tokens. The optimized configuration also retrieved 3/3 at 49,906 tokens.

The five November 10 SparkBench throughput repeats used this configuration. [Throughput results](../README.md)

Source: vLLM (Apache-2.0, SPDX header kept); Hyperdrive changes are the `_hd_*` functions and `HYPERDRIVE_CSF_*` switches.
