"""Check F5 bit patterns and the single-sequence SSD against the pinned TensorRT-LLM operators on CUDA."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import torch


@torch.inference_mode()
def verify_f5():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hyperdrive"))
    from nhd_mk.norm_quant import norm_fp8
    from tensorrt_llm._torch.modules.rms_norm import RMSNorm

    norm = RMSNorm(hidden_size=4096, eps=1e-5, dtype=torch.bfloat16, device=torch.device("cuda"))
    norm.weight.copy_(torch.randn_like(norm.weight) * 0.5 + 1.0)
    cases = 0
    for rows in (1, 3, 8, 16, 128, 2048, 8192):
        for scale_value, input_gain, residual_gain in ((0.01, 1.0, 1.0), (0.0017, 0.05, 20.0)):
            scale = torch.tensor([scale_value], dtype=torch.float32, device="cuda")
            x = torch.randn(rows, 4096, dtype=torch.bfloat16, device="cuda") * input_gain
            residual = torch.randn_like(x) * residual_gain
            reference_norm, expected_residual = norm(x.clone(), residual.clone())
            expected, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(reference_norm, scale)
            actual, updated = norm_fp8(norm, x, residual.clone(), scale)
            torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)
            torch.testing.assert_close(updated.view(torch.int16), expected_residual.view(torch.int16), rtol=0, atol=0)
            cases += 1
    print(f"F5 matched stock FP8 and BF16 residual bits in {cases} cases.")


@torch.inference_mode()
def verify_ssd():
    from tensorrt_llm._torch.modules.mamba import ssd_combined as ssd
    from tensorrt_llm._torch.modules.mamba.mamba2_metadata import cu_seqlens_to_chunk_indices_offsets_triton

    def stock(*args, **kwargs):
        with patch.object(ssd, "NHD_SSD_FUSED_STATE", False), patch.object(ssd, "NHD_SSD_FUSED_SCAN", False):
            return ssd._mamba_chunk_scan_combined_fwd(*args, **kwargs)

    def fused(*args, **kwargs):
        with patch.object(ssd, "NHD_SSD_FUSED_SCAN", True):
            return ssd._mamba_chunk_scan_combined_fwd(*args, **kwargs)

    check_ssd_cases(stock, fused, cu_seqlens_to_chunk_indices_offsets_triton)


@torch.inference_mode()
def check_ssd_cases(stock_forward, fused_forward, chunk_metadata):
    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    def assert_same_bits(actual, expected):
        if actual.dtype != expected.dtype:
            raise AssertionError(f"SSD tensor types differ: {actual.dtype} vs {expected.dtype}")
        view_dtype = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32}[actual.dtype]
        torch.testing.assert_close(actual.view(view_dtype), expected.view(view_dtype), rtol=0, atol=0)

    cases = 0
    for tokens in (1, 128, 129, 511):
        chunk, heads, dim, groups, state_dim = 128, 4, 64, 2, 128
        x = rand(1, tokens, heads, dim)
        dt = rand(1, tokens, heads)
        A = -torch.rand(heads, dtype=torch.float32, device="cuda")
        B, C = [rand(1, tokens, groups, state_dim) for _ in range(2)]
        D = torch.randn(heads, dtype=torch.float32, device="cuda")
        idx = torch.zeros((1, tokens), dtype=torch.int32, device="cuda")
        cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
        for cached in (False, True):
            init = rand(1, heads, dim, state_dim).to(torch.float16) if cached else None
            ci, co = (chunk_metadata(cu, chunk, tokens, 0)
                      if cached else (None, None))
            kwargs = dict(D=D, initial_states=init, seq_idx=idx, cu_seqlens=cu, chunk_indices=ci,
                          chunk_offsets=co, dt_softplus=True, state_dtype=torch.float16)
            print(f"SSD tokens={tokens} cached={cached}", flush=True)
            expected = torch.empty_like(x)
            stock = stock_forward(x, dt, A, B, C, chunk, out=expected, **kwargs)
            actual = torch.empty_like(x)
            optimized = fused_forward(x, dt, A, B, C, chunk, out=actual, **kwargs)
            assert_same_bits(actual, expected)
            # Only the state entering the last chunk is used by the single-sequence consumer.
            for got, want in ((optimized[3][:, -1], stock[3][:, -1]),
                              (optimized[4], stock[4]), (optimized[5], stock[5])):
                assert_same_bits(got, want)
            states = optimized[3]
            one_state_bytes = heads * dim * state_dim * states.element_size()
            assert states.untyped_storage().nbytes() == one_state_bytes
            if tokens > chunk:
                assert states.stride(1) == 0
            cases += 1
    print(f"SSD outputs, final and continuation states matched stock in {cases} cases; scratch held one state.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("f5", "ssd", "all"), nargs="?", default="all")
    args = parser.parse_args()
    import tensorrt_llm
    if tensorrt_llm.__version__ != "1.4.0rc1" or not torch.cuda.is_available():
        sys.exit("This test requires the patched TRT-LLM 1.4.0rc1 environment with CUDA.")
    torch.manual_seed(20261128)
    if args.suite in ("f5", "all"):
        verify_f5()
    if args.suite in ("ssd", "all"):
        verify_ssd()
