"""Run the pinned Triton SSD versus the recipe on CUDA, without importing TRT-LLM or FlashInfer.

Pass the stock rc1 and patched mamba module directories (see docs/PATCHES.md).
"""
import argparse
import ast
import hashlib
import importlib
from pathlib import Path
import sys
import types

import torch
from einops import rearrange

from verify_nemotron_kernels import check_ssd_cases

# TensorRT-LLM 0372799d1543ef5920c1318b829cf127800dbcb9, LF-normalized digests.
STOCK = {
    "mamba2_metadata": "a30d3229e056ebcc8e4d54cf232a688d5351135280d778bfb3abbfb864de4bc5",
    "softplus": "e08789d652cb1ab2a0f2dcfaf8db826880313907b35df5e6cc6af6c3053b8a47",
    "ssd_bmm": "0716587b0834023bcb538a2824a18b57329987350d6820115f925664b0375ee8",
    "ssd_chunk_scan": "802eebb88f0cb40349f8cc1ae71aeb36f3d84a480431a009dcbc9e622683ead5",
    "ssd_chunk_state": "db38915f2fa844b95e7037b00986518b6b2743a5a6ac007f55f34eb5b574983b",
    "ssd_combined": "5247cf7bdbb8d7d10d980b95bd4586fa370769b3df73b0c051473858e468a788",
    "ssd_state_passing": "089044df0d185a354692937bdbd039c459685814d9b796a120e72e06296ae301",
}


def load_functions(path, names, namespace):
    # Import just the orchestration functions. All actual Triton kernels below load as modules from disk.
    tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in tree.body} != set(names):
        raise ValueError(f"missing SSD functions in {path}")
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


def module_dir(name, path):
    package = types.ModuleType(name)
    package.__path__ = [str(path.resolve())]
    sys.modules[name] = package
    return name


def run(stock, candidate):
    for name, expected in STOCK.items():
        data = (stock / f"{name}.py").read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"stock {name} does not match the pinned rc1 commit")
    stock_name = module_dir("rc1_ssd", stock)
    candidate_name = module_dir("candidate_ssd", candidate)
    ns = {"torch": torch, "rearrange": rearrange, "__package__": stock_name}
    for module, names in {"ssd_bmm": ["_bmm_chunk_fwd"], "ssd_chunk_scan": ["_chunk_scan_fwd"],
                          "ssd_chunk_state": ["_chunk_cumsum_fwd", "_chunk_state_fwd", "chunk_state_varlen"],
                          "ssd_state_passing": ["_state_passing_fwd"]}.items():
        mod = importlib.import_module(f"{stock_name}.{module}")
        ns.update({name: getattr(mod, name) for name in names})
    forward = "_mamba_chunk_scan_combined_fwd"
    stock_ops = load_functions(stock / "ssd_combined.py", ["is_int_pow_2", forward], dict(ns))
    candidate_ops = load_functions(candidate / "ssd_combined.py", ["is_int_pow_2", forward, "_chunk_state_and_passing_rc1"],
                                   dict(ns, __package__=candidate_name, NHD_SSD_FUSED_STATE=False, NHD_SSD_FUSED_SCAN=True))
    metadata = load_functions(stock / "mamba2_metadata.py", ["cu_seqlens_to_chunk_indices_offsets_triton"],
                              dict(ns, Tuple=tuple))
    check_ssd_cases(stock_ops[forward], candidate_ops[forward], metadata["cu_seqlens_to_chunk_indices_offsets_triton"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    import triton
    if not torch.cuda.is_available():
        sys.exit("CUDA is required for the SSD kernel parity suite.")
    print(f"torch={torch.__version__} triton={triton.__version__} GPU={torch.cuda.get_device_name()}", flush=True)
    torch.manual_seed(20261128)
    run(args.stock, args.candidate)
