"""Check the released adaptive-routing functions on CPU or CUDA, without model weights."""
import argparse
import logging
from pathlib import Path
import textwrap
from types import MethodType, SimpleNamespace

import torch


def patch_function(filename, name):
    """Load an added function verbatim so this check also works without a TRT-LLM install."""
    lines = (Path(__file__).resolve().parents[1] / "hyperdrive" / filename).read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("+") and
                 line[1:].lstrip().startswith(f"def {name}("))
    definition = lines[start][1:]
    indent = len(definition) - len(definition.lstrip())
    body = [definition]
    for line in lines[start + 1:]:
        if not line.startswith("+"):
            break
        code = line[1:]
        if code.strip() and len(code) - len(code.lstrip()) <= indent:
            break
        body.append(code)
    scope = {"torch": torch, "_NHD_ADAPTK": True, "_NHD_ADAPTK_ON": True,
             "_NHD_ADAPTK_LOGGED": True, "logger": logging.getLogger(__name__)}
    exec(textwrap.dedent("\n".join(body)), scope)
    return scope[name]


def verify(device):
    route = patch_function("03-modeling-F5-adaptk-hooks.diff", "_nhd_adaptk_rows")
    dflash = "01-drafter-smartdraft-prefixctx-dflash.diff"
    eligible = patch_function(dflash, "_nhd_can_truncate_verify")
    accept = patch_function(dflash, "sample_and_accept_draft_tokens")
    worker = SimpleNamespace(_nhd_vlen=torch.tensor([7, 1, 3], device=device),
                             _batch_to_slot=torch.tensor([0, 1, 2], device=device))
    worker._nhd_can_truncate_verify = MethodType(eligible, worker)
    worker._can_use_rejection_sampling = lambda s: s.use_rejection_sampling and not s.is_all_greedy_sample
    attn = SimpleNamespace(num_contexts=1, num_seqs=3)
    meta = SimpleNamespace(_dflash_worker=worker, runtime_draft_len=7, num_tokens=31, seq_lens=[15, 8, 8],
                           is_ragged_verify=False, enable_penalty=False, use_rejection_sampling=False,
                           is_all_greedy_sample=False)
    # Give every row a different router distribution, expert, logits, and greedy ID.
    # If an anchor reads a sibling's router row this scaffold must catch it.
    stock = torch.eye(32, device=device)
    rows = route(attn, meta, 32)
    wanted = list(range(15)) + [15, 16, 16, 16, 16, 16, 16, 16] + [23, 24, 25, 26, 26, 26, 26, 26] + [31]
    torch.testing.assert_close(rows, torch.tensor(wanted, device=device))
    candidate = stock.index_select(0, rows)
    draft = torch.stack((stock[15:22].argmax(1), stock[23:30].argmax(1)))
    worker._reshape_draft_tokens_for_accept = lambda *_: draft
    worker._reshape_logits_for_accept = lambda logits, *_: logits
    worker._accept_draft_tokens = lambda _, tokens, *args: tokens
    masked = accept(worker, candidate, attn, meta)
    for request, (anchor, length) in enumerate(((15, 1), (23, 3))):
        # The target row at the cutoff supplies the bonus token. It must also be exact.
        torch.testing.assert_close(stock[anchor:anchor + length + 1], candidate[anchor:anchor + length + 1])
        assert torch.equal(candidate[anchor:anchor + length + 1].argmax(1),
                           stock[anchor:anchor + length + 1].argmax(1))
        assert torch.equal(masked[request, :length], draft[request, :length])
        assert (masked[request, length:] == -1).all().item()
    for attr in ("enable_penalty", "use_rejection_sampling", "is_ragged_verify"):
        setattr(meta, attr, True)
        assert route(attn, meta, 32) is None, attr
        assert torch.equal(accept(worker, stock, attn, meta), draft), attr
        setattr(meta, attr, False)
    meta.seq_lens = [15, 1, 8]
    assert route(attn, meta, 32) is None
    meta.seq_lens = [15, 8, 8]
    assert route(attn, meta, 31).tolist() == wanted[:-1]
    assert route(attn, meta, 30) is None
    if device.type == "cuda":
        # Capture once, change live per-slot lengths, replay and compare the resulting map.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = route(attn, meta, 32)
        worker._nhd_vlen.copy_(torch.tensor([7, 5, 2], device=device))
        graph.replay()
        torch.testing.assert_close(captured, route(attn, meta, 32))
    # Pure prefill has no adaptive routing, including on a graph bucket.
    attn.num_contexts = attn.num_seqs
    assert route(attn, meta, 32) is None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    verify(torch.device(args.device))
    print(f"Adaptive routing, strict-acceptance mask, and live greedy-row checks passed on {args.device}.")
