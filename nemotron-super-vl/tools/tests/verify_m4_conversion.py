"""Exercise the converter end to end on CUDA with a tiny static-FP8 + NVFP4 checkpoint."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

script = Path(__file__).resolve().parents[1] / "m4_convert.py"
spec = importlib.util.spec_from_file_location("m4_convert", script)
m4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m4)


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("use a TensorRT-LLM 1.4.0rc1 CUDA environment")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "source"
        src.mkdir()
        target = "model.layers.0.mixer.in_proj"
        ref = "model.layers.1.mixer.reference"
        tensors = {
            target + ".weight": torch.ones(16, 16).to(torch.float8_e4m3fn),
            target + ".weight_scale": torch.ones(1),
            target + ".input_scale": torch.full((1,), 0.5),
            ref + ".weight": torch.full((16, 8), 0x77, dtype=torch.uint8),
            ref + ".weight_scale": torch.ones(16, 1).to(torch.float8_e4m3fn),
            ref + ".weight_scale_2": torch.ones(1),
            ref + ".input_scale": torch.ones(1),
        }
        shard = "model-00001-of-00001.safetensors"
        save_file(tensors, src / shard)
        wmap = {key: shard for key in tensors}
        (src / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": wmap, "metadata": {"total_size": sum(t.nbytes for t in tensors.values())}}))
        (src / "config.json").write_text(json.dumps(
            {"quantized_layers": {target: {"quant_algo": "FP8"}, ref: {"quant_algo": "NVFP4", "group_size": 16}}}))
        initial = m4.source_fingerprint(src, content=True)
        for mode in ("overlay", "full"):
            dst = root / mode
            args = SimpleNamespace(src=src, dst=dst, mode=mode, targets="in_proj", dry=False)
            m4.convert(args)
            marker = dst / ".m4done"
            before = marker.stat().st_ino
            m4.convert(args)
            assert marker.stat().st_ino == before
            output = load_file(dst / ("nhd-m4-overlay.st" if mode == "overlay" else shard))
            assert output[target + ".weight"].dtype == torch.uint8
            assert output[target + ".weight"].shape == (16, 8)
            assert output[target + ".weight_scale"].shape == (16, 1)
            assert torch.allclose(output[target + ".input_scale"], torch.tensor([0.5 / 6]))
            assert json.loads((dst / "config.json").read_text())["quantized_layers"][target]["quant_algo"] == "NVFP4"
            if mode == "full":
                index = json.loads((dst / "model.safetensors.index.json").read_text())
                assert index["metadata"]["total_size"] == sum(t.nbytes for t in output.values())
                assert set(index["weight_map"]) == set(output)
            assert m4.source_fingerprint(src, content=True) == initial
        print("Tiny GPU checkpoint passed full and overlay conversion, read-back and immutable retry.")


if __name__ == "__main__":
    run()
