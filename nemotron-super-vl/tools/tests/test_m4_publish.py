"""CPU-only tests of the converter's destination, checkpoint integrity and codec gates."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

script = Path(__file__).resolve().parents[1] / "m4_convert.py"
spec = importlib.util.spec_from_file_location("m4_convert", script)
m4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m4)


class CheckpointSafety(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.src = self.root / "src"
        self.dst = self.root / "dst"
        self.src.mkdir()
        (self.src / "shard").write_bytes(b"weights")
        self.identity = {"source_files": m4.source_fingerprint(self.src, content=True), "mode": "overlay"}
        self.generated = {"overlay"}

    def make_complete(self):
        self.dst.mkdir()
        (self.dst / "shard").symlink_to(self.src / "shard")
        overlay = self.dst / "overlay"
        overlay.write_bytes(b"encoded")
        marker = {"identity": self.identity, "products": {"overlay": m4.tree_fingerprint(overlay, content=True)}}
        (self.dst / m4.MARKER).write_text(json.dumps(marker))

    def validate(self):
        m4.validate_existing(self.dst, self.src, self.identity, self.generated)

    def test_overlapping_paths_and_existing_directory(self):
        alias = self.root / "alias"
        alias.symlink_to(self.src, target_is_directory=True)
        for dst in (self.src, self.root, self.src / "child", alias, alias / "child"):
            with self.subTest(dst=dst), self.assertRaises(ValueError):
                m4.checkpoint_paths(self.src, dst)
        self.dst.mkdir()
        (self.dst / "my-file").write_bytes(b"keep")
        with self.assertRaises(ValueError):
            m4.checkpoint_paths(self.src, self.dst)
        self.assertEqual((self.dst / "my-file").read_bytes(), b"keep")

    def test_complete_and_corrupt_product(self):
        self.make_complete()
        self.validate()
        (self.dst / "overlay").write_bytes(b"ENCODED")
        with self.assertRaises(ValueError):
            self.validate()

    def test_missing_product_or_unexpected_file(self):
        self.make_complete()
        (self.dst / "extra").touch()
        with self.assertRaises(ValueError):
            self.validate()
        (self.dst / "extra").unlink()
        (self.dst / "overlay").unlink()
        with self.assertRaises(ValueError):
            self.validate()

    def test_source_drift_and_link_substitution(self):
        self.make_complete()
        (self.src / "shard").write_bytes(b"WEIGHTS")
        current = dict(self.identity, source_files=m4.source_fingerprint(self.src, content=True))
        with self.assertRaises(ValueError):
            m4.validate_existing(self.dst, self.src, current, self.generated)
        (self.dst / "shard").unlink()
        (self.dst / "shard").write_bytes(b"weights")
        with self.assertRaises(ValueError):
            self.validate()

    def test_legacy_marker(self):
        self.make_complete()
        (self.dst / m4.MARKER).write_text('{"targets": ["a"], "mode": "overlay"}')
        with self.assertRaises(ValueError):
            self.validate()

    def test_no_replace_even_empty(self):
        staging = self.root / "stage"
        staging.mkdir()
        (staging / "content").write_text("complete")
        self.dst.mkdir()
        with self.assertRaises(FileExistsError):
            m4.publish_directory(staging, self.dst)
        self.assertEqual(list(self.dst.iterdir()), [])
        self.dst.rmdir()
        m4.publish_directory(staging, self.dst)
        self.assertFalse(staging.exists())
        self.assertEqual((self.dst / "content").read_text(), "complete")

    def test_exact_indexed_shard_set(self):
        wmap = {"tensor": "a.safetensors", "other": "b.safetensors"}
        self.assertEqual(m4.indexed_shards(wmap, ["a.safetensors", "b.safetensors", "config.json"]),
                         {"a.safetensors": {"tensor"}, "b.safetensors": {"other"}})
        for files in (["a.safetensors"], ["a.safetensors", "b.safetensors", "extra.safetensors"]):
            with self.assertRaises(ValueError):
                m4.indexed_shards(wmap, files)
        with self.assertRaises(ValueError):
            m4.indexed_shards({"x": "../outside.safetensors"}, [])

    def test_codec_fail_closed(self):
        m4.codec_gate(1.0, 1.0)
        for rt, trt in ((float("nan"), 1.0), (1.0, float("nan")), (float("inf"), 1.0), (0.90, 1.0), (1.0, 0.90)):
            with self.subTest(rt=rt, trt=trt), self.assertRaises(ValueError):
                m4.codec_gate(rt, trt)


if __name__ == "__main__":
    unittest.main()
