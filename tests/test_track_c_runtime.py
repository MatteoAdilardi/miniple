import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train
from track_c_runtime import (
    TARGET_CE,
    RunTimer,
    is_target_reached,
    save_and_record_target,
    write_json_atomic,
)
from model import MiniPLEConfig


class TinyConfig(MiniPLEConfig):
    def __init__(self, **config):
        defaults = dict(n_layers=1, d_model=8, d_ff=16, n_heads=2, n_kv_heads=1,
                        head_dim=4, local_window=4, attention_pattern="G", ple_dim=4)
        super().__init__(**(defaults | config))


class TrackCRuntimeTests(unittest.TestCase):
    def _prepared_data(self, root):
        files = {
            "stage1_l2.bin": 49, "decay_l2.bin": 49, "decay_l3_qa.bin": 17,
            "decay_l3_style.bin": 17, "val_l2.bin": 9,
        }
        for i, (name, count) in enumerate(files.items()):
            np.arange(i * 100, i * 100 + count, dtype=np.uint16).tofile(root / name)
        tokenizer = b"tiny fixed tokenizer"
        (root / "tokenizer.json").write_bytes(tokenizer)
        metadata = {
            "format_version": 2, "vocab_size": 32768,
            "packing": {"split_documents_across_output_files": False},
            "tokenizer": {"sha256": hashlib.sha256(tokenizer).hexdigest()},
            "files": files, "stage1_tokens": 48, "decay_tokens": 16,
            "mix_start_tokens": 16,
            "curriculum": {
                "stable_l3_mix": dict(zip(
                    ("Ultra-FineWeb L2", "Ultra-FineWeb-L3 English QA Synthetic",
                     "Ultra-FineWeb-L3 English Multi-Style Synthetic"), (0.75, 0.125, 0.125))),
                "decay_l3_mix": dict(zip(
                    ("Ultra-FineWeb L2", "Ultra-FineWeb-L3 English QA Synthetic",
                     "Ultra-FineWeb-L3 English Multi-Style Synthetic"), (0.5, 0.25, 0.25))),
            },
        }
        (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    def _run_training(self, root, validation_ce):
        self._prepared_data(root)
        output = root / "run"
        loaders = []
        base_loader = train.MemmapTokenLoader

        class TrackingLoader(base_loader):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                loaders.append(self)

        argv = [
            "train.py", "--data-dir", str(root), "--out-dir", str(output),
            "--device", "cpu", "--dtype", "fp32", "--attn", "sdpa",
            "--loss-backend", "chunked", "--sampled-softmax", "off",
            "--micro-batch", "1", "--grad-accum", "1", "--seq-len", "4",
            "--stage1-tokens", "48", "--decay-tokens", "16",
            "--mix-start-tokens", "16", "--warmup-tokens", "4",
            "--eval-interval", "1", "--eval-sequences", "1",
            "--save-interval", "0", "--log-interval", "1",
        ]
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with patch.object(sys, "argv", argv), \
                    patch.object(train, "MiniPLEConfig", TinyConfig), \
                    patch.object(train, "MemmapTokenLoader", TrackingLoader), \
                    patch.object(train, "validate_prepared_data"), \
                    patch.object(train, "evaluate", return_value=validation_ce):
                train.main()
        finally:
            for loader in loaders:
                mmap = getattr(loader.tokens, "_mmap", None)
                if mmap is not None:
                    mmap.close()
            torch.set_num_threads(old_threads)
        return output

    def test_exact_target_qualifies_but_the_next_float_does_not(self):
        self.assertTrue(is_target_reached(TARGET_CE))
        self.assertFalse(is_target_reached(float.fromhex(TARGET_CE.hex()) + 1e-15))
        self.assertFalse(is_target_reached(float("nan")))

    def test_resume_timer_accumulates_active_segments_but_not_downtime(self):
        timer = RunTimer(started_at=100.0, previous_active_seconds=12.5)
        with patch("track_c_runtime.time.monotonic", return_value=109.0):
            self.assertEqual(timer.elapsed(), 21.5)
            self.assertEqual(timer.process_elapsed(), 9.0)

    def test_target_record_is_written_only_after_checkpoint_save(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "target.pt"
            result_path = root / "target.json"

            def save(path):
                path.write_bytes(b"checkpoint")

            result = save_and_record_target(
                save, checkpoint, result_path,
                {"validation_ce": TARGET_CE, "tokens": 123, "step": 7},
                elapsed=lambda: 42.25,
                checkpoint_sha256=lambda path: "test-sha256" if path == checkpoint else "",
            )
            self.assertEqual(result["time_to_target_seconds"], 42.25)
            self.assertEqual(result["checkpoint_sha256"], "test-sha256")
            self.assertEqual(json.loads(result_path.read_text()), result)
            self.assertTrue(checkpoint.exists())

    def test_checkpoint_save_failure_does_not_emit_target_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_path = root / "target.json"

            def fail(_path):
                raise OSError("disk full")

            with self.assertRaisesRegex(OSError, "disk full"):
                save_and_record_target(
                    fail, root / "target.pt", result_path,
                    {"validation_ce": TARGET_CE}, elapsed=lambda: 1.0,
                )
            self.assertFalse(result_path.exists())

    def test_json_write_failure_leaves_no_partial_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "target.json"
            with patch("track_c_runtime.os.replace", side_effect=OSError("rename failed")):
                with self.assertRaisesRegex(OSError, "rename failed"):
                    write_json_atomic(path, {"ok": True})
            self.assertFalse(path.exists())
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_training_saves_first_exact_qualifying_checkpoint(self):
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as directory:
            output = self._run_training(Path(directory), TARGET_CE)
            checkpoint = torch.load(output / "target.pt", map_location="cpu", weights_only=False)
            metadata = json.loads((output / "target.json").read_text(encoding="utf-8"))
            self.assertEqual(checkpoint["step"], 0)
            self.assertEqual(metadata["validation_ce"], TARGET_CE)
            self.assertEqual(metadata["tokens"], 4)
            self.assertEqual(metadata["optimizer_step"], 1)
            self.assertEqual(metadata["dataset_fingerprint"], checkpoint["schedule"]["data_fingerprint"])
            self.assertIn("environment", metadata)
            self.assertEqual(checkpoint["qualification"]["validation_ce"], TARGET_CE)
            self.assertEqual(metadata["checkpoint_sha256"], train.sha256_file(output / "target.pt"))
            events = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
            validation = next(event for event in events if event["event"] == "validation")
            self.assertNotIn("target_reached", validation)
            self.assertEqual(events[-1]["event"], "target_reached")

    def test_training_does_not_save_target_for_minimally_higher_ce(self):
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as directory:
            output = self._run_training(Path(directory), float.fromhex(TARGET_CE.hex()) + 1e-15)
            self.assertFalse((output / "target.pt").exists())
            self.assertFalse((output / "target.json").exists())
            events = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(events[-1]["event"], "complete")
            self.assertFalse(events[-1]["target_reached"])


if __name__ == "__main__":
    unittest.main()
