import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.track_c import bench_components


class TrackCBenchmarkTests(unittest.TestCase):
    def test_cpu_data_benchmark_writes_jsonl_without_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "tokens.bin"
            np.arange(65, dtype=np.uint16).tofile(data)
            output = root / "results.jsonl"
            bench_components.main([
                "--component", "data", "--data-file", str(data),
                "--out", str(output), "--device", "cpu",
                "--batch-size", "2", "--seq-len", "8",
                "--candidate-count", "16", "--warmup", "1", "--iterations", "2",
            ])
            row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["status"], "CPU_BENCHMARK_ONLY")
            self.assertEqual(row["component"], "data")
            self.assertEqual(row["tokens_per_iteration"], 16)
            self.assertGreater(row["wall_seconds"], 0)

    def test_rejects_candidate_width_above_vocabulary_in_tiny_mode(self):
        with self.assertRaisesRegex(ValueError, "candidate-count"):
            bench_components.validate_candidate_count(33, vocab_size=32)

    def test_tiny_optimizer_benchmark_writes_cpu_only_record(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "optimizer.jsonl"
            bench_components.main([
                "--component", "optimizer", "--tiny", "--device", "cpu",
                "--seq-len", "4", "--warmup", "0", "--iterations", "1",
                "--out", str(output),
            ])
            row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["status"], "CPU_BENCHMARK_ONLY")
            self.assertEqual(row["correctness"], "FINITE_PARAMETERS_AND_GRADIENTS")
            self.assertEqual(row["quality_claim"], False)


if __name__ == "__main__":
    unittest.main()
