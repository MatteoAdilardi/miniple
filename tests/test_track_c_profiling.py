from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import train

from track_c_profiling import (
    CudaEventTimer,
    create_profiler,
    profile_region,
    set_record_regions,
)


class TrackCProfilingTests(unittest.TestCase):
    def tearDown(self):
        set_record_regions(False)

    def test_disabled_profiler_is_none_and_does_not_synchronize_cuda(self):
        with patch.object(torch.cuda, "synchronize") as synchronize:
            self.assertIsNone(create_profiler(enabled=False, device=torch.device("cpu")))
        synchronize.assert_not_called()

    def test_enabled_cpu_profiler_records_named_regions(self):
        with tempfile.TemporaryDirectory() as directory:
            profiler = create_profiler(
                enabled=True, device=torch.device("cpu"),
                output_dir=Path(directory), wait=0, warmup=1, active=1, repeat=1,
            )
            set_record_regions(True)
            with profiler as active_profiler:
                with profile_region("track_c.test_region"):
                    torch.ones(2) + 1
                active_profiler.step()
                active_profiler.step()
            self.assertTrue(list(Path(directory).glob("*.json")))

    def test_cpu_profiler_rejects_nvtx(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            create_profiler(
                enabled=True, device=torch.device("cpu"),
                output_dir=Path("unused"), with_nvtx=True,
            )

    def test_cuda_event_timer_requires_cuda(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            CudaEventTimer(torch.device("cpu"))

    def test_training_profiler_is_opt_in_and_accepts_a_bounded_window(self):
        with patch.object(sys, "argv", ["train.py", "--data-dir", "unused"]):
            self.assertFalse(train.parse_args().profile)
        argv = ["train.py", "--data-dir", "unused", "--profile",
                "--profile-wait", "2", "--profile-warmup", "3",
                "--profile-active", "4", "--profile-repeat", "1"]
        with patch.object(sys, "argv", argv):
            args = train.parse_args()
        self.assertTrue(args.profile)
        self.assertEqual((args.profile_wait, args.profile_warmup,
                          args.profile_active, args.profile_repeat), (2, 3, 4, 1))


if __name__ == "__main__":
    unittest.main()
