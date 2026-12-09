"""Small, CPU-testable helpers for official Track C timing and qualification."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Callable


TARGET_CE = 3.0081611946225166


class RunTimer:
    """Accumulate active monotonic time across resumed process segments."""

    def __init__(self, started_at: float | None = None,
                 previous_active_seconds: float = 0.0):
        if not math.isfinite(previous_active_seconds) or previous_active_seconds < 0:
            raise ValueError("previous_active_seconds must be finite and nonnegative")
        self.started_at = time.monotonic() if started_at is None else float(started_at)
        if not math.isfinite(self.started_at):
            raise ValueError("started_at must be finite")
        self.previous_active_seconds = float(previous_active_seconds)

    def process_elapsed(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    def elapsed(self) -> float:
        return self.previous_active_seconds + self.process_elapsed()


def is_target_reached(validation_ce: float) -> bool:
    value = float(validation_ce)
    return math.isfinite(value) and value <= TARGET_CE


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_and_record_target(
    save_checkpoint: Callable[[Path], None],
    checkpoint_path: Path,
    result_path: Path,
    metadata: dict,
    *,
    elapsed: Callable[[], float],
    process_elapsed: Callable[[], float] | None = None,
    checkpoint_sha256: Callable[[Path], str] | None = None,
) -> dict:
    """Write a target checkpoint before publishing its qualifying record."""
    save_checkpoint(checkpoint_path)
    result = dict(metadata)
    result["checkpoint"] = str(checkpoint_path)
    result["time_to_target_seconds"] = float(elapsed())
    if process_elapsed is not None:
        result["process_elapsed_seconds"] = float(process_elapsed())
    if checkpoint_sha256 is not None:
        result["checkpoint_sha256"] = checkpoint_sha256(checkpoint_path)
    write_json_atomic(result_path, result)
    return result
