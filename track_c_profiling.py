"""Optional profiler setup and named regions for Track C diagnostics."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import torch


_RECORD_REGIONS = False


def set_record_regions(enabled: bool) -> None:
    global _RECORD_REGIONS
    _RECORD_REGIONS = bool(enabled)


def profile_region(name: str):
    return torch.profiler.record_function(name) if _RECORD_REGIONS else nullcontext()


def create_profiler(
    *,
    enabled: bool,
    device: torch.device,
    output_dir: Path | None = None,
    wait: int = 1,
    warmup: int = 1,
    active: int = 2,
    repeat: int = 1,
    record_shapes: bool = False,
    profile_memory: bool = False,
    with_stack: bool = False,
    with_nvtx: bool = False,
):
    if not enabled:
        return None
    if wait < 0 or warmup < 0 or active < 1 or repeat < 0:
        raise ValueError("profiler wait/warmup/repeat must be nonnegative and active must be positive")
    if with_nvtx and device.type != "cuda":
        raise ValueError("NVTX profiling requires CUDA; record_function is available on CPU")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA profiler requested but CUDA is unavailable")
    output_dir = Path("runs/track_c_profiler") if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    return torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=repeat),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(output_dir)),
        record_shapes=record_shapes,
        profile_memory=profile_memory,
        with_stack=with_stack,
        with_flops=False,
        with_modules=False,
    )


def nvtx_context(enabled: bool, device: torch.device):
    if not enabled:
        return nullcontext()
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("NVTX profiling requires an available CUDA device")
    return torch.autograd.profiler.emit_nvtx()


class CudaEventTimer:
    """One opt-in CUDA event span; elapsed_ms synchronizes only its end event."""

    def __init__(self, device: torch.device):
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("CUDA event timing requires an available CUDA device")
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.started = False

    def __enter__(self):
        self.start.record()
        self.started = True
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.end.record()

    def elapsed_ms(self) -> float:
        if not self.started:
            raise RuntimeError("CUDA event timer has not been started")
        self.end.synchronize()
        return self.start.elapsed_time(self.end)
