"""Small reproducible component benchmarks; GPU results require an explicit CUDA run."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sampled_softmax import CandidateBuilder


def validate_candidate_count(candidate_count: int, vocab_size: int) -> None:
    if not 1 <= candidate_count <= vocab_size:
        raise ValueError(f"--candidate-count must be in [1, {vocab_size}]")


def _device(value: str):
    if value == "cpu":
        return "cpu"
    import torch
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = torch.device(value)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return result


def _config(args: argparse.Namespace):
    from model import MiniPLEConfig
    if args.tiny:
        return MiniPLEConfig(vocab_size=128, max_seq_len=args.seq_len, n_layers=2,
            d_model=32, d_ff=64, n_heads=4, n_kv_heads=2, head_dim=8,
            local_window=min(8, args.seq_len), attention_pattern="GL",
            ple_dim=8, attn_backend="sdpa", loss_backend=args.backend,
            ce_chunk_size=32, ple_mode=args.ple_mode)
    return MiniPLEConfig(max_seq_len=args.seq_len, loss_backend=args.backend,
                         ple_mode=args.ple_mode)


def _timed(fn, device, warmup: int, iterations: int) -> tuple[float, float, float | None]:
    import torch
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    if device.type == "cuda":
        end_event.record()
        torch.cuda.synchronize(device)
        device_ms = start_event.elapsed_time(end_event)
    else:
        device_ms = None
    return (time.perf_counter() - start,
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            device_ms)


def _write(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")


def _run(args: argparse.Namespace, device: torch.device) -> list[dict]:
    rows = []
    if args.component == "data":
        if args.data_file is None:
            raise ValueError("--data-file is required for --component data")
        tokens = np.memmap(args.data_file, dtype=np.uint16, mode="r")
        need = args.batch_size * args.seq_len + 1
        if len(tokens) < need:
            raise ValueError(f"{args.data_file} has only {len(tokens)} tokens; need >= {need}")
        vocab_size = args.vocab_size
        validate_candidate_count(args.candidate_count, vocab_size)
        builder = CandidateBuilder(vocab_size, candidate_counts=(args.candidate_count,))
        pos = 0
        def iteration():
            nonlocal pos
            chunk = np.array(tokens[pos:pos + need], dtype=np.int64, copy=True)
            pos += args.batch_size * args.seq_len
            if pos + need > len(tokens):
                pos = 0
            targets = chunk[1:].reshape(args.batch_size, args.seq_len)
            return builder.build(args.candidate_count, targets)
        for _ in range(args.warmup):
            iteration()
        start = time.perf_counter()
        for _ in range(args.iterations):
            iteration()
        elapsed = time.perf_counter() - start
        rows.append({"component": "data", "status": "CPU_BENCHMARK_ONLY", "device": "cpu",
            "iterations": args.iterations, "wall_seconds": elapsed,
            "seconds_per_iteration": elapsed / args.iterations,
            "tokens_per_iteration": args.batch_size * args.seq_len,
            "candidate_count": args.candidate_count, "data_position": pos,
            "candidate_state": builder.state_dict(), "seed": args.seed})
        tokens._mmap.close()
        return rows

    import torch
    from model import MiniPLE
    from muon import MuonAdamW
    cfg = _config(args)
    status = "GPU_BENCHMARK_PASSED" if device.type == "cuda" else "CPU_BENCHMARK_ONLY"
    if device.type == "cuda":
        cfg.attn_backend = "auto"
    if args.component in {"ple", "loss", "microbatch", "optimizer"}:
        geometries = [(args.batch_size, args.accumulation)]
        if args.component == "microbatch":
            geometries = [(m, a) for m, a in ((5,16),(10,8),(16,5),(20,4),(40,2),(80,1))]
        if args.component == "optimizer":
            geometries = [(1, 1)]
        for batch, accumulation in geometries:
            setup_started = time.perf_counter()
            try:
                model = MiniPLE(cfg).to(device)
                optimizer = None
                if args.component == "optimizer":
                    optimizer = MuonAdamW(
                        model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1,
                        betas=(0.9, 0.95), momentum=0.95, ns_steps=5,
                        compile_ns=(args.optimizer_compile_ns and device.type == "cuda"),
                    )
                    for parameter in model.parameters():
                        parameter.grad = torch.randn_like(parameter)
                    candidate_ids = ids = targets = candidate_targets = None
                else:
                    if args.compile_mode != "eager":
                        model = torch.compile(model, mode=args.compile_mode)
                    validate_candidate_count(args.candidate_count, cfg.vocab_size)
                    candidate_ids = torch.arange(args.candidate_count, device=device)
                    ids = torch.arange(batch * args.seq_len, device=device).reshape(batch, args.seq_len) % args.candidate_count
                    targets = (ids + 1) % args.candidate_count
                    candidate_targets = targets.reshape(-1)
            except (torch.cuda.OutOfMemoryError, MemoryError) as error:
                rows.append({"component": args.component, "status": "OOM", "device": str(device),
                    "batch_size": batch, "sequence_length": args.seq_len, "error": str(error)})
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            def iteration():
                if optimizer is not None:
                    optimizer.step()
                    return None
                model.zero_grad(set_to_none=True)
                final_loss = None
                for _ in range(accumulation):
                    with torch.autocast(
                        device.type, dtype=torch.bfloat16,
                        enabled=(args.dtype == "bf16"),
                    ):
                        if args.component == "ple":
                            hidden = model._decoder(ids)
                            loss = hidden.float().square().mean()
                        else:
                            loss = model(ids, targets, sampled_candidates=candidate_ids,
                                         sampled_targets=candidate_targets)
                    (loss / accumulation).backward()
                    final_loss = loss.detach()
                return final_loss
            try:
                if args.component != "optimizer" and not torch.equal(candidate_ids[candidate_targets], targets.reshape(-1)):
                    raise RuntimeError("synthetic candidate target mapping is inconsistent")
                setup_seconds = time.perf_counter() - setup_started
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                first_started = time.perf_counter()
                first_loss = iteration()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                first_call_seconds = time.perf_counter() - first_started
                finite_loss = (first_loss is None or bool(torch.isfinite(first_loss).all().item()))
                finite_gradients = all(
                    parameter.grad is None or bool(torch.isfinite(parameter.grad).all().item())
                    for parameter in model.parameters()
                )
                finite_parameters = all(bool(torch.isfinite(parameter).all().item())
                                        for parameter in model.parameters())
                if not finite_loss or not finite_gradients or not finite_parameters:
                    rows.append({"component": args.component, "status": "NUMERICAL_FAILURE",
                        "device": str(device), "batch_size": batch,
                        "sequence_length": args.seq_len, "finite_loss": finite_loss,
                        "finite_gradients": finite_gradients,
                        "finite_parameters": finite_parameters})
                    continue
                elapsed, allocated, cuda_event_ms = _timed(iteration, device, args.warmup, args.iterations)
                rows.append({"component": args.component, "status": status, "device": str(device),
                    "batch_size": batch, "sequence_length": args.seq_len,
                    "gradient_accumulation": accumulation,
                    "effective_tokens_per_update": None if args.component == "optimizer" else batch * args.seq_len * accumulation,
                    "candidate_count": None if args.component == "optimizer" else args.candidate_count,
                    "backend": None if args.component == "optimizer" else args.backend,
                    "ple_mode": None if args.component == "optimizer" else args.ple_mode,
                    "dtype": "fp32 master; BF16 Newton-Schulz on CUDA" if args.component == "optimizer" else args.dtype,
                    "compile_mode": args.compile_mode,
                    "optimizer_compile_ns": args.optimizer_compile_ns,
                    "setup_seconds": setup_seconds, "first_call_seconds": first_call_seconds,
                    "iterations": args.iterations,
                    "wall_seconds": elapsed, "seconds_per_iteration": elapsed / args.iterations,
                    "cuda_event_total_ms": cuda_event_ms,
                    "cuda_event_ms_per_iteration": cuda_event_ms / args.iterations if cuda_event_ms is not None else None,
                    "peak_allocated_bytes": allocated,
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
                    "seed": args.seed,
                    "correctness": ("FINITE_PARAMETERS_AND_GRADIENTS" if args.component == "optimizer"
                                    else "FINITE_LOSS_AND_GRADIENTS"),
                    "quality_claim": False})
            except (torch.cuda.OutOfMemoryError, MemoryError) as error:
                rows.append({"component": args.component, "status": "OOM", "device": str(device),
                    "batch_size": batch, "sequence_length": args.seq_len, "error": str(error)})
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            finally:
                del model, ids, targets, candidate_ids, candidate_targets
                del optimizer
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        return rows
    raise ValueError(f"unsupported component: {args.component}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("data", "ple", "loss", "microbatch", "optimizer"), required=True)
    parser.add_argument("--out", type=Path, default=Path("experiments/track_c/results/components.jsonl"))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0")
    parser.add_argument("--data-file", type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--candidate-count", type=int, default=32)
    parser.add_argument("--vocab-size", type=int, default=32_768)
    parser.add_argument("--backend", choices=("auto", "torch", "liger", "chunked"), default="chunked")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--ple-mode", choices=("packed", "layerwise"), default="packed")
    parser.add_argument("--compile-mode", choices=("eager", "default", "max-autotune", "max-autotune-no-cudagraphs"), default="eager")
    parser.add_argument("--optimizer-compile-ns", action="store_true", help="Compile the existing five-step Muon update bucket")
    parser.add_argument("--tiny", action="store_true", help="Use a small model for local smoke benchmarks")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.iterations < 1 or min(args.batch_size, args.seq_len, args.accumulation) < 1:
        parser.error("batch/sequence/accumulation and iterations must be positive; warmup cannot be negative")
    device = _device(args.device)
    if args.component != "data":
        import torch
        if isinstance(device, str):
            device = torch.device(device)
        torch.manual_seed(args.seed)
    for row in _run(args, device):
        _write(args.out, row)
        print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
