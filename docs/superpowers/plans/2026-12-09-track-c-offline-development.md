# Track C Offline Development Implementation Plan

> **For agentic workers:** Execute inline with TDD; keep each task independently verifiable.

**Goal:** Prepare CPU-checkable Track C timing, profiling, and PLE memory candidates for later single-RTX-3090 validation.

**Architecture:** Add opt-in runtime helpers for monotonic timing, atomic target-result metadata, and bounded PyTorch profiling. Preserve packed PLE as the default and add a layerwise lookup candidate behind an explicit model/training option. Add standalone component benchmark commands for later CUDA runs; do not add asynchronous prefetch or custom CUDA kernels without correctness and hardware evidence.

**Tech Stack:** Python 3.12, PyTorch 2.8, standard library, existing unittest suite; optional PyTorch profiler/CUDA APIs.

**Spec:** User continuation prompt, Work Packages 1–9; repository timing rules in `docs/PROTOCOL.md`.

## Global Constraints

- Official CE target remains `3.0081611946225166`; token cap remains `2,999,910,400`.
- Baseline stays the default; candidate features are individually opt-in.
- Do not alter frozen validation/tokenizer, training order, sampled-softmax candidates, or optimizer semantics.
- No GPU speed or correctness claim without RTX 3090 evidence.
- Do not install dependencies or start paid/remote compute.

## Review Focus

- CE equal to the exact target qualifies; any larger value does not — test both boundaries.
- Failed target checkpoint serialization must not emit a qualifying event — inject a save failure.
- Resume timing must accumulate saved active segments, exclude downtime, and include current startup — test an injected clock.
- Layerwise PLE must preserve outputs, input/embedding/context gradients, and parameter count — compare against packed mode.
- Profiling disabled by default must not synchronize CUDA — test configuration and CPU fallback.

---

### Task 1: Official timing and qualification

**Files:** Create `track_c_runtime.py`; modify `train.py`; create `tests/test_track_c_runtime.py`; extend `tests/test_training_pause.py`.

**Interfaces:** `RunTimer(started_at, previous_active_seconds=0).elapsed()` and `write_target_metadata(path, metadata)`; trainer stores cumulative active seconds in checkpoints and emits a target record only after atomic target checkpoint save succeeds.

- [x] Test exact target, above-target boundary, target-not-reached, save failure, metadata atomicity, and resumed active-time accumulation.
- [x] Run tests and observe expected failures.
- [x] Implement timer/metadata helpers, exact qualification check, environment/dataset/model metadata, atomic target checkpoint, and resume policy.
- [x] Run focused tests and existing pause/resume test.

### Task 2: Optional profiling and region instrumentation

**Files:** Create `track_c_profiling.py`; modify `train.py`, `model.py`, `sampled_softmax.py`, `muon.py`; create `tests/test_track_c_profiling.py`.

**Interfaces:** `profile_region(name)` is a no-op unless enabled; profiler CLI supports wait/warmup/active/repeat and trace options, CPU-only fallback, CUDA events only in diagnostics.

- [x] Test disabled/default and bounded CPU profiler behavior.
- [x] Implement phase/component record-function ranges and profiler lifecycle; keep all synchronizations confined to opt-in diagnostics.
- [x] Run focused tests and starter check.

### Task 3: Reversible layerwise PLE candidate

**Files:** Modify `model.py`, `train.py`; create `tests/test_ple_modes.py`.

**Interfaces:** `MiniPLEConfig.ple_mode` accepts `packed` (default) or `layerwise`; layerwise iterator yields one `[B,T,ple_dim]` tensor per layer.

- [x] Test output, gradients, and parameter count against packed mode on a tiny CPU model.
- [x] Implement sliced static embedding/context projections without changing parameters or normalization/scaling.
- [x] Run focused tests; add CUDA test skip only when CUDA is unavailable, otherwise compare same reference.

### Task 4: GPU-ready component benchmark and record

**Files:** Create `scripts/track_c/bench_components.py`; create `experiments/track_c/README.md`; update `experiments/track_c/EXPERIMENT.md` and `experiments/track_c/reports/FINAL_REPORT.md`.

**Interfaces:** benchmark supports PLE packed/layerwise, loader/CandidateBuilder, linear-CE backend/candidate widths, and microbatch geometry; JSONL records configuration, warmups, timing, memory, and correctness status. Missing CUDA emits an explicit CPU-only status, not a speed claim.

- [x] Test argument validation and CPU JSONL output on a tiny fixture.
- [x] Implement only those benchmark paths that can use existing code and remain isolated from training output/checkpoints.
- [x] Run focused tests and the repository checks; document GPU-only items as pending.

## Explicitly deferred

Custom Triton/CUDA fusion, CUDA Graph training replay, and asynchronous prefetch are not implemented without GPU correctness and resume/race evidence. The benchmark/profiling interfaces will establish whether they merit a later focused implementation.
