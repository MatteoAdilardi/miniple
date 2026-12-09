# Experiment: Track C GPU Training Optimization

## Metadata

- Experiment ID: `TRACK-C-GPU-OPT-2026-12-09`
- Date: 2026-12-09, Europe/Rome
- Status: IMPLEMENTATION_READY_GPU_PENDING
- Experiment branch: `madilardi/dev_track_c_gpu_optimization`
- Base branch: `madilardi/dev`
- Base commit SHA: `01d09ab612d637fa39cc48d17b1344519b886582`
- Owner: Codex
- Related task or specification: User-provided Track C optimization specification
- Experiment worktree: `C:\Users\adila\AppData\Local\Temp\miniple-track-c-gpu-optimization`
- Initial primary workspace and base state: `madilardi/dev_ple`, HEAD `81c31dd1a2c99e96699a14e6ce1c1242c7b8449a`, with pre-existing tracked and untracked changes preserved; no files copied into this worktree.

## 1. Objective

Determine whether a training-systems change reduces end-to-end time to the official fixed validation CE target on one RTX 3090 while preserving the Track C protocol.

## 2. Motivation

The requested objective is measured time to a completed qualifying validation and checkpoint save, not isolated tokens per second. Repository guidance requires a matched baseline on the reconstructed corpus. The current execution environment has no visible CUDA device, and no concrete GPU-hour allocation was supplied.

## 3. Hypothesis

Static inspection identifies PLE lookup/cast and linear cross-entropy as candidates, but supplies no evidence that either is a material end-to-end bottleneck. The offline implementation phase now provides a reversible layerwise PLE candidate and measurement infrastructure. The GPU campaign remains pending; promote no optimization unless profiling and matched runs show a correctness-preserving reduction in end-to-end time to target.

## 4. Baseline

- Official target: full-vocabulary next-token CE `<= 3.0081611946225166`, frozen 128 x 2048 validation protocol.
- Official token cap: `2,999,910,400` predicted training tokens.
- Historical result: CE `3.0081611946225166`; historical elapsed training time is not a matched baseline for the reconstructed corpus.
- Matched local baseline: pending/unavailable; reconstructed training corpus is not present in the clean experiment worktree.
- Candidate implementation: layerwise PLE mode, opt-in and disabled by default; CPU output/gradient/update equivalence tests pass on a reduced model. It has no GPU correctness or performance evidence.

## 5. Experimental design

- Variants prepared: stock `packed` control and opt-in `layerwise` PLE candidate. The GPU campaign must first profile the unchanged control; no candidate has been promoted or run on CUDA.
- Independent variables: a single profiled systems optimization per future variant.
- Controlled variables: one RTX 3090; same reconstructed corpus and order, seed, architecture, objective, token budget, schedule, effective batch, validation, evaluation cadence, checkpoint policy, timing boundary, software, and compile/cache policy.
- Test data and sample size: official frozen validation; training data must be reconstructed and fingerprinted per repository setup.
- Model and model version: scratch MiniPLE, 146,496,016 reference parameters.
- Reasoning effort: not applicable.
- Prompt or configuration version: user-provided Track C specification; repository baseline launcher at base commit.
- Execution environment: isolated worktree on Windows build 26300; Python 3.12.4; AMD host, 12 logical CPUs, 7.34 GiB RAM (1.20 GiB available at inspection); PyTorch `2.8.0+cu128` reports `torch.cuda.is_available() == False`, device count `0`; `nvidia-smi` unavailable. FlashAttention, Triton, and Liger are not installed in the inspected Windows environment.
- Relevant dependencies: repository `pyproject.toml` pins Torch 2.8.0, FlashAttention 2.8.3.post1 and Liger 0.8.4 for Linux x86_64/Python 3.12; local FlashAttention/Liger availability not established.
- Repetition strategy: matched control and candidate on the allocated RTX 3090; seeds/repetitions to be fixed in a follow-up proposal before GPU execution.
- Known sources of bias: historical 3B training data slices differ from reconstructed data; compile/cache state affects elapsed time; no local GPU baseline exists.
- Expected limitations: no GPU profiling, CUDA correctness, training benchmark, pilot, or target validation can run in this environment.

## 6. Success criteria

- Success: both control and candidate reach CE `<= 3.0081611946225166` within `2,999,910,400` predicted tokens; candidate's process-launch-to-completed-validation-and-checkpoint time is lower under matched conditions; correctness checks pass.
- Regression: candidate fails correctness, changes the scoring/training contract, exceeds the token cap, or takes longer than control.
- Inconclusive: no matched baseline/candidate, no qualifying target crossing, or observed difference is within measured run-to-run uncertainty.
- Current assessment: BLOCKED before performance execution; no speedup is measured or claimable.

## 7. Execution procedure

1. Reconstruct the course corpus according to `docs/SETUP.md`, validate it, and record its metadata and hashes.
2. Verify CUDA availability and that the allocated device is a single RTX 3090; record GPU, driver, clocks/power state, competing processes, host, storage, and software versions.
3. Profile a diagnostic baseline without including profiler overhead in final timing; identify a dominant component before selecting one optimization.
4. Add a focused correctness check and benchmark only the selected component/variant; preserve the repository's frozen evaluation and training invariants.
5. Run matched baseline and candidate from fresh output directories with the same seed/configuration and timing policy; record every attempt and resource use.
6. Do not start extended training until a concrete GPU-hour/cost allocation is recorded. User task authorizes a local experiment branch and documentation; no external GPU/service spend is authorized.

Authorization: the continuation request explicitly authorizes source implementation, local correctness checks, reusable GPU benchmark/profiling scripts, commits, and publishing this branch. GPU allocation, cloud rental, external services, and paid compute are not authorized. No remote or paid compute was used.

## 8. Execution log

| Run ID | Date/time and timezone | Variant | Actual configuration | Command/reference | Outcome | Evidence | Errors/anomalies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ENV-001` | 2026-12-09 Europe/Rome | Environment audit | Windows build 26300; Python 3.12.4; Torch 2.8.0+cu128; AMD host/12 logical CPUs/7.34 GiB RAM; zero CUDA devices | `nvidia-smi`; Python Torch/psutil probe | Blocked for GPU work | Console evidence summarized here | `nvidia-smi` unavailable; CUDA device count 0; FlashAttention/Triton/Liger absent |
| `CPU-001` | 2026-12-09 Europe/Rome | CPU architecture check | Instantiated default `MiniPLEConfig` on CPU | Python one-line model audit | Passed | 146,496,016 parameters; config printed from code | No GPU path tested |
| `CHK-001` | 2026-12-09 Europe/Rome | Starter check | Linux WSL, clean experiment worktree | `python3 -B -X utf8 scripts/check_starter.py` | Passed | Output: 18 Python files, shell syntax, defaults/guards checked | WSL shell was explicitly invoked after Windows `bash` resolution was denied |
| `TEST-001` | 2026-12-09 Europe/Rome | Unit suite, Windows | Local Python 3.12.4/Torch 2.8.0+cu128 | `python -B -m unittest discover -s tests -v` | 32 passed, 2 errors | Console output | `test_evaluate_loss` cleanup hit a Windows memmap file lock; artifact symlink test lacked Windows symlink privilege |
| `TEST-002` | 2026-12-09 Europe/Rome | Unit suite, WSL | System Python 3.14 without project dependencies | `python3 -B -X utf8 -m unittest discover -s tests -v` | 8 passed, 5 import errors | Console output | Five modules could not import because NumPy is absent; dependencies were not installed |
| `ART-001` | 2026-12-09 Europe/Rome | Frozen reference verification | No checkpoint selection | `python scripts/verify_artifacts.py --checkpoints none` | Passed | Output: validation manifest, 3 files | Checkpoints intentionally not selected/downloaded |

## 9. Results

| Metric | Baseline | Variant | Absolute difference | Relative difference | Assessment |
| --- | --- | --- | --- | --- | --- |
| Matched validation CE | Not measured | Not measured | N/A | N/A | No reconstructed-corpus training run |
| Tokens/sec | Not measured | Not measured | N/A | N/A | No CUDA device |
| Time to target | Not measured | Not measured | N/A | N/A | No matched qualifying runs |
| Peak VRAM | Not measured | Not measured | N/A | N/A | No CUDA device |

## 10. Analysis

The base launcher requests microbatch 20, gradient accumulation 4, sequence length 2048, BF16, FlashAttention, Liger loss, `torch.compile` with `max-autotune-no-cudagraphs`, PR360 candidate sampling, and full softmax at decay. These are source/configuration facts, not proof of active hardware kernels. Static source inspection shows a packed PLE embedding lookup followed by a cast to the token-embedding dtype. A CPU instantiation confirmed 146,496,016 parameters. Starter checks passed in WSL and frozen reference verification passed. Focused timer/profiler/PLE/data-harness tests passed on CPU. No GPU component share, utilization, CUDA latency, or VRAM measure was collected. The PLE layerwise path is a correctness-tested candidate only; the cross-entropy and microbatch GPU benchmark entry points were not run on this host.

## 11. Conclusion

GPU_VALIDATION_PENDING: the offline implementation and CPU checks are in place, but the current host exposes no CUDA device and the required RTX 3090 is unavailable. No GPU performance conclusion is supported.

## 12. Recommendation

INVESTIGATE: use `experiments/track_c/README.md` on one RTX 3090, prepare/fingerprint the reconstructed corpus, measure the unchanged baseline, profile it, then compare the layerwise PLE candidate only if its component is material. Do not interpret historical timing as a matched control.

## 13. Integration proposal

No integration proposed. Candidate source remains isolated on the experiment branch; there is no measured result to promote.

## 14. Evidence and artifacts

- Base repository and docs: commit `01d09ab612d637fa39cc48d17b1344519b886582`.
- Primary workspace preserved: branch `madilardi/dev_ple`, HEAD `81c31dd1a2c99e96699a14e6ce1c1242c7b8449a`.
- Experiment worktree: `C:\Users\adila\AppData\Local\Temp\miniple-track-c-gpu-optimization`.
- Hardware/software: Windows Python 3.12.4, Torch 2.8.0+cu128, no visible CUDA device, `nvidia-smi` unavailable; FlashAttention/Liger unavailable in the inspected environment.
- Starter check in WSL and frozen reference verification passed. Full Windows suite: 51 passed, 1 CUDA test skipped, 0 failures when BLAS thread counts were limited to 1.
- CPU integration tests exercise a synthetic tiny model and target; they are not a Track C training result. No training corpus was reconstructed.
- Baseline/candidate GPU metrics, profiler traces, data fingerprints, checkpoints and time-to-target: unavailable; no Track C training was run.

## Continuation execution records

| Run ID | Date/time and timezone | Variant | Actual configuration | Command/reference | Outcome | Evidence | Errors/anomalies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `CPU-002` | 2026-12-09 Europe/Rome | Timing/profiling/PLE candidate | Synthetic CPU fixtures and reduced model | Focused `unittest` modules | Passed | Exact CE boundary, target save ordering, CPU profiler trace, PLE output/gradient/update checks | CUDA/performance pending; initial retry hit Windows paging-file limit |
| `CPU-003` | 2026-12-09 Europe/Rome | Data benchmark harness | 65-token uint16 fixture, batch 2 x 8, 16 candidates | `python -B -X utf8 -m unittest tests.test_track_c_benchmark -v` | Passed | JSONL row, `CPU_BENCHMARK_ONLY`, 16 tokens/iteration | Functional smoke only; not a performance result |
| `CPU-004` | 2026-12-09 Europe/Rome | Full CPU unit suite | Windows Python 3.12.4 / Torch 2.8.0+cu128; BLAS threads set to 1 | `python -B -X utf8 -m unittest discover -s tests -v` with `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1` | 52 passed, 1 CUDA-specific test skipped, 0 failures | Full stdout from unittest | Kineto logs missing-GPU probe warning during CPU profiler test; CPU trace was emitted |
| `CPU-005` | 2026-12-09 Europe/Rome | Isolated optimizer benchmark harness | Tiny 2-layer model, synthetic dense gradients, 5 Newton–Schulz steps, CPU | `python -m unittest tests.test_track_c_benchmark -v` | Passed | JSONL includes `CPU_BENCHMARK_ONLY` and finite parameter/gradient status | Smoke test only; not a performance result |
| `CHK-002` | 2026-12-09 Europe/Rome | Starter check after launcher update | WSL Ubuntu | `bash -n scripts/train.sh && python3 -B -X utf8 scripts/check_starter.py` | Passed | PASS: 20 Python files; shell syntax, 3B defaults, resume/pause guards, preflight | None |
