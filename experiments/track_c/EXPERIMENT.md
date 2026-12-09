# Experiment: Track C GPU Training Optimization

## Metadata

- Experiment ID: `TRACK-C-GPU-OPT-2026-12-09`
- Date: 2026-12-09, Europe/Rome
- Status: BLOCKED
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

Static inspection identifies the PLE embedding lookup/cast and linear cross-entropy backend as candidates for profiling, but supplies no evidence that either is a material end-to-end bottleneck. A candidate is supported only if profiling first shows a material cost and a correctness-preserving implementation reduces matched end-to-end time to target. If either condition fails, reject that candidate.

## 4. Baseline

- Official target: full-vocabulary next-token CE `<= 3.0081611946225166`, frozen 128 x 2048 validation protocol.
- Official token cap: `2,999,910,400` predicted training tokens.
- Historical result: CE `3.0081611946225166`; historical elapsed training time is not a matched baseline for the reconstructed corpus.
- Matched local baseline: pending/unavailable; reconstructed training corpus is not present in the clean experiment worktree.
- Candidate implementation: none; no measured bottleneck justified a source change in the available environment.

## 5. Experimental design

- Variants under evaluation: none until a matched baseline and profiler evidence exist.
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

Authorization: local experiment branch and experiment documentation are authorized by the user task. GPU allocation, cloud rental, external services, and paid compute are not specified/authorized. No new temporary script is authorized unless existing commands prove insufficient and the user explicitly authorizes one.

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

The base launcher requests microbatch 20, gradient accumulation 4, sequence length 2048, BF16, FlashAttention, Liger loss, `torch.compile` with `max-autotune-no-cudagraphs`, PR360 candidate sampling, and full softmax at decay. These are source/configuration facts, not proof of active hardware kernels. Static source inspection shows a packed PLE embedding lookup followed by a cast to the token-embedding dtype, and existing optional FlashAttention/Liger paths. A CPU instantiation confirmed 146,496,016 parameters. Starter checks passed in WSL and frozen reference verification passed. The Windows suite had two OS-specific errors; WSL lacked NumPy and could not import five test modules. No component share, utilization, latency, or memory measure was collected. The PLE lookup and cross-entropy backends remain profiling candidates only.

## 11. Conclusion

BLOCKED: execution could not be completed because the current host exposes no CUDA device, the required RTX 3090 is not available here, and a concrete GPU allocation was not supplied. No optimization was implemented and no performance conclusion is supported.

## 12. Recommendation

INVESTIGATE: obtain the authorized RTX 3090 allocation and prepare/fingerprint the reconstructed corpus, then measure the unchanged baseline before selecting one optimization. Do not interpret historical timing as a matched control.

## 13. Integration proposal

No integration proposed. There is no candidate change or measured result to promote.

## 14. Evidence and artifacts

- Base repository and docs: commit `01d09ab612d637fa39cc48d17b1344519b886582`.
- Primary workspace state: branch `madilardi/dev_ple`, HEAD `81c31dd1a2c99e96699a14e6ce1c1242c7b8449a`, pre-existing modifications/untracked files preserved.
- Hardware/software evidence: Python/Torch/host audit above; Torch CUDA probe reports zero devices; `nvidia-smi` command not found; optional CUDA dependencies absent in the inspected Windows environment.
- Verification: Linux WSL starter check passed; frozen reference artifact check passed; 32 Windows tests passed and 2 errored for platform privileges/locking; WSL ran 8 tests successfully but 5 modules errored because NumPy was not installed. No dependency installation was attempted.
- Baseline/candidate metrics, profiler traces, data fingerprints, checkpoints: unavailable; no training was run.
