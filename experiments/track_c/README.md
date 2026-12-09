# Track C offline and RTX 3090 runbook

This worktree contains CPU-checkable training instrumentation and one reversible PLE implementation candidate. `packed` remains the baseline/default. A GPU result is valid only when produced on one RTX 3090 with the frozen validation protocol and matched baseline settings.

## Current evidence state

| Work item | Implementation | CPU | CUDA / RTX 3090 |
|---|---|---|---|
| Exact target timer and qualifying checkpoint record | IMPLEMENTED | CPU_TESTED | GPU_VALIDATION_PENDING |
| Bounded PyTorch profiling and named ranges | IMPLEMENTED | CPU_TESTED | GPU_VALIDATION_PENDING |
| Layerwise PLE lookup candidate | IMPLEMENTED, opt-in | CPU_TESTED | GPU_VALIDATION_PENDING |
| Data and candidate builder benchmark | IMPLEMENTED | CPU_TESTED | CPU-only component |
| Loss, PLE, microbatch and Muon benchmark | IMPLEMENTED | Data/optimizer smoke paths CPU tested | GPU_VALIDATION_PENDING |
| Asynchronous prefetch / stream overlap | PROPOSED | Not implemented | Not implemented |
| Custom fusion / training CUDA Graph replay | PROPOSED | Not implemented | Not implemented |

No throughput, memory reduction, GPU correctness, CE improvement or time-to-target speedup has been measured. The local CPU data benchmark is a harness smoke test, not a representative end-to-end performance result.

## RTX 3090 preflight

Use the course environment and data setup instructions in `docs/SETUP.md`. The benchmark scripts do not download data; `scripts/train.sh` prepares the corpus when its metadata is absent, so complete and validate data preparation before launching a run. No script provisions paid compute.

```bash
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
nvidia-smi
python3 -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count()); print(torch.cuda.get_device_properties(0) if torch.cuda.is_available() else "CUDA unavailable")'
python -m unittest discover -s tests -v
python3 train.py --data-dir data/ultrafineweb_3b --validate-data-only
```

Record the data metadata fingerprint and verify there is exactly one RTX 3090 before any training. Keep existing GPU jobs and power settings untouched.

## Diagnostic profiler

The official launcher keeps profiling disabled by default. To capture a bounded trace on a fresh output directory:

```bash
GPU_ID=0 OUT_DIR=runs/track_c_baseline_profile STOP_AFTER_UPDATES=10 bash scripts/train.sh \
  --profile --profile-dir runs/track_c_baseline_profile/profiler \
  --profile-wait 1 --profile-warmup 1 --profile-active 2 --profile-repeat 1
```

This diagnostic run includes profiler overhead and is not a performance timing run. The trace is written under the selected profiler directory; keep large traces out of Git. The default launcher schedule and baseline feature flags remain unchanged.

## Component benchmarks

The benchmark appends one JSON object per geometry to `--out`. Use a fresh results file for each experiment. The PLE mode benchmark runs the full decoder forward/backward to measure the end-to-end effect of the construction path; it is not an isolated PLE-kernel timing. `--tiny` is a reduced-model smoke mode only. Full-size runs should be isolated and started only after checking free VRAM and competing processes.

```bash
python3 scripts/track_c/bench_components.py --component data \
  --data-file data/ultrafineweb_3b/stage1_l2.bin --device cpu \
  --batch-size 20 --seq-len 2048 --candidate-count 10240 \
  --out experiments/track_c/results/data_cpu.jsonl

python3 scripts/track_c/bench_components.py --component ple --device cuda \
  --batch-size 20 --seq-len 2048 --accumulation 1 --candidate-count 10240 \
  --ple-mode packed --out experiments/track_c/results/ple_packed.jsonl
python3 scripts/track_c/bench_components.py --component ple --device cuda \
  --batch-size 20 --seq-len 2048 --accumulation 1 --candidate-count 10240 \
  --ple-mode layerwise --out experiments/track_c/results/ple_layerwise.jsonl

for width in 10240 14336 24576 32768; do
  python3 scripts/track_c/bench_components.py --component loss --device cuda \
    --batch-size 20 --seq-len 2048 --candidate-count "$width" \
    --backend chunked --compile-mode eager \
    --out experiments/track_c/results/loss.jsonl
done

python3 scripts/track_c/bench_components.py --component microbatch --device cuda \
  --seq-len 2048 --candidate-count 10240 --backend chunked \
  --compile-mode eager --out experiments/track_c/results/microbatch.jsonl

python3 scripts/track_c/bench_components.py --component optimizer --device cuda \
  --optimizer-compile-ns --out experiments/track_c/results/muon.jsonl
```

Repeat loss/backend runs for `liger`, `torch`, and `chunked` only where the installed API and dependency support them. The 24,576 and 32,768 widths are comparison regimes; they are not asserted to be launcher schedule stages. The synthetic loss/microbatch benchmark preserves label-to-candidate mapping but repeats a synthetic logical microbatch for shape screening; it does not preserve real source ordering or establish training quality. The Muon benchmark isolates optimizer steps using fixed synthetic dense gradients and the existing five Newton–Schulz iterations; its `--optimizer-compile-ns` option covers the baseline's compiled update bucket. OOM is recorded per geometry and does not change trainer guards.

`--compile-mode` accepts `eager`, `default`, `max-autotune`, and `max-autotune-no-cudagraphs`; records separate setup, first-call and warmed latency so compilation is visible. This component script does not implement training CUDA Graph replay; graph capture needs a separate training-correctness experiment.

## Matched Track C runs

First run an unchanged baseline from a fresh `OUT_DIR`, then a candidate with only the PLE mode changed, using the same corpus, seed, launcher schedule, validation interval, compile/cache policy, and environment. The candidate must use the same target checkpoint timer and save policy:

```bash
GPU_ID=0 OUT_DIR=runs/track_c_matched_baseline bash scripts/train.sh
GPU_ID=0 OUT_DIR=runs/track_c_layerwise_ple bash scripts/train.sh --ple-mode layerwise
```

Each run stops after the first full-vocabulary validation CE `<= 3.0081611946225166`, writes `target.pt`, then atomically writes `target.json` with the completed checkpoint hash and end-of-save elapsed time. The launcher samples `time.monotonic()` immediately before spawning `train.py`; direct `python train.py` runs start at the first module instruction. New checkpoints also get a small `.timing.json` sidecar written after the model checkpoint; resume reads it only when its step and checkpoint file size match. This preserves the checkpoint serialization cost across resumes. Active time accumulates across process segments and excludes downtime; both cumulative active time and current process time are recorded. Older/copied checkpoints without a matching sidecar fall back to their embedded pre-save timing. Do not compare target times if either run did not reach the target. Stop-at-budget behavior remains the regular training schedule; a partial/compacted schedule is not comparable.

The baseline timing change is applied identically to baseline and candidate. Keep `target.pt`, large traces and raw run outputs outside commits; commit only source, tests, and summarized evidence. Update `EXPERIMENT.md` for every attempted run, including OOMs and incomplete runs.
