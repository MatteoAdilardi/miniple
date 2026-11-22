# Repository audit findings

## Executive summary

The repository implements a single-user research/training toolkit, not a deployed product service. **Verified bugs: 0. Probable bugs: 0.** Static review found no confirmed correctness, API, security-boundary bypass, or persistence defect meeting the requested primary bug criteria. Several concrete operational risks remain, especially concurrent writes to shared corpus/run paths and non-atomic report replacement. The security review confirmed that PyTorch checkpoint loading is unsafe for untrusted files; the project documents and constrains this trust boundary.

### Counts

| Classification | Count |
|---|---:|
| Verified bug | 0 |
| Probable bug | 0 |
| Design/operational risk | 7 |
| Maintainability concern | 0 |
| Items needing runtime/infrastructure verification | 5 |

Primary bug counts by severity: Critical 0, High 0, Medium 0, Low 0. Primary bug counts by confidence: Confirmed 0, High 0, Medium 0.

## Verified and probable bugs

None accepted after verification.

## Design and operational risks

These are reachable concrete failure modes, but were not reproduced as runtime failures and are not promoted to bugs.

1. **Concurrent preparation can write into the same `DATA_DIR`.** `scripts/train.sh` locks only `OUT_DIR` (`scripts/train.sh:17-19`); it checks for metadata (`:42`) and then calls preparation on the selected data directory (`:44-46`). Two launchers with distinct output directories and the same missing `DATA_DIR` can both pass the check. `prepare_data.py:200` opens output streams in `wb`, so overlapping preparation can truncate/interleave corpus files or fail one run. Use a shared data-directory lock or immutable staging/publish protocol. Severity if triggered: High data integrity/availability; confidence: High static path, not stress-reproduced.

2. **Direct concurrent training invocations can collide on one run directory.** `train.py` itself does not acquire the launcher's `job.lock`; metrics append at `train.py:463-468`, and checkpoint saves stage to the same `.tmp` path before replacement (`train.py:296-327`). Two direct `python train.py --out-dir SAME` processes can interleave metrics or race checkpoint publication. Restrict concurrent invocation or add an internal output lock. Severity: Medium; confidence: High static path.

3. **Progressive preparation may wait indefinitely after a kill and PID reuse.** `data_progress.py:27-43` polls a progress file and relies on writer process liveness; a forced kill may leave stale progress, and PID reuse can make a stale writer appear alive. Add a heartbeat/age bound or robust writer identity. Severity: Low due uncommon trigger; confidence: Medium.

4. **Simultaneous plot watchers share temporary filenames.** `loss_plots.py:58-62` uses fixed `losses.png.tmp`/`losses.svg.tmp` names before replacement. Concurrent writers for one run can contend or fail during replace. Use unique temp names or serialize plot generation. Severity: Low; confidence: High static path.

5. **Evaluation output can replace a valid prior report non-atomically.** `scripts/evaluate.py:148-149` and `scripts/evaluate_loss.py:85-86` write directly to the requested output path. If interrupted during a rewrite, an existing report can be truncated or partial. Stage and atomically replace if preserving old report is required. Severity: Low/Medium depending on report importance; confidence: High static path.

6. **Benchmark and generation tokenizer identity depends on caller-supplied directory.** `tokenizer_utils.py:21-41` checks size, BOS, and one round-trip probe, not the frozen tokenizer SHA; `scripts/evaluate.py:36` and `scripts/generate.py:50` load from `--data-dir`. A different tokenizer with the same vocabulary and passing probe can alter benchmark tokenization or generated text while output does not record tokenizer hash. Normal documented invocations use the frozen directory; this is a reproducibility risk for nonstandard/modified directories. Record/enforce tokenizer hash for comparable scoring. Severity: Medium under misconfiguration; confidence: High static contract.

7. **Full checkpoint loading permits pickle code execution.** `train.py:509`, `scripts/evaluate_loss.py:57`, `scripts/evaluate.py:38`, and `scripts/generate.py:42` use `torch.load(..., weights_only=False)`. A malicious `.pt` supplied via resume/checkpoint path can execute code with the invoking user's permissions. The docs explicitly say to load only trusted instructor/self-produced checkpoints; the official downloader also verifies expected size/hash. Preserve this trust boundary and use a safer weights-only format when compatibility allows. Severity: High if an untrusted checkpoint is loaded; confidence: Confirmed PyTorch behavior, but documented-by-design risk, not an unmitigated product bug.

## Maintainability concerns

None elevated. Several checks are source-level rather than executable on the present host; that is recorded as a verification limit rather than a code-quality defect.

## Items requiring runtime or infrastructure verification

- Run all tests under documented Linux/Python 3.12 with installed dependencies; the current Python 3.14 environment lacks PyTorch and Hugging Face Hub.
- Execute model forward/backward, attention sink gradients/cache op, sampled-softmax, optimizer resume, compiled/Liger/FlashAttention CUDA paths on the allocated GPU.
- Exercise live dataset reconstruction and frozen validation match, then validate prepared data without beginning training.
- Exercise pinned multiple-choice task revisions and a trusted full checkpoint through both evaluator paths.
- Stress-test concurrent preparation/run/plot writers and kill/restart progressive preparation to assess the risks above.

## Recommended remediation order

1. Serialize preparation by canonical `DATA_DIR` and publish prepared corpus from a controlled staging path.
2. Guard direct trainer output directories and make checkpoint/report writes robust to concurrent writers/interruption.
3. Record and validate tokenizer hash for benchmark/generation outputs.
4. Harden progressive writer liveness and make plot temp names unique.
5. Keep checkpoint trust warnings adjacent to every checkpoint-taking CLI; consider a non-pickle inference artifact format as a separate compatibility change.

## Suggested regression-test plan

- Start two inert preparation launchers with different `OUT_DIR` but one `DATA_DIR`; assert only one writer enters preparation and destination files remain valid.
- Start two trainer processes against one `OUT_DIR`; assert the second exits before modifying metrics/checkpoints.
- Simulate writer death and stale/reused PID/progress metadata; assert bounded failure rather than indefinite wait.
- Run concurrent plot writers against one run; assert both finish and outputs decode.
- Interrupt result-file generation after opening destination; verify prior result remains intact with staged atomic replacement.
- Provide a different same-vocabulary tokenizer that passes the probe; assert benchmark/generation either reject it or record a distinct tokenizer hash.
- In an isolated subprocess, document trusted checkpoint loading behavior without executing a real untrusted payload; validate any proposed safer format against existing checkpoint compatibility.
