# Experiment: Bigram PLE preparation

## Metadata
- Experiment ID: track-a-bigram-ple
- Date: 2026-12-07 (Europe/Rome)
- Status: BLOCKED pending orchestration clarification; implementation not started.
- Owner: primary implementation agent, user-requested preparation only.
- Branch: madilardi/dev_bigram_ple
- Base: madilardi/dev at 01d09ab612d637fa39cc48d17b1344519b886582
- Worktree: C:/Users/adila/AppData/Local/Temp/miniple-bigram-ple
- Primary root: C:/Users/adila/Downloads/Master Degree Data Science/FDS/final_project
- Primary HEAD/base: 01d09ab612d637fa39cc48d17b1344519b886582
- Initial tracked, staged and untracked status: clean (porcelain v2 with all untracked files).
- Existing worktree: C:/Users/adila/AppData/Local/Temp/relu2-cap50, madilardi/dev_relu2-clamp at 3f086a642a941c7a5bf896a67082886b1cc4eccb; untouched.
- Existing ignored paths: .venv/, __pycache__/, audit/, baselines/3b/final_l3_mix.pt, data/, docs/idea/, scripts/__pycache__/, tests/__pycache__/, wiki/. Not imported or modified.
- No local/remote bigram branch conflict was returned by git branch -a --list '*bigram*'. Target directory did not exist.

## 1. Objective
Prepare an isolated implementation and CPU evidence for a later training decision. This initial record does not claim implementation completion.

## 2. Motivation
Direct causal pair lookup may improve local dependencies without increasing learned capacity. The user's local docs/idea/TRACK_A_BIGRAM_PLE_ANALYSIS.md and research_strategy/TRACK_A_IMPLEMENTATION_BLUEPRINTS.md specify the treatment. These ignored source notes were read in the primary checkout; they are not inherited by a fresh worktree.

## 3. Hypothesis
At exactly 2,999,910,400 ordinary next-token targets, the hybrid improves frozen full-vocabulary CE against both stock and the split-layout unigram control. Failure to beat both rejects the proposed quality claim; small one-seed changes remain preliminary.

## 4. Baseline
All arms start at random weights with seed 1337. No matched baseline has been established by this preparation. Historical CE 3.0081611946225166 is a reference, not a causal control on reconstructed bytes.

## 5. Experimental design
Three planned arms: stock; split unigram 32+16+16; hybrid 32 unigram plus two salted 16-channel bigram heads in layer index 1. Other 17 layers, contextual projections, scale, gate, PLE matrices and recipe stay fixed. Expected trainable count: 146,496,016 per arm; not yet measured for variants.

Planned pair key: previous_id * 32768 + current_id. MurmurHash3 x86_32 finalizer, explicit modulo 2^32, salts 0x9e3779b9 and 0x85ebca6b, high 15 bits. First token per row and current BOS fall back to current ID. Each session has independent predecessor state. No validation/benchmark information selects hashes.

Data hashes/provenance, hardware, software, collision measurements and resource estimates: pending. No new dependencies or lock changes authorized. No external service use authorized.

## 6. Success criteria
Pilot readiness requires passing relevant CPU checks, actual parameter counts, scalar/tensor hash agreement, causal lookup boundaries, cached parity where CPU-verifiable, reset, gradient, optimizer, serialization and resume checks, loader reconstruction and analyzable logs. Full-run readiness additionally needs matched throughput/resource evidence and a valid stock control or budget covering all three runs. Cost/provider approval is separate and absent.

## 7. Execution procedure
Authorized: isolated branch, necessary production code/test/tools, local CPU checks and local commits. Forbidden: training including smoke tests, GPU execution, cloud calls, provider selection, costs, push, merge, cherry-pick, frozen asset changes, lockfile/instruction changes.

Documented CPU commands, pending execution:
- python3 scripts/check_starter.py
- python3 scripts/verify_artifacts.py --checkpoints none
- python -m unittest discover -s tests -v

No variant launch command is provided: the real parser and launcher currently have no Bigram PLE option. Do not invent flags. Existing launcher forwards resume and STOP_AFTER_UPDATES only.

## 8. Execution log
Read-only Git and source inspection completed. Worktree created from exact committed base. No model execution or training performed before this record.

## 9. Results
No treatment measurements. All CE, benchmark, throughput, memory, collision and cost results pending.

## 10. Analysis
Affected contracts: MiniPLEConfig/from_checkpoint, packed PLE initialization/_build_ple, _decoder/forward_cached, KVGenerator prefill/decode/prepare/reset, trainer CLI/config/resume/logging, standard launcher, optimizer groups and tests. Evaluators and generator already reconstruct MiniPLEConfig from checkpoint and strictly load weights; new serializable fields must preserve old stock defaults. MuonAdamW assigns nn.Embedding to auxiliary AdamW by module type and validates parameter names/shapes on resume.

The cached runtime requires CUDA/FlashAttention today. CPU checks must disclose this limit and cannot certify CUDA compile/graph replay. No production changes have been made.

## 11. Conclusion
BLOCKED: required delegation configuration unavailable. workflow/experiment.md requires verified gpt-6-luna/high and asks for an acceptable alternative before substitution. The actual spawn catalog provides gpt-6-luna with no high effort; gpt-5.6-luna supports high, but is a different model. No substitute was spawned. User clarification is pending.

## 12. Recommendation
NO-GO for rental now. Pilot readiness not established. Full-run readiness not established. Cost/provider not approved. GPU-hours are not estimable with current matched evidence.

## 13. Integration proposal
None. Retain isolated worktree; no integration authorized.

## 14. Evidence and artifacts
Initial checks: git status --porcelain=v2 --branch; git status --porcelain=v2 --untracked-files=all; git diff --stat; git diff --cached --stat; git branch -vv; git branch -a --list '*bigram*'; git worktree list --porcelain; git show-ref --verify refs/heads/madilardi/dev. No pre-existing changes were staged.

Future logging must cover run/arm identity and source/diff hashes; complete config/seed/budget; data/asset provenance; environment/precision/compiler policy; parameter groups; checkpoint hashes and retry/replay lineage; sampled/full loss names; LR/grad norm/stability; timing/memory; exact or sampled train-only pair occupancy/collisions with denominators and measured diagnostic overhead; frozen CE and HellaSwag acc_norm, PIQA acc, ARC-Easy acc, ARC-Challenge acc_norm. These extensions are requirements, not implemented capabilities.

Reuse of a clamp stock run requires byte-identical corpus, tokenizer, validation, seed, architecture/recipe/schedule, logical data order and geometry, scoring and matched environment, plus exact commit/diff and complete checkpoint/token/cost lineage. No such reuse has been accepted.

### Baseline CPU verification (2026-12-07)
CUDA_VISIBLE_DEVICES was empty for all checks; no GPU workload launched.
- Both requested python3 commands failed: Windows Microsoft Store alias could not find Python.
- Retried using the existing primary .venv/Scripts/python.exe without modifying that environment.
- scripts/verify_artifacts.py --checkpoints none: PASS, frozen manifest (3 files).
- scripts/check_starter.py: failed on default cp1252 decoding (byte 0x8d). With -X utf8 it progressed to bash syntax checking and failed because the installed WSL bash launcher could not execute /bin/bash; WSL also reported unknown automount.crossDistro setting. No environment configuration changed.
- python -m unittest discover -s tests -v: 34 tests, 32 passed, 2 errors. test_full_vocabulary_loss_is_independent_of_microbatch_and_restores_state failed during TemporaryDirectory cleanup: WinError 32, val.bin still held by memmap. test_paths_and_record_checks_apply_even_to_unselected_entries failed creating symlink: WinError 1314, required privilege missing. These are baseline errors before any implementation changes, not successful checks or waived requirements.
- No Bigram implementation, parameter-count, hash, gradient, cached-parity, serialization or resume tests exist yet in this branch. Existing suite includes synthetic training-pause unit coverage; train.py was never launched in training mode.
- Required next action: resolve orchestration choice, implement requested variant and diagnostics, then rerun baseline and new checks in a suitable CPU environment. Preserve and explain the current failures; do not weaken guards.
