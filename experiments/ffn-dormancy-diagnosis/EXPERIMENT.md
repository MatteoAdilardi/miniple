# Experiment: MiniPLE FFN Dormancy Diagnosis

## Metadata

- Experiment ID: `ffn-dormancy-diagnosis-2026-12-07`
- Date: 2026-12-07 (Europe/Rome)
- Status: BLOCKED for the requested expanded-panel follow-up; initial read-only audit completed
- Experiment branch: `madilardi/dev_ffn-dormancy`
- Base branch: `madilardi/dev`
- Base commit SHA: `01d09ab612d637fa39cc48d17b1344519b886582`
- Owner: Codex with the student
- Related task or specification: User request, “diagnosi di sparsità, dormienza e possibile morte dei canali FFN di MiniPLE”
- Experiment worktree: `C:\Users\adila\AppData\Local\Temp\miniple-ffn-dormancy`
- Initial primary workspace and base state: clean on `madilardi/dev` at the base SHA; branch was 0/0 against `origin/madilardi/dev`; local ignored `docs/idea` evidence is read-only and remains in the primary workspace.

## 1. Objective

Determine what the current MiniPLE source and existing FFN artifacts establish about activation sparsity, panel-level inactivity, persistent dormancy, gradients/updates, context specialization, and neuron death; decide whether more measurement or a targeted intervention is warranted.

## 2. Motivation

The existing probe measures ReLU² activity on two small train panels at initialization and a final checkpoint. Per-token sparsity alone is not evidence of a model limitation, and one firing does not establish utility. A zero count in a small panel cannot establish persistent dormancy. The decision must distinguish observation from gradient/update evidence and avoid validation-driven channel selection.

## 3. Hypothesis

Some channels may be persistently low-activity across document-disjoint train samples and checkpoints, with both negligible channel gradients and relative weight updates; if confirmed and their removal has a reproducible local effect, a narrowly scoped intervention experiment may be justified. The hypothesis is rejected for intervention purposes if low activity is not stable across independent documents/checkpoints, or if candidate channels continue to receive material gradients or updates. Neither low activity nor a local ablation alone establishes global neuron death or a retraining benefit.

## 4. Baseline

Stock configuration in source: 18 layers, `d_model=640`, `d_ff=3072`, ReLU² FFN and 146,496,016 trainable parameters. Existing measurements are CPU FP32/SDPA, seed 1337, at initialization and at 18,310 completed updates; each of two train panels has four 2,048-token rows (8,192 positions, 25,165,824 channel positions per layer). Raw panel hashes, checkpoint hash, state hash, runtime, precision/backend, and per-channel positive counts are present in local JSON artifacts. These panel summaries do not include document-level uncertainty or gradients/optimizer state. Existing measures are descriptive; no thresholds are retrofitted to them.

## 5. Experimental design

- Variants under evaluation: none; stock model diagnostics only.
- Independent variables: checkpoint and disjoint train-document panel.
- Controlled variables: model/config, tokenization, context length, layer/channel indexing, measure definitions, dtype/backend within each comparison.
- Test data and sample size: existing `stage1_l2.bin` train-only panels; hashes and exact row IDs are recorded in artifacts. Future samples must use document IDs/hashes, deduplicated document-disjoint panels, and no frozen validation tokens for selection.
- Model and model version: MiniPLE stock; checkpoint at 18,310 updates has SHA-256 `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a`; initialization uses seed 1337.
- Reasoning effort: not applicable (local diagnostic).
- Prompt or configuration version: `model.py` at base SHA above; probe and local analysis helper versions/hashes to be recorded in the report.
- Measurement plan: (a) per-element zero fraction and per-layer summaries; (b) per-channel rate = positive positions / positions; per-element sparsity = (positions × d_ff − total positive counts) / (positions × d_ff); (c) zero-count channels per panel; (d) stable channel identity across panels/checkpoints; (e) document-block uncertainty; (f) gradient zero-frequency and relative updates for candidate fc1 rows and fc2 columns.
- Pilot: not applicable to this read-only audit; no training, GPU, CUDA, or diagnostic backward.
- Stopping conditions: finish source/artifact audit and reproducible calculations; do not extend to new corpus reads requiring run allocation, checkpoint downloads, or GPU use.
- References: MiniPLE source and local experiment artifacts; external sources, if used, are scoped in the report.

## 6. Results

### Source and measurement inventory

`model.py` implements `fc1(norm(x)) -> ReLU(z)^2 -> fc2`: stock shapes are `[B,T,640] -> [B,T,3072] -> [B,T,3072] -> [B,T,640]`. The config has 18 blocks, 3,072 intermediate channels per block, and 146,496,016 trainable parameters. `_zero_init_residual_projections` zeros every `mlp.fc2.weight` after normal Linear initialization.

`scripts/probe_ffn.py` uses CPU FP32 and SDPA for the existing JSONs. Its fc1 forward hook counts `z>0` by channel over positions (integer counts; denominator `positions=8,192` per channel). Since ReLU² is positive iff `z>0` in these FP32 measurements, the proxy gives per-channel firing rate. The fc2 pre-hook records statistics on the post-ReLU² tensor, cast to FP32: nearest-rank p99.9 per input sequence, maximum, counts/fractions above 15 and 50 (denominator `positions*d_ff=25,165,824`), sum of squares, and excess-over-50 norm. The JSON saves all 3,072 counts per layer, positions, panel row IDs and SHA-256, checkpoint SHA/update count, state hash, seed, dtype/backend, versions, parameter count, and timing. It does not save raw activations, document IDs, per-document rates, gradients, or updates. The local `docs/idea/ffn_diagnostics.py` adds the frozen-output counterfactual `fc2(clip(A,c))` vs `fc2(A)` and checks logits/state invariance; its CSV has 72 layer × panel × checkpoint rows.

### Reproduced counts from existing artifacts

All five files named in `docs/idea/ffn_diagnostics_artifacts/SHA256SUMS` matched their listed SHA-256 in this session. I recalculated the following from the two JSONs; each panel has 8,192 positions, 3,072 channels and 25,165,824 position-channel elements per layer (452,984,832 elements across 18 layers). The current `stage1_l2.bin` is 3,000,000,002 bytes; reading only the eight selected 4,096-byte rows per panel reproduced both JSON panel hashes exactly. The panels are byte-disjoint (`rows 0–3` vs `100256–100259`); document-disjointness is not established by these artifacts.

| Checkpoint / panel | Positive fc1 counts / denominator | Activity | Element sparsity | Channels with zero counts |
|---|---:|---:|---:|---:|
| Init / rows 0–3 | 226,517,581 / 452,984,832 | 50.0056% | 49.9944% | 0 / 55,296 |
| Init / rows 100256–100259 | 226,575,300 / 452,984,832 | 50.0183% | 49.9817% | 0 / 55,296 |
| 18,310 updates / rows 0–3 | 91,324,408 / 452,984,832 | 20.1606% | 79.8394% | 2 / 55,296 |
| 18,310 updates / rows 100256–100259 | 85,663,543 / 452,984,832 | 18.9109% | 81.0891% | 3 / 55,296 |

Across final-checkpoint layers, the mean activity rate ranges from 6.50% to 37.96% in panel 1 and 6.75% to 35.11% in panel 2 (equivalently, layer element sparsity ranges 62.04–93.50% and 64.89–93.25%). Layer 2 mean activity is 6.50%/6.75%; layer 18 is 37.96%/35.11%. Zero-count identities at the final checkpoint: layer 1 channel 119 and layer 2 channel 164 are zero in both panels; layer 2 channel 1357 is additionally zero only in panel 2. Thus two channel identities repeat across the two final panels, while three channel-panel observations are zero. At initialization every channel has at least one positive preactivation in both panels. The two repeated final zeros therefore do not persist across these two checkpoints.

Spearman correlation of per-channel firing-rate ranks between the two panels, calculated separately by layer, ranges 0.557–0.635 at initialization (mean 0.595) and 0.256–0.604 at the final checkpoint (mean 0.421). This is only rank agreement between two token-disjoint slices, not evidence that rare units are useful or useless. No per-token activation vector was saved, so a distribution of sparsity across individual tokens cannot be reconstructed. The aggregate per-element figures above are reproducible.

Precision/backend/sample/checkpoint lineage: both artifacts say CPU, `torch.float32`, SDPA, PyTorch 2.8.0+cu128, NumPy 2.5.5, Python 3.12.4, seed 1337; init has zero completed updates, final has 18,310. JSON SHA values are `d9ee0db191162e6b6c6110e08671a36b09a449593e71e28f80ef679d4a0bbc31` (init) and `87b48b1304d56c722597f6d65276802317d2bd604b915b0709464f765e8e5759` (final); the final artifact records model checkpoint SHA `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a`. The local diagnostic note records the training-source revisions and full training-bin hashes: `stage1_l2.bin` `9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454`, `decay_l2.bin` `138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007`, `decay_l3_qa.bin` `1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c`, and `decay_l3_style.bin` `4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de`. The tokenizer SHA is `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`; the separate frozen validation SHA is `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`. These full-file hashes are recorded in the local diagnostic note, not recomputed in this session; I rechecked the selected training slices and the frozen-reference verifier. `scripts/verify_artifacts.py --checkpoints none` passed on the worktree and verified the bundled validation/tokenizer manifest. Validation was not used for channel selection or treatment.

### Gradients and optimizer behavior

From `model.py`, the derivative reaching `fc1` through the FFN is multiplied by `W2ᵀ`; with `fc2.weight == 0`, `fc1.weight.grad` is exactly zero on the first backward (for finite downstream gradients), while `fc2` can receive a nonzero gradient from positive ReLU² activations. I added a small synthetic CPU test in `tests/test_probe_ffn.py` for precisely this property; it passes. This is the expected consequence of the initialization, not evidence that it harms the run.

`train.py` accumulates gradients across microbatches, unscales when applicable, clips the global norm, steps the optimizer, then clears gradients. Both FFN matrices are rank-2 hidden weights and are assigned to Muon; Muon momentum is initialized separately, uses Nesterov/orthogonalization, and applies decoupled weight decay when `grad is not None`. Therefore zero `fc1` gradient on update 1 does not imply zero weight delta: the zero tensor still reaches Muon and decay can shrink the weight. From the second update onward, nonzero `fc2` weights can pass gradient to `fc1`. The final WSD update has LR zero, so a zero parameter delta there would also not prove dormancy. Existing `metrics.jsonl` optimizer RMS and global gradient norm are aggregate log-point statistics, not channel-resolved histories. No local artifact contains per-channel gradient-zero frequency or update ratios.

### Existing evidence boundary

- **Per-token sparsity:** expected ReLU² zeros; this probe does not retain per-token vectors or report a per-token distribution.
- **Panel dormancy:** a channel had zero `z>0` events in 8,192 positions. At final, two identities repeat across both small panels and one is panel-specific; at init, none are zero.
- **Persistent dormancy:** not established. The repeated final zeros are active at init, the sample is tiny, panels lack document IDs, and there are no intermediate checkpoints.
- **Negligible gradients/updates:** unmeasured on real train documents. Only first-backward initialization behavior is confirmed synthetically; no optimizer-step history is channel-resolved.
- **Conditional specialization:** plausible and not tested. Aggregate rates and rank consistency cannot identify activation tied to documents, tokens, position, or context.
- **Dead neuron:** not demonstrated; a finite forward sample cannot prove no response over relevant support or no useful contribution.

## 7. Interpretation and decision criteria

The existing outputs show substantial element sparsity after training (about 80%) but almost all channels fire at least once in each 8,192-position final panel. This supports ordinary sparse-per-token behavior and a very small amount of panel-level inactivity. It neither proves a useful sparsity problem nor rules out rare, document-conditional channels. The limited evidence against persistence is that the two repeated final-panel zeros are not zero at initialization; the evidence for further diagnosis is their repeated zero count at the final checkpoint. Neither side resolves gradients, updates, documents, or task relevance.

For any **new** train-only measurements, lock these operational triage criteria before sampling; do not apply them retroactively to the two old panels:

1. Use at least 100 distinct document-hashed contexts in each of at least four byte-disjoint train panels, with documents disjoint across panels and samples stratified by training source, and at least two checkpoints (early and late; record exact update and LR phase). Report raw counts and denominators. Treat document as the resampling unit; use a source-stratified document-cluster bootstrap, not token-level IID confidence intervals.
2. A low-activity candidate must have per-document firing rate `positive_counts/positions <= 0.001` in at least 95% of sampled documents in every panel/checkpoint, and the 95% cluster-bootstrap upper bound for the document-weighted mean must also be `<= 0.001` in every panel/checkpoint. This 0.1% cutoff is an operational screen, not a biological or literature definition of death.
3. Over 250 consecutive actual optimizer updates in each sampled window, require exact-zero applied gradient on at least 95% of updates and median / 95th-percentile `||g_channel||₂/(||W_channel||₂+eps)` no greater than `1e-6 / 1e-5`. Require separately for the `fc1` row and matching `fc2` column that median / 95th-percentile `||ΔW_channel||₂/(||W_channel||₂+eps)` is no greater than `1e-5 / 1e-4`. Record `grad is None`, exact-zero tensors, skipped scaler steps, LR, global clipping factor, momentum, and decay separately; these thresholds are operational and must be fixed before collecting new measurements.
4. Only if at least one channel passes all activity, gradient, and update criteria at both checkpoints, run a frozen-checkpoint local ablation on a separate train-document holdout. Zero the channel after ReLU² and compare paired ordinary next-token CE using identical contexts/targets. A candidate set advances to a retraining intervention only if the document-bootstrap upper bound on relative CE degradation is at most 0.1%. This ablation measures local dependence of current weights; it does not estimate a retrained model's quality or runtime.
5. A no-go for pruning/intervention follows if activity reappears across panels/checkpoints, gradients or updates exceed the thresholds, the uncertainty interval crosses a criterion, or local ablation shows a larger CE effect. A retraining test, if later justified, still needs a matched stock control on the same reconstructed corpus and the frozen validation protocol only for final evaluation, never channel selection.

For each candidate, collect `fc1` gradient norm over row `j` and `fc2` gradient norm over column `j` after full microbatch accumulation and global clipping, immediately before optimizer step; report both pre-clip and applied values if feasible. Snapshot weights immediately before/after each real optimizer step and calculate relative row/column deltas. Muon orthogonalizes full matrices, so per-channel updates depend on the other rows/columns; log decay-only and momentum contributions separately using a cloned optimizer state if isolating components. Stratify samples by warmup, stable LR, cooldown, and zero-LR final step. Do not infer update dormancy from the final zero-LR update or from the aggregate Muon RMS.

### Research context

Primary work motivates checking context specialization and separating gradient from update, but does not transfer a MiniPLE result: Elena Voita, Javier Ferrando, and Christoforos Nalmpantis, “Neurons in Large Language Models: Dead, N-gram, Positional” (Findings of ACL 2024, DOI 10.18653/v1/2024.findings-acl.75; OPT 125M–66B, ReLU FFNs) report both corpus-inactive units and token/n-gram/position specialization. Mor Geva, Avi Caciularu, Kevin Wang, and Yoav Goldberg, “Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space” (EMNLP 2022, DOI 10.18653/v1/2022.emnlp-main.3; GPT-2 FFNs) analyze how individual FFN vectors contribute to vocabulary-space updates. Trenton Bricken, Xander Davies, Deepak Singh, Dmitry Krotov, and Gabriel Kreiman, “Sparse Distributed Memory is a Continual Learner” (ICLR 2023, arXiv:2303.11934v1; SDM-modified MLP continual-learning task) motivate separating current gradients from optimizer-state updates. These are measurement analogies on different models/tasks, not evidence about MiniPLE's ReLU² model.

## 8. Cost and limitations

No training, GPU backward, external compute, data generation, downloads, or validation-driven selection occurred. Recalculation read two small JSONs and only 32 KiB of selected train-token rows per panel hash; the complete diagnostic artifacts are small. The configured training corpus exists locally and metadata records source revisions, but the experiment worktree does not include ignored data or the rest of `docs/idea`; the two aggregate diagnostic JSONs have now been copied byte-for-byte into the experiment evidence folder. Only the final stock checkpoint is present in the primary workspace; no 250-update or intermediate checkpoints were found. Full-corpus full-file hashes were not recomputed in this session. Existing panels cannot support document-level uncertainty or temporal persistence.

Verification in this session: targeted FFN tests passed 5/5 on the Windows venv; `scripts/verify_artifacts.py --checkpoints none` passed; `scripts/check_starter.py` passed in WSL; the full WSL suite could not import five modules because NumPy is absent there; the full Windows suite ran 35 tests with 33 passing and two environment errors (mapped-file cleanup lock and unavailable symlink privilege). The new test passed in the targeted Windows run; the WSL full suite could not import its module because NumPy is absent. No dependencies were installed. `git diff --check` passed after formatting cleanup.

## 9. Artifact index and references

- Worktree code: `scripts/probe_ffn.py`, `tests/test_probe_ffn.py`, `model.py`, `train.py`, `muon.py`
- Experiment record: `experiments/ffn-dormancy-diagnosis/EXPERIMENT.md`
- Reproducible frequency analysis: `experiments/ffn-dormancy-diagnosis/plot_existing_counts.py` and `figures/existing_frequency_diagnostics.png`
- Shared aggregate evidence: `experiments/ffn-dormancy-diagnosis/evidence/stock_init_cpu.json` and `stock_18310_cpu.json` (byte-for-byte copies; SHA-256 values recorded in the 2026-12-08 addendum). The original JSONs, analysis helper, layer-level CSV/PNG/SVG plot, and `SHA256SUMS` remain in the primary workspace's ignored `docs/idea/` directory.
- Frozen validation/tokenizer hashes are distinct from training-source and selected-panel hashes; validation was not used for channel or threshold selection.
- Voita, Ferrando, and Nalmpantis (2024): https://aclanthology.org/2024.findings-acl.75/
- Geva, Caciularu, Wang, and Goldberg (2022): https://aclanthology.org/2022.emnlp-main.3/
- Bricken, Davies, Singh, Krotov, and Kreiman (2023, arXiv v1): https://arxiv.org/abs/2303.11934

## 10. Outcome

**Recommendation: collect more train-only measurements; do not yet run a GPU intervention pilot or claim persistent dormancy.** The current evidence is enough to prioritize a document-disjoint activity/gradient/update diagnostic but not enough to justify changing the FFN. A local frozen-weight ablation is the next intervention gate only after the preregistered candidate criteria pass. No CE improvement or harm is measured.

## 11. Requested expanded-panel follow-up (2026-12-07)

### Pre-registered procedure

- Authorization: the user requested proceeding with the local test in the existing isolated experiment worktree. Existing restrictions remain: no GPU training/backward, no downloads, no data regeneration/copy, no validation-based selection, and no integration.
- Estimand: document-weighted per-channel `fc1` positive-preactivation rate on the reconstructed train corpus, at the supplied stock 3B checkpoint. This is a forward-only screening measurement; it cannot establish gradient/update dormancy or neuron death.
- Data: train-only `stage1_l2.bin`, `decay_l2.bin`, `decay_l3_qa.bin`, and `decay_l3_style.bin` from the existing reconstructed corpus. Use the `<|bos|>` token delimiter from its metadata to identify documents. Do not read `val_l2.bin`.
- Sampling plan: seed 1337; four panels of 250 distinct documents each, disjoint across panels and balanced as evenly as possible across the four train streams (62/63 documents per stream per panel). For each sampled document, probe at most its first 2,048 tokens beginning at its BOS; shorter documents use their full available length. Hash each sampled document token span and each source file; record per-document denominators. No raw activations are to be saved.
- Primary screen: preserve the previously specified threshold `positive_count / positions <= 0.001`; flag a provisional channel only if at least 95% of sampled documents in every panel satisfy it and the source-stratified document-cluster 95% bootstrap upper bound on the document-weighted mean is also at most 0.001. These are operational triage thresholds fixed before the new sample, not a definition of death. Report all-channel rates, per-source results, panel overlap, and uncertainty whether or not candidates pass.
- Limit: the supplied checkpoint may have been trained on historical slices different from the reconstructed corpus. Report this as a model-on-reconstructed-corpus diagnostic, not as measured exposure on the checkpoint's exact training stream. Persistent training-time dormancy additionally requires trusted optimizer/checkpoint history and channel-resolved gradient/update measurements.

### Preflight and execution status

| Run ID | Date/time and timezone | Variant | Actual configuration | Command/reference | Outcome | Evidence | Errors/anomalies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `artifact-preflight-01` | 2026-12-07 Europe/Rome | stock 3B checkpoint integrity | read-only verifier; no model load or probe | `.venv\\Scripts\\python.exe scripts\\verify_artifacts.py --checkpoints 3b` from primary workspace | BLOCKED | stdout: validation manifest passed; checkpoint byte-count check failed | expected 1,407,273,735 bytes, found 1,407,273,863 bytes (+128). The verifier exited 1. |

No expanded-panel inference, corpus scan, checkpoint load, backward, training, or GPU operation has been started. The checkpoint must not be used or edited while it fails the repository verifier. The planned test is blocked until an already-local trusted checkpoint matching the repository manifest is made available; obtaining or repairing it is outside this run's authorization. No data or checkpoint was downloaded, regenerated, copied, truncated, or otherwise changed.

Integration, commit, push, merge, checkpoint/data downloads, and training remain out of scope.

## 12. Existing-JSON frequency sensitivity (2026-12-08)

The two existing JSONs were reread from the primary workspace's ignored `docs/idea/ffn_diagnostics_artifacts/` directory and copied byte-for-byte to this experiment's `evidence/` folder for review. The experiment-scoped `.gitattributes` keeps their original CRLF bytes unchanged in Git so the source SHA-256 values remain verifiable: initialization `d9ee0db191162e6b6c6110e08671a36b09a449593e71e28f80ef679d4a0bbc31`; 18,310 updates `87b48b1304d56c722597f6d65276802317d2bd604b915b0709464f765e8e5759`. I reconstructed each channel's frequency as its integer `positive_counts` divided by that layer's recorded `positions` (8,192), concatenating all 18 layers (55,296 channels). These are exploratory threshold summaries of the same two fixed panels, not new samples or preregistered tests.

| Checkpoint / panel | Frequency quantiles (min, p1, p5, p25, median, p75, p95, p99, max) | Channels with rate `<0.1%` / `<1%` / `<5%` / `<10%` / `<20%` |
| --- | --- | --- |
| Initialization / P1 | 0.3431, 0.3947, 0.4224, 0.4669, 0.5001, 0.5327, 0.5787, 0.6071, 0.6727 | 0 / 0 / 0 / 0 / 0 |
| Initialization / P2 | 0.3210, 0.3684, 0.3988, 0.4554, 0.5002, 0.5444, 0.6023, 0.6332, 0.6797 | 0 / 0 / 0 / 0 / 0 |
| 18,310 updates / P1 | 0, 0.0286, 0.0507, 0.1060, 0.1726, 0.2705, 0.4482, 0.5984, 0.9996 | 3 / 47 / 2,670 / 12,510 / 32,246 |
| 18,310 updates / P2 | 0, 0.0177, 0.0361, 0.0864, 0.1534, 0.2614, 0.4578, 0.6078, 0.9999 | 7 / 179 / 5,402 / 16,891 / 34,726 |

The `<0.1%` bucket is equivalent to at most 8 positive positions in these panels; it includes zero-count and low-but-nonzero channels. The exact zero-count identities remain the two shared channels plus one additional channel per panel as reported above. The broader threshold buckets differ substantially between panels, so thresholds on these small panels are descriptive sensitivity checks only. The measured median final-panel firing rates are 15.34% and 17.26%; neither the marginal distribution nor this difference gives document-level uncertainty or functional importance.

The existing `stock_cpu_fp32.png` is a layer-level plot of maxima, activation-tail fractions, clipping perturbations, and `fc2` RMS. It is not a neuron-frequency histogram or layer-by-neuron heatmap. The current artifacts do not contain per-token vectors, per-neuron activation magnitudes/RMS, gradient or update histories, per-neuron output-contribution estimates, token contexts, or frozen-evaluation ablations. Consequently the requested sparsity-per-token plot, temporal/transition plots, activity-gradient/contribution plots, ablation curves, and top-context examples cannot be reconstructed from them.

Current read-only checkpoint preflight in the primary workspace: `python scripts/verify_artifacts.py --checkpoints 3b` still passes the frozen validation manifest but fails the 3B checkpoint byte-count check (expected 1,407,273,735; found 1,407,273,863, 128 bytes over). No model load or follow-up probe was attempted. The experiment worktree itself has no `baselines/3b/final_l3_mix.pt`. The expanded-panel procedure therefore remains blocked; no downloads, repairs, copying, training, or GPU use occurred.

## 13. Cross-track recommendations

| Track | Recommendation from current evidence |
| --- | --- |
| Activation | Preserve the distinction between per-token ReLU² sparsity and per-channel population frequency. Next collect source-stratified, document-disjoint train-only panels with per-document denominators; keep GELU/SiLU comparisons on continuous magnitude/RMS and variance rather than positivity. |
| Clamp | Do not use the current summaries to justify a clamp. The fixed-weight layer-level clipping perturbation is not a task-quality effect; any clamp needs a separate matched stock control and frozen full-vocabulary CE evaluation. |
| Initialization | Keep initialization fixed in the activation diagnosis. Zero-initialized `fc2` explains the synthetic first-backward zero gradient at `fc1`; it does not establish persistent low gradient after training. Test initialization only as a separate matched training factor. |
| Neuron recycling | No-go for reinitialization or recycling. First establish persistence across documents/checkpoints, channel-level applied gradients and actual deltas, then compare held-out paired ablation against equal-size rare, frequent, magnitude-selected, and repeated random groups. |
| Parameter allocation | No evidence currently supports reducing or redistributing the 55,296-unit FFN. Per-token zeros and low panel frequency do not measure recoverable capacity; require causal ablation and a matched retraining comparison before changing width/depth allocation. |

These are recommendations, not new measurements or approval for training, checkpoint acquisition, code changes, or integration.

## 14. Reproducible frequency visualization (2026-12-08)

The requested figures that are derivable from the retained counts were generated by running `python experiments/ffn-dormancy-diagnosis/plot_existing_counts.py` with the project's existing Python 3.12 environment. The script validates dimensions, layer identities, count bounds, unchanged model state, and exact logits with/without hooks before plotting. Output: `experiments/ffn-dormancy-diagnosis/figures/existing_frequency_diagnostics.png`. It contains the frequency histogram, layer × neuron heatmap, neuron × checkpoint/panel heatmap, exploratory threshold transition matrix, and sparsity at the two observed endpoints. The checkpoint axis is only initialization versus 18,310 updates; the panels are fixed and not document-identified. The transition cutoffs are exploratory, not preregistered. The requested dormancy-score, token-level sparsity, gradient/contribution scatter, ablation, and context plots remain unavailable from these JSON summaries.
