# Experiment: MiniPLE 1-Sqrt Learning-Rate Cooldown

## Metadata
- Experiment ID: miniple-cooldown-1-sqrt
- Date: 2026-12-07
- Status: PLANNED; implementation prepared, no training run
- Branch: madilardi/dev_cooldown-1-sqrt
- Base: madilardi/dev at 01d09ab612d637fa39cc48d17b1344519b886582
- Worktree: C:/Users/adila/AppData/Local/Temp/miniple-cooldown-1-sqrt
- Owner: Adila Madilardi
- Initial primary workspace: C:/Users/adila/Downloads/Master Degree Data Science/FDS/final_project, madilardi/dev, HEAD above, clean staged/unstaged/untracked.

## 1. Objective
Compare stock linear cooldown with lr(u)=lr_max*(1-sqrt(u)) on MiniPLE at 2,999,910,400 predicted tokens using frozen full-vocabulary next-token validation CE.

## 2. Motivation
A result at another scale/recipe motivates a hypothesis only. Track A requires stock control on the same reconstructed corpus.

## 3. Hypothesis
Treatment lowers final frozen-protocol CE versus a matched stock control. Equal/higher CE rejects; unverifiable matching or differences within run variability are inconclusive.

## 4. Baseline
Stock linear schedule at base SHA above. Historical CE 3.0081611946225166 used different training slices and is context, not causal control.

## 5. Experimental design
- Arms: stock linear and 1-sqrt; only curve differs.
- Hold fixed: warmup/stable/cooldown update bounds, data mixture/objective transitions, seed 1337, random initialization, model/parameter count, optimizer/group peak LR, batch geometry, corpus/order, tokenizer, frozen validation/order/scoring.
- Data: reconstructed data/ultrafineweb_3b. Before accepting control verify commit, full config, seed, train hashes, data order and schedule; record source manifest and tokenizer/validation SHA256.
- Model/config: actual launcher configuration, fully resolved config recorded at run.
- Environment/software/precision/backend/compile/cache/hardware: record at run; currently unavailable.
- Replication: matched seed 1337 pair first; more seeds only under separate allocation.
- Bias/limits: one seed preliminary; historical data differs; short pilots ending before cooldown prove nothing about curve quality.

## 6. Success criteria
Lower final full-vocabulary CE at exactly 2,999,910,400 with matched lineage; higher is regression, indistinguishable or unmatched is inconclusive. Report CE/token curve and HellaSwag acc_norm, PIQA acc, ARC-Easy acc, ARC-Challenge acc_norm. Sampled/auxiliary losses are not primary.

## 7. Execution procedure
Candidate parser/launcher inspected: `GPU_ID=0 OUT_DIR=runs/cooldown_1_sqrt bash scripts/train.sh` on authorized POSIX environment. Control uses same command/config from separate stock checkout and output directory. Record exact command, resolved config and hashes. Follow docs/SETUP.md data preparation and `python train.py --data-dir data/ultrafineweb_3b --validate-data-only`. Evaluate each 40,960,000 consumed-token grid point (record overshoot) and exact final budget. Training, GPU pilot, rental, provisioning, costs and external services are NOT AUTHORIZED. Local implementation/docs/CPU checks/commits only.

## 8. Execution log
No runs authorized or executed.

## 9. Results
Final CE: pending for both arms; no measured results.

## 10. Analysis
CPU schedule correctness does not establish model quality.

## 11. Conclusion
INCONCLUSIVE: no model runs.

## 12. Recommendation
INVESTIGATE after resource allocation and matched-control/data lineage verification.

## 13. Integration proposal
None; integration not authorized.

## 14. Evidence and artifacts
Keep raw logs/checkpoints outside version control. Existing metrics JSONL logs variant, step/tokens/stage/u, per-group effective LR, training-objective definition/loss, throughput and validation records; start event carries schedule/config/arguments. Add run-side hashes, exact commit/command, environment, benchmark outputs, timing/memory/cost, retries/replay/anomalies before analysis. No GPU evidence exists.
