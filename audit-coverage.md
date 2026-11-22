# Audit coverage ledger

## Start state

- Audit initiated 2026-11-22 (Europe/Rome), per user request; repository treated as read-only except these three requested root reports.
- Branch: detached `HEAD`; commit `ab78ea34b49edc000e8dc05128857ce6b036c721`.
- Initial Git state: `?? wiki/`; no tracked modifications reported. This pre-existing untracked directory was excluded and preserved.
- Git initially rejected access due dubious ownership. Read-only Git commands then used command-scoped `-c safe.directory=...`; global Git configuration was not changed.
- Languages: Python and Bash, with Markdown/JSON/JSONL and baseline chart artifacts. Single research toolkit, not a monorepo or deployed service.

## Commands executed

| Command | Result / impact |
|---|---|
| `Get-ChildItem -Force`, recursive file inventory | Read-only structure inventory |
| `git status --short --branch` / `git rev-parse HEAD` / `git branch --show-current` | First calls blocked by safe.directory; scoped read-only calls succeeded; detached HEAD and `wiki/` found |
| `rg --files` and PowerShell `Select-String` searches for entrypoints, symbols, options, I/O, deserialization and call sites | Read-only source inventory; one initial `rg` glob invocation was invalid under PowerShell and retried without changing files |
| Read `AGENTS.md`, `README.md`, `docs/PROTOCOL.md`, `TRACKS.md`, `SETUP.md`, `DISTRIBUTION.md`, `CODE_GUIDE.md`, `BASELINE.md`, `VERIFICATION.md`, `DELIVERABLES.md`, `INSTRUCTOR.md`, `READING.md`, `presentation/README.md`, requirements, ignore/config and manifests | Project contracts and commands reviewed |
| `python scripts/check_starter.py` | Failed before completion: Python 3.14 default cp1252 decoder raised `UnicodeDecodeError` while reading `tokenizer_utils.py`; source uses unqualified `Path.read_text()`. The documented install/runtime environment is Linux/Python 3.12; Windows is not a supported install target and this check also invokes Bash. Recorded as host limitation, not confirmed supported-platform defect. |
| `python -m unittest discover -s tests -v` | 11 test cases discovered: downloader tests passed (5); artifact verifier tests passed except symlink case (Windows `WinError 1314`); 3 modules could not import because PyTorch/Hugging Face Hub are absent. Suite incomplete; no application-level failure established. |
| `python scripts/verify_artifacts.py --checkpoints none` | Passed; all three frozen validation manifest entries verified. Optional checkpoint selection was correctly omitted. |
| Read-only independent specialist reviews (6 agents) | Bounded categories: correctness/business logic; resilience/concurrency; security; API/config; filesystem/persistence; tests/dead code. No agent modified files. |

No build, lint, type-check, GPU training, live download, dataset reconstruction, benchmark run, generation, or destructive command was executed. No dependencies were installed.

## Scope inspected

| Surface | State | Evidence/limitations |
|---|---|---|
| Root runtime modules (`model.py`, `train.py`, `prepare_data.py`, `muon.py`, `sampled_softmax.py`, `attention_sinks.py`, `tokenizer_utils.py`, `validation_reference.py`, `data_progress.py`, `inference.py`, `loss_plots.py`) | Complete static review | Entrypoints, helpers, persistence, callers reviewed; CUDA not run |
| `scripts/` Python/Bash | Complete static review | Parsers, launcher, install/debug, download, verify, evaluator, generator, starter checker reviewed |
| `tests/` | Complete source review; partial execution | Five unittest modules; execution constraints above |
| API/integration contracts | Complete for repository-present interfaces | CLI, datasets, Hugging Face, GitHub release, harness, CUDA integrations; no web APIs exist |
| Persistence/data integrity | Complete static review | Local binary streams, metadata, progress, checkpoints, metrics, reports, plots, manifests |
| Security | Complete static review of reachable code paths | Pickle trust boundary identified and compared with docs; no untrusted payload executed |
| Configuration | Complete static review | CLI, launcher environment, model config, JSON distribution, requirements |
| End-to-end workflows | Partially reviewed | Preparation→training, launcher→training, download→loss scoring, benchmark, generation, plot flows traced statically; dynamic GPU/network flows unavailable |
| `docs/`, templates | Complete for task/setup/protocol documents; remaining docs inventoried | Instruction and intended-versus-implemented feature contracts cross-checked |
| `baselines/` | Partially reviewed | Manifests, validation bytes and metadata verified. Historical metrics and provenance reviewed; no full checkpoints present/loaded. Binary archives/figures not exhaustively decoded. |
| `presentation/` | Partially reviewed | README only; PPTX/PDF excluded as generated/binary presentation content |
| `wiki/` | Not reviewed | Pre-existing user data, untracked and outside core runtime inventory |
| External services, live data, paid APIs | Not reviewed / not applicable | Deliberately no production, live dataset or remote release access |

## Coverage by functionality and specialist category

| Category | State | Summary |
|---|---|---|
| Entrypoints | Complete static classification | All repository runtime scripts and shell launchers identified |
| Feature inventory | Complete for implemented code | Research tasks called future work distinguished from executable features |
| Correctness/business logic | Complete static review | No high-confidence functional defect accepted; runtime kernels remain unverified |
| Error handling/resilience | Complete static review | Concrete concurrency and interruption risks retained separately from bugs |
| Security | Complete static review | Trusted checkpoint pickle behavior is explicit; no concrete bypass/secret exposure found |
| Concurrency/races | Complete static review | Per-output launcher locks and unlocked shared-data/direct-entrypoint cases mapped |
| API/contracts/configuration | Complete static review | CLI and integration contracts traced; tokenizer identity risk noted as operational/reproducibility concern |
| Persistence/transactions | Complete static review | File writes, staging, metadata and integrity checks inspected; no DB transactions exist |
| Filesystem/resources | Complete static review | Paths, temp files, manifests, writes, cleanup and local artifact validation inspected |
| Tests vs implementation | Complete source review, partial execution | Test intent and gaps recorded; runtime tests limited by missing dependencies/platform privilege |
| Dead/unreachable/duplicate | Complete static review | No definite dead production handler/function found; dynamic optional paths cannot be proven |

## Findings submitted for independent verification

- Shared `DATA_DIR` preparation can race when two launcher invocations use different `OUT_DIR` values; each output lock is independent, and target stream files are opened in write/truncate mode. **Retained as design/operational risk**, not reproduced under parallel execution.
- Direct simultaneous `train.py` runs can share output directory, append metrics, and write the same checkpoint temp path; this bypasses the launcher's lock. **Retained as design/operational risk**, nonstandard direct concurrent invocation.
- A force-killed progressive preparation can leave a progress record; PID reuse may fool the process-liveness check and cause an indefinite wait. **Retained as low-likelihood design risk**, not reproduced.
- Concurrent plot watchers use common `.tmp` filenames. **Retained as low-impact design risk**, not stress-tested.
- Evaluation JSON writes overwrite the destination in place; interruption during serialization may leave a partial prior report. **Retained as data-integrity risk**, not interruption-tested.
- Benchmark/generation accept a data directory whose tokenizer is only structurally/probe validated, so a substituted same-size tokenizer can change token semantics. **Retained as reproducibility/design risk**; normal documented path is frozen data directory.
- Full checkpoint loaders enable pickle. **Retained as documented security trust-boundary risk**; official downloader hash-checks selected assets; no malicious file execution performed.

## Candidate findings discarded

- `--check-validation-only` was alleged to truncate an existing prepared dataset. Discarded: `prepare_data.py:323-324` unconditionally raises when `metadata.json` exists before entering the validation-only branch. Prepared datasets have this metadata.
- Windows cp1252 failure in `scripts/check_starter.py` was initially considered a verified encoding bug. Downgraded/discarded as a supported-platform bug: project installation and launcher instructions target Linux/Python 3.12 and Bash; the failure establishes incompatibility in this audit host, not a failure in the stated runtime. It remains a local execution limitation.
- Untrusted PyTorch checkpoint deserialization was not filed as an undocumented security bug: the full-checkpoint pickle trust boundary and trusted-source restriction are explicitly documented. Loading an arbitrary untrusted checkpoint remains unsafe by design.
- Missing PyTorch/Hugging Face modules and Windows symlink privilege failures are environmental blockers, not product defects.

## Surfaces not reviewed / blockers

- Linux x86_64/Python 3.12/CUDA/RTX 3090 environment absent; no optional CUDA kernels, performance, numerical, compiler or cache behavior verified.
- No PyTorch or Hugging Face Hub in the active Python 3.14 environment; therefore training/data unit tests could not import.
- Windows process could not create symlinks for one security test.
- No live Hugging Face/GitHub interaction, reconstructed training corpus, optional full checkpoint, task data or GPU allocation was accessed.
- No independent dynamic race/stress/recovery reproducer was run; operational risks are supported by static paths and triggers.
- No exact source line-by-line execution coverage metric is claimed; denominator is undefined.

## Final stopping rationale

Every identified source entrypoint and major implemented feature has a static execution path, dependency, persistence side effect, and test status in `functionality-map.md`. Cross-module workflows were traced, specialist reviews completed, candidate claims were cross-checked against guards/contracts, and no new executable feature or high-confidence defect emerged from the coverage pass. Further meaningful coverage requires the documented Linux/CUDA/dependency environment or deliberately concurrent/local stress runs. The audit stops at that boundary rather than claim complete runtime verification.
