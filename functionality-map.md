# Functionality and architecture map

## Executive architecture summary

MiniPLE is a single-project Python/PyTorch research assignment and training toolkit. It has no web service, database, user-account system, message broker, or production deployment layer. Its core workflow reconstructs a token corpus from pinned Hugging Face datasets, trains a causal language model, writes checkpoints and JSONL metrics, and supports frozen loss scoring, four-task multiple-choice scoring, CUDA generation, and plot generation. Optional reference checkpoints are downloaded from GitHub Releases and verified against committed hashes.

The implementation includes pretraining for the supplied MiniPLE architecture. SFT/chat training, Italian adaptation, model/optimizer/data innovations, and corresponding task-specific evaluators are assignment work, not hidden implemented features. Historical scores and checkpoint metadata are packaged evidence; they are not produced by current runs.

## Languages, frameworks, and build systems

- Python (runtime, CLI, tests); Bash (Linux install/debug/train launchers); Markdown, JSON, JSONL, and SVG/PNG artifacts.
- PyTorch, NumPy, Hugging Face `datasets` (pinned to 5.0.1), `tokenizers`, `huggingface_hub`, tqdm, matplotlib; optional CUDA FlashAttention, Liger, and `torch.compile` for training/inference.
- `lm-evaluation-harness` is pinned to a Git revision in `requirements-eval.txt` for multiple-choice evaluation.
- No package/build metadata, web framework, migration system, or container build is present. Tests use `unittest`; `scripts/check_starter.py` is a separate syntax/launcher contract checker.

## Repository structure

| Area | Purpose | Coverage |
|---|---|---|
| Root Python modules | model, optimizer, training, data, loss, tokenization, inference | Complete static review |
| `scripts/` | CLI utilities, launch/install/debug, evaluators, generator, artifact verification/download | Complete static review |
| `tests/` | CPU-oriented unit and integration-like fixture tests | Complete source review; execution blocked in this environment as detailed in `audit-coverage.md` |
| `baselines/` | frozen validation/tokenizer, historical metrics, manifests and provenance; large checkpoint files optional | Metadata and validation artifacts reviewed; no checkpoint deserialization |
| `docs/`, `templates/` | assignment contract, setup, protocol, tracks, deliverables and report templates | Relevant docs read |
| `presentation/` | presentation links and notes README; binary slides excluded | README reviewed; binaries not inspected |
| `wiki/` | pre-existing untracked user content | Excluded and preserved |

## Entrypoints

| Entrypoint and invocation | Inputs | Main path and outputs | Dependencies/side effects |
|---|---|---|---|
| `prepare_data.py:main`, `python prepare_data.py ...` | pinned source/revision, tokenizer/reference, budgets, output path | stream → tokenize → document-disjoint packing → validation/hash checks → metadata and binary token files | Hugging Face Hub/network, local cache, CPU/disk; writes data directory; optional progressive progress records |
| `scripts/train.sh` | environment overrides and optional `--resume PATH` | output lock → optional preparation → CPU corpus validation → GPU wait → `train.py` | Bash, `flock`, `nvidia-smi`, Python/CUDA; writes run logs/status and starts GPU training |
| `train.py:main`, direct `python train.py ...` | data directory, schedule/model/optimizer/backend options, optional checkpoint | validates data → constructs model/loaders/optimizer → accumulates gradients → validation/checkpoint/log loop | PyTorch, optional CUDA kernels; reads memmaps/checkpoint, writes checkpoints and metrics |
| `scripts/check_starter.py:main` | no CLI arguments | syntax and shell parse checks, parser defaults, launcher behavior using temporary inert stand-ins | Python stdlib and Bash; temporary directory only |
| `scripts/verify_artifacts.py:main` | root and checkpoint selection | validate manifest paths/records, sizes and SHA256 | local read-only hashing |
| `scripts/download_checkpoints.py:main` | required `--checkpoint`, optional repo/tag | read release config/manifests → stream bounded download to temp → hash/size check → no-overwrite hard-link publish | GitHub HTTPS; writes selected baseline checkpoint |
| `scripts/evaluate_loss.py:main` | checkpoint, frozen validation dir, device/dtype/batch | strict model load → 128×2048 full-vocabulary next-token loss → JSON result | PyTorch and optional CUDA; reads checkpoint and frozen files; writes result |
| `scripts/evaluate.py:main` | checkpoint, tokenizer/data dir, tasks, batch/limit | pinned harness task configs → continuation likelihood scoring → JSON result | PyTorch, `lm_eval`, datasets/network/cache; writes result |
| `scripts/generate.py:main` | checkpoint, tokenizer dir, prompt, sampling/runtime options | encode BOS+prompt → KV prefill/decode → JSON continuations | CUDA/FlashAttention and tokenizer; reads checkpoint/tokenizer |
| `loss_plots.py:main` | one or more run directories, optional watch interval | parse `metrics.jsonl` → separate training/validation curves | matplotlib; writes PNG/SVG beside runs; watch mode repeatedly refreshes |
| `scripts/install.sh`, `scripts/debug.sh` | environment and optional data path | install pinned Linux environment / inspect CUDA-model-data setup | package index/GitHub network; installation writes `.venv` (not run) |

No scheduled job, serverless function, service daemon, database migration, webhook, or event-consumer entrypoint was found.

## Module and dependency map

```text
prepare_data.py ── tokenizer_utils.py, validation_reference.py, data_progress.py
train.py ── model.py ── attention_sinks.py
   ├── muon.py
   ├── sampled_softmax.py
   ├── data_progress.py
   └── validation_reference.py
inference.py ── model.py, attention_sinks.py
scripts/generate.py ── inference.py, model.py, tokenizer_utils.py
scripts/evaluate_loss.py ── train.py, model.py, validation_reference.py
scripts/evaluate.py ── model.py, tokenizer_utils.py, lm-evaluation-harness
scripts/train.sh ── prepare_data.py, train.py, nvidia-smi/flock
scripts/download_checkpoints.py ── scripts/verify_artifacts.py
loss_plots.py ── run metrics.jsonl
```

Dependency direction is mostly CLI → root implementation modules. No obvious circular import was found. `scripts/evaluate*.py` and `scripts/generate.py` add the repository root to `sys.path` to import root modules. Training/evaluation share model and training helpers directly, so model/config changes must preserve checkpoint serialization, evaluation and generation callers. No service/repository abstraction exists because there is no database-backed application.

## API, CLI, and integration boundaries

- **CLI contracts:** parsers in `prepare_data.py`, `train.py`, `scripts/{download_checkpoints,verify_artifacts,evaluate_loss,evaluate,generate}.py`, and `loss_plots.py`. The shell training launcher intentionally accepts only resume arguments and uses documented environment overrides.
- **Datasets/tokenizer:** Hugging Face streaming datasets at pinned revisions and a pinned tokenizer revision; data preparation validates regenerated frozen validation bytes before declaring the corpus usable.
- **Checkpoint distribution:** GitHub Release HTTPS assets; `distribution.json` selects repository/tag; local manifests constrain size/hash/path. No credentials are embedded or required for public release.
- **Benchmark evaluation:** pinned task snapshots are handed to `lm-evaluation-harness` through `MiniPLEHarness`; output records task revisions and results.
- **GPU runtime:** `nvidia-smi`, CUDA, FlashAttention, Liger and PyTorch backend interfaces. Generation is CUDA-specific; training supports configurable attention/loss/device modes at the Python CLI.
- No REST/GraphQL/RPC or frontend/backend contract exists. No production service authentication/authorization boundary exists.

Checkpoint files are full PyTorch states and are loaded with pickle support (`weights_only=False`) in resume/scoring/generation. The documentation explicitly limits these to trusted instructor-produced or self-produced artifacts. A malicious checkpoint supplied by a user can execute code under that user's process; this is a documented trust-boundary risk, not a safe general-purpose checkpoint importer.

## Persistence and external effects

- Local `.bin` uint16 token streams plus JSON metadata and progressive `.progress.json` sidecars; readers use memory maps and validate sizes, hashes, tokenizer identity and metadata.
- Run state: `metrics.jsonl`, textual status/log/lock files, `latest.pt`, milestone/final `.pt` checkpoints. Checkpoints are staged to a `.tmp` path and replaced; launcher locks are scoped to one output directory.
- Evaluation results are JSON; plots are PNG/SVG via temporary files and replacement.
- No relational/document DB, cache service, blob store, queue, or client storage. Hugging Face caches are external local cache behavior.
- External writes: dataset download/cache; optional release checkpoint download. No production service, customer data, paid API, or destructive remote endpoint is used by the reviewed code paths.

## Configuration model

- Training CLI defaults live in `train.py`; launcher recipe defaults and environment overrides (`PYTHON`, `OUT_DIR`, `DATA_DIR`, `GPU_ID`, token budget overrides, thread limits) live in `scripts/train.sh`.
- Preparation CLI defaults pin dataset and tokenizer revisions, text fields, shuffle seed/buffer, target budgets, and frozen validation/tokenizer paths.
- Model architecture defaults and serialized config are in `model.py:MiniPLEConfig`; optional runtime backend flags are set by trainer/evaluators/generator.
- `distribution.json` configures checkpoint repository/release. `requirements*.txt` defines dependencies. `.gitignore` excludes generated data, runs, virtual environments and checkpoint binaries.
- Credentials/secrets: none required for the documented public workflows; private release access is documented as external manual workflow, not handled by the downloader.

## Functionality inventory and feature-to-files-to-tests map

| Feature | Entrypoint → execution | Inputs / outputs / persistence / external effects | Tests and confidence |
|---|---|---|---|
| Corpus reconstruction | `prepare_data.py:main` → pinned L2/L3 streams → tokenizer → packing → metadata | source revisions and frozen reference → `.bin`, tokenizer copy, metadata/progress; Hub/network/cache + disk | `test_prepare_data.py`, `test_prepared_validation.py`; confirmed from code |
| Pretraining and resume | `scripts/train.sh` or `train.py:main` → loaders/mixture → model/loss/backprop/MuonAdamW → validate/log/checkpoint | prepared corpus/config/seed/checkpoint → metrics/status/checkpoints; GPU and disk | `test_prepared_validation.py`, `check_starter.py`; core model/optimizer/resume not directly covered by tests |
| Frozen validation CE | `scripts/evaluate_loss.py` → `validation_files` → `train.evaluate` → JSON | trusted checkpoint + frozen bytes/hash → full-vocab CE/perplexity JSON | `test_evaluate_loss.py`; executed but import blocked (PyTorch absent) |
| Four-task multiple-choice benchmark | `scripts/evaluate.py` → `MiniPLEHarness` → pinned harness task configs → JSON | trusted checkpoint/tokenizer + remote/cache task data → per-task accuracy metrics | no direct tests found; static path confirmed |
| CUDA generation | `scripts/generate.py` → tokenizer → `KVGenerator` → cached prefill/decode | trusted checkpoint, prompt/sampling/runtime options → JSON continuations | no direct tests found; CUDA path not executed |
| Artifact verification | `scripts/verify_artifacts.py` → path/record/size/SHA checks | manifests/assets → pass/fail; read-only | `test_verify_artifacts.py`; partly passed, symlink test blocked by Windows privilege |
| Checkpoint download | `scripts/download_checkpoints.py` → URL builder → streamed temp → hash/size → hard-link publish | selected public release asset → baseline `.pt` | `test_download_checkpoints.py`; passed all five local mocked tests |
| Run plots | `loss_plots.py` → JSONL event parse → separate charts/watch | run metrics → PNG/SVG | no direct tests found; plotting runtime not checked |
| Starter/launcher validation | `scripts/check_starter.py` → AST/parser assertions → inert shell wrapper | source files → pass/fail; temp files only | command attempted; host encoding stopped before shell stage |
| Assignment workflows (SFT, Italian, novel model/data methods) | none supplied | documented proposals only | not implemented by design |

## End-to-end workflow traces

1. **Preparation → training:** fixed tokenizer/reference checks → dataset revision pinning → document-aware token packing and metadata → trainer validates file lengths/hash/fingerprints → loaders feed shifted targets → sampled/full softmax training → optimizer update → validation/checkpoint/log. Static path reviewed; corpus reconstruction/GPU training not run.
2. **Launcher → training:** per-output `flock` → reference presence → optional preparation → CPU-only prepared-data validation → GPU UUID query/wait → `train.py` → completion/failure status. Launcher contract script was attempted but could not finish in this Windows host.
3. **Checkpoint distribution → scoring:** selected asset → bounded temporary download → manifest hash/size → atomic no-overwrite publication → frozen evaluator validates tokenizer/data → trusted checkpoint load → ordinary full-vocabulary next-token CE → JSON. Download unit tests passed; no live network or full checkpoint scoring run.
4. **Checkpoint → benchmark:** tokenizer load → harness dataset configs pinned → context/continuation tokenization → model hidden states and tied output logits → summed continuation likelihood/greedy match → task metrics JSON. Static trace only; harness/data runtime unavailable.
5. **Checkpoint → generation:** CUDA check → checkpoint/config/model load → tokenizer encode → cache prefill and iterative decode → decode/JSON. Static trace only; CUDA unavailable.
6. **Metrics → plots:** append-only JSONL events → parser ignores incomplete JSON lines → separate metrics plots → temp-file replacement; static trace only.

## Uncertain or partially understood functionality

- CUDA custom attention, FlashAttention sink gradients/cache op, Liger loss, compilation and CUDA graph behavior were not executed on the documented Linux/3090 environment.
- Full prepared corpus and live Hugging Face sources were not accessed; no production/costly network action was taken.
- The four-task harness implementation was statically traced, but task definitions/revisions were not fetched and evaluated.
- Optional full checkpoints are absent; only manifests and validation assets were verified.
- Historical outputs are read as packaged claims, not independently retrained or fully recomputed in this audit.
