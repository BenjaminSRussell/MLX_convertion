# MLX_convertion

Convert, quantize, and verify Hugging Face models for Apple Silicon via [MLX](https://github.com/ml-explore/mlx).

## Prerequisites

- **Apple Silicon Mac** for MLX conversion/quantize (Linux CI runs non-MLX unit stubs only).
- Python 3.10+ recommended.
- Hugging Face access for gated models (`huggingface-cli login`).

## Requirements files

| File | Use |
|------|-----|
| `requirements.txt` | Floating ranges (`mlx`, `torch`, `transformers`, …) for day-to-day work |
| `requirements-stable.txt` | Pinned tested versions when you hit dependency conflicts |

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or requirements-stable.txt
```

## Pipeline stages

`./pipeline.sh` orchestrates:

1. **Download datasets** — `scripts/download_datasets.py` + `config/datasets.yaml`
2. **Convert** — HF → MLX (`scripts/convert.py` / `convert_encoder.py` / `convert_llm.py`)
3. **Quantize** — `mlxconv quantize` / `mlxconv pipeline`
4. **Verify / evaluate** — accuracy gates (`scripts/verify_quantization_accuracy.py`, `evaluate.py`)
5. **Optional upload** — `mlxconv upload` / `mlxconv publish` (HF publish plan)

Config: [`config/models.yaml`](config/models.yaml), [`config/datasets.yaml`](config/datasets.yaml).

### Copy-paste: encoder (NLI / MiniLM)

```bash
# Dry-run plan
./pipeline.sh --dry-run --datasets "mnli"

# Convert + quantize a small encoder from models.yaml (example key)
python scripts/convert_encoder.py --model all-MiniLM-L6-v2
mlxconv quantize output/all-MiniLM-L6-v2/weights.npz output/all-MiniLM-L6-v2/q8.npz --bits 8
python scripts/verify_quantization_accuracy.py --model all-MiniLM-L6-v2
```

### Copy-paste: LLM path

```bash
./pipeline.sh --dry-run
python scripts/convert_llm.py --help
# Then quantize + verify using the model key from config/models.yaml
```

### Full pipeline

```bash
./pipeline.sh --clear-cache          # wipe output/
./pipeline.sh --datasets "mnli sts"  # limit datasets while testing
./pipeline.sh --upload MODEL:QUANT   # after verification
```

## Linux / CI note

MLX kernels require Apple Silicon. On Linux, install non-MLX deps and run `cargo test` (the Rust tooling needs neither MLX nor torch; see CI workflow). Do not expect conversion jobs to succeed on x86_64 Linux runners.

## Layout

- `pipeline.sh` — CLI entry
- `src/`, `tests/` — the Rust crate `mlxconv` (optimize / quantize / artifacts / gates / registry)
- `scripts/` — convert / verify / evaluate (Python, need real weights)
- `config/` — models + datasets YAML
- `output/` — artifacts (local; not required in git)

## Rust tooling (`mlxconv`)

Everything that works on weight *files* (optimize, quantize, artifact metadata, quality gates,
run registry, publish/upload plans) is the Rust crate `mlxconv`; it was ported from the original
Python and is held to it by golden fixtures generated from that Python (`tests/golden`).

```bash
cargo build --release          # -> target/release/mlxconv
mlxconv --help
```

| command | replaces | what it does |
|---------|----------|--------------|
| `mlxconv optimize IN.npz OUT.npz [--fp16] [--report r.json]` | `scripts/optimize.py` | drops training-only tensors (optimizer/EMA), stores duplicate tensors once (`__tied__` alias map), optional fp16 cast |
| `mlxconv quantize IN.npz OUT.npz --bits 8\|4 [--group-size 64] [--min-cosine 0.99]` | `scripts/quantize.py` | group-wise affine quantization (same scheme as `mlx.core.quantize`), 4-bit packed two per byte; norms/biases stay float; exits 1 if the worst tensor's cosine is under the gate |
| `mlxconv metadata DIR --model-id M --bits 8` / `verify DIR` | `utils/artifacts.py` | writes / checks `artifacts/{model}/{bits}bit/metadata.json` |
| `mlxconv pipeline --weights W.npz --bits 8 --model-id M --db runs.db` | the optimize/quantize block of `pipeline.sh` | optimize -> quantize -> metadata, resumable, recorded in the run registry |
| `mlxconv gate --model M ...` | `verification/*` | layer / task / parity / performance quality gates; exit 1 on failure |
| `mlxconv report` / `runs` | `scripts/report_gates.py`, `scripts/list_runs.py` | per-gate PASS/FAIL table (exit 1 if any run failed) / run listing |
| `mlxconv publish DIR` / `upload ...` | `scripts/publish_hf.py`, `scripts/upload.py` | dry-run publish plan + model card, tamper-evident manifest + zip |
| `mlxconv fingerprint F` / `verify-fixtures LOCK` | `tests/test_dataset_lock.py` | dataset fingerprints, fixture lock check |
| `mlxconv tiny-init` / `tiny-check` | (new) | a tiny **randomly initialised** encoder run with `candle`, proving the pipeline end to end without any real weights |

`pipeline.sh` calls `mlxconv pipeline` when `WEIGHTS_NPZ` is set (set `MLXCONV` to a prebuilt binary to skip `cargo run`):

```bash
WEIGHTS_NPZ=output/minilm/weights.npz MODEL_ID=sentence-transformers/all-MiniLM-L6-v2 BITS=8 ./pipeline.sh
```

With MLX installed, `scripts/quantize.py::quantize_model()` still delegates to `mlx.nn.quantize` for in-memory MLX modules.

### What stays Python (and why)

HF/torch/MLX-bound code cannot run without real model weights or the Apple/ML stack:
`scripts/convert*.py`, `strategies/`, `handlers/`, `scripts/evaluate.py`, `scripts/test*.py`,
`scripts/verify_quantization_accuracy.py`, `scripts/download_datasets.py` (HF `datasets`),
`utils/{metrics,comparison,inference,memory_tracker}.py`. Porting these needs real weights for parity
checks; the rest of the pipeline is proven on the tiny random model instead.

## Artifact layout (`metadata.json`)

```
artifacts/{org}__{name}/{bits}bit/
  metadata.json   # schema_version, model_id, bits, strategy, metrics, git_sha, run_id, files[{path,bytes,sha256}]
  weights.npz
  ...
```

Upload consumers should read `metadata.json` and check `files[].sha256` (`mlxconv verify DIR`).
`mlxconv upload --artifact-dir artifacts/<model>/8bit --dry-run` lists what would be shipped.

## Publishing to Hugging Face

```bash
mlxconv publish artifacts/<model>/8bit                 # dry-run: repo id, file list, rendered model card
HF_TOKEN=... mlxconv publish artifacts/<model>/8bit --execute   # writes README.md, prints the huggingface-cli command
```

- The token is read **only** from the `HF_TOKEN` environment variable. Never pass it as an argument or commit it.
- `mlxconv` does not talk to the Hub itself: `--execute` validates the artifact and token, writes the model card and exits 4 with the `huggingface-cli upload` command to run.
- The model card is rendered from `templates/model_card.md` using `metadata.json`.
- The default repo is `{HF_NAMESPACE or BenjaminSRussell}/{name}-mlx-{bits}bit`. Override with `--repo-id`.

## Run registry (SQLite)

Conversion runs are stored in `./mlx_convertion.db`. Override the location with `MLX_CONVERTION_DB` (or `--db`).

- `mlxconv gate ... --db runs.db` records every gate result, passed **or** failed.
- `mlxconv runs [-n 20] [--model M] [--status failed] [--json]`
- `mlxconv report [-n 20] [--model M]` prints a per-gate PASS/FAIL table. It exits **1** if any listed run failed.
- Resume: `RunRegistry::run_stages` skips stages already marked `done` and retries `failed` ones. Attempts are counted per stage.

## Reproducible eval datasets

- `config/datasets.yaml` entries may pin `revision:` (passed to `load_dataset`) and `sha256:` (an eval-split fingerprint).
- A mismatch fails the download. Unpinned datasets print their fingerprint so you can lock them.
- CI uses committed fixtures (`config/dataset_fixtures.yaml` -> `tests/fixtures/datasets/`); `mlxconv verify-fixtures config/dataset_fixtures.yaml` checks them.

## Tests / CI

- `cargo test` runs the unit/behaviour tests, the **parity** tests (output must match the original Python bit-for-bit, using fixtures from `tests/golden/gen_golden.py`, which runs the untouched legacy code in `tests/golden/legacy/`) and CLI end-to-end tests of the real binary.
- `bash scripts/e2e.sh target/release/mlxconv` runs the release binary through the whole pipeline on a tiny random encoder.
- `.github/workflows/ci.yml`: `cargo fmt --check`, `cargo clippy -D warnings`, `cargo audit`, tests + release build + e2e on Linux/macOS/Windows, and ruff/bandit for the remaining Python.
- `.github/workflows/ci-macos-mlx.yml` is an optional `workflow_dispatch` job on `macos-14` that installs `mlx` and runs an `mlx.nn.quantize` smoke test.
