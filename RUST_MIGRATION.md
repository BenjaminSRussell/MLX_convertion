# Rust migration plan

## Current stack

The repo converts, quantizes and verifies Hugging Face models for Apple Silicon using MLX.
About 10.6k lines across roughly 66 tracked files, almost all Python:

- `scripts/`: convert (`convert.py`, `convert_encoder.py`, `convert_llm.py`), quantize, optimize,
  evaluate, verify, upload/publish, dataset download, run listing and gate reporting.
- `handlers/`, `strategies/`: task-specific inference wrappers (NLI, semantic similarity,
  text classification, NER, embeddings, LLM).
- `verification/` and `utils/`: layer, parity, task and performance verifiers, quality gates,
  metrics, run registry, dataset locks, artifact publishing.
- `config/*.yaml`, `pipeline.sh`, `requirements*.txt`, CI workflows (Linux runs non-MLX unit tests;
  macOS runs MLX jobs).

The numeric core is Python on NumPy. The model conversion itself depends on MLX and Hugging Face
Python libraries.

## What converts to Rust, and why

Phase 1 (delivered on this branch, in `rust/`): the group-wise affine quantizer from
`scripts/quantize.py`, as the crate `mlx_quantize`.

- It is a pure numeric kernel: per-group min/max, f16 scale and bias, half-to-even rounding,
  4-bit nibble packing, dequantize, cosine and relative-error metrics, and the cosine gate.
- It is CPU-bound and loops over every weight element, so a compiled language helps.
- It has no Python or MLX dependency, so it can run anywhere, including Linux CI.
- It is the step most likely to be reused by other tools, through a CLI, WASM or FFI.

Later candidates:

- Optimize pass (`scripts/optimize.py`): tensor deduplication by SHA-256 digest, training-tensor
  dropping, and f16 casting. Straightforward in Rust with `sha2` and `half`.
- `.npz` reading and writing for the kernel: `ndarray-npy` or `npyz` plus the `zip` crate.
  This lets the Rust path read and write the same files as the Python path.
- Run registry and artifact metadata (`utils/run_registry.py`, `utils/artifacts.py`,
  `utils/dataset_lock.py`): SQLite via `rusqlite`, and JSON via `serde_json`.
- Pipeline CLI (`pipeline.sh` and the `scripts/*.py` entry points): `clap` with a single binary.
  This is a real win, since it removes the Python environment from the operator path.
- Metric and verifier math (`utils/metrics.py`, `verification/*`) once their NumPy usage is mapped.

## What stays, and why

- **MLX model conversion and inference** (`convert*.py`, `handlers/`, `strategies/`, `utils/inference.py`):
  MLX's reference implementation and the Hugging Face loaders are Python. Rust bindings
  (`mlx-rs`, early-stage community project) exist but are not mature enough to replace these.
  Verify the state of any binding before planning on it.
- **Hugging Face downloads and gated model access**: the Python `huggingface_hub` client is the
  maintained path. A Rust client (`hf-hub`) could be evaluated later.
- **Torch-based reference runs** used for parity checks: they stay in Python.
- **YAML configs and CI definitions**: these stay as they are. Any Rust binary reads the same files.
- **Shell orchestration** (`pipeline.sh`) stays until the Rust CLI covers its stages.

## Crate choices (Phase 1)

| crate | why |
|-------|-----|
| `half` | f16 scale and bias storage, matching NumPy's `float16` behavior |
| `thiserror` | typed errors for unsupported bits, group size and missing tensors |

Tests use only the standard library (a small xorshift generator), so the test suite has no
random-number dependency.

## Phased plan

- **Phase 1 (this branch)**: `rust/` crate `mlx_quantize` with in-memory quantize, dequantize,
  should-quantize rules, error metrics and the cosine gate. Twelve unit tests mirror
  `tests/test_quantize_optimize.py`. The Python code is unchanged.
- **Phase 2**: `.npz` I/O for the kernel, the optimize pass, and a `mlx-quantize` CLI that matches
  `scripts/quantize.py` flags. Add cross-checks that run the Python script and the Rust binary on
  the same fixture and compare outputs.
- **Phase 3**: run registry, artifact metadata and dataset locking ported to Rust with `rusqlite`
  and `serde`, reading the existing `mlx_convertion.db` schema.
- **Phase 4**: verifiers and metrics, then a single pipeline binary that replaces `pipeline.sh`.
  Python keeps the MLX conversion steps until a Rust MLX path is proven.

## Build and test

```bash
cd rust
cargo build
cargo test          # 12 unit tests, no MLX or Python required
cargo fmt --check
cargo clippy --all-targets
```

The crate needs Rust 1.77 or later (for `f32::round_ties_even`). The Python tests are unchanged and
still run with `PYTHONPATH=. pytest tests -q`.

## Risks

- **Numeric parity**: Rust and NumPy may differ in the last bits of f32 arithmetic and in reduction
  order. The unit tests check cosine and error bounds rather than bit-exact output. Phase 2 should
  add a golden-file comparison against the Python output.
- **Format drift**: an f16 scale or a 4-bit packing order that differs from `mlx.core.quantize`
  would produce weights MLX loads incorrectly. Phase 2 must validate against MLX on Apple Silicon.
- **Scope creep**: the MLX-facing code is the bulk of the repo and stays in Python for now. The Rust
  crate must not be presented as a replacement for the conversion pipeline.
- **Coverage gaps**: this phase does not port `.npz` reading or writing, the tie-deduplication pass,
  or `quantize_model` (the MLX-module delegation).
