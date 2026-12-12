#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")" && pwd)
SCRIPTS_DIR="$ROOT_DIR/scripts"
CONFIG_DIR="$ROOT_DIR/config"
OUTPUT_DIR="$ROOT_DIR/output"

usage() {
  cat <<USAGE
Usage: $(basename "$0") [options]

Options:
  --datasets "d1 d2" Limit to dataset keys for testing
  --dry-run           Don't execute conversions/tests, just print
  --upload MODEL:QUANT Upload the MODEL/QUANT pair after verification
  --clear-cache       Clear the output directory before running
  -h, --help          Show this message
USAGE
}

DATASETS=()
DRY_RUN=""
UPLOAD_TARGET=""
CLEAR_CACHE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --datasets)
      shift
      DATASETS=($1)
      ;;
    --dry-run)
      DRY_RUN="--dry-run"
      ;;
    --upload)
      shift
      UPLOAD_TARGET="$1"
      ;;
    --clear-cache)
      CLEAR_CACHE="true"
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
  shift
done

clear_cache() {
  if [[ -n "$CLEAR_CACHE" ]]; then
    echo "[pipeline] Clearing output directory"
    if [[ -d "$OUTPUT_DIR" ]]; then
      find "$OUTPUT_DIR" -mindepth 1 -delete
      echo "[pipeline] Cache cleared"
    else
      echo "[pipeline] Cache directory not found, skipping"
    fi
  fi
}

run_convert() {
  echo "[pipeline] Starting conversion jobs"
  local convert_args=()
  if [[ -n "$DRY_RUN" ]]; then
    convert_args+=("--dry-run")
  fi
  PYTHONPATH="$ROOT_DIR" python "$SCRIPTS_DIR/convert.py" "${convert_args[@]}"
}

# Post-convert stages (#5) are the Rust `mlxconv pipeline` command (optimize -> quantize -> metadata,
# resumable via the SQLite run registry). Operate on an exported weights archive:
#   WEIGHTS_NPZ=output/<model>/weights.npz BITS=8 MODEL_ID=org/name ./pipeline.sh
# optimize: drop training-only tensors, tie duplicates (lossless)
# quantize: group-wise affine int8/int4; fails if worst-tensor cosine < MIN_COSINE
# metadata: write artifacts/{model}/{bits}bit/metadata.json for upload/publish (#11)
# Set MLXCONV to a prebuilt binary to skip `cargo run`.
mlxconv() {
  if [[ -n "${MLXCONV:-}" ]]; then
    "$MLXCONV" "$@"
  else
    cargo run --quiet --release --manifest-path "$ROOT_DIR/Cargo.toml" -- "$@"
  fi
}

run_optimize_quantize() {
  if [[ -z "${WEIGHTS_NPZ:-}" ]]; then
    echo "[pipeline] WEIGHTS_NPZ not set; skipping optimize/quantize stages"
    return
  fi
  local args=(pipeline --weights "$WEIGHTS_NPZ" --bits "${BITS:-8}" --min-cosine "${MIN_COSINE:-0.99}"
              --artifacts-root "$ROOT_DIR/artifacts" --db "${MLX_CONVERTION_DB:-$ROOT_DIR/mlx_convertion.db}")
  if [[ -n "${MODEL_ID:-}" ]]; then
    args+=(--model-id "$MODEL_ID")
  fi
  if [[ -n "$DRY_RUN" ]]; then
    args+=(--dry-run)
  fi
  mlxconv "${args[@]}"
}

run_tests() {
  echo "[pipeline] Running evaluations"
  ARGS=()
  if [[ -n "$DRY_RUN" ]]; then
    ARGS+=("$DRY_RUN")
  fi
  if [[ ${#DATASETS[@]} -gt 0 ]]; then
    ARGS+=("--datasets" "${DATASETS[@]}")
  fi
  cargo test --locked --manifest-path "$ROOT_DIR/Cargo.toml"
}

run_upload() {
  if [[ -z "$UPLOAD_TARGET" ]]; then
    return
  fi
  IFS=":" read -r model quant <<< "$UPLOAD_TARGET"
  echo "[pipeline] Uploading $model:$quant"
  ARGS=()
  if [[ -n "$DRY_RUN" ]]; then
    ARGS+=("$DRY_RUN")
  fi
  mlxconv upload "$model" "$quant" "${ARGS[@]}"
}

clear_cache
run_convert
run_optimize_quantize
run_tests
run_upload
