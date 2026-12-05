#!/usr/bin/env bash
# End-to-end run of the real `mlxconv` binary on a tiny, randomly initialised encoder
# (no model weights are downloaded). Used by CI on Linux/macOS/Windows and runnable locally:
#   cargo build --release && bash scripts/e2e.sh target/release/mlxconv
set -euo pipefail

BIN=${1:-target/release/mlxconv}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
ART="$WORK/artifacts/ci__tiny/8bit"

step() { echo; echo "== $*"; }

step "tiny-init";  "$BIN" tiny-init "$WORK/weights.npz" --seed 3
step "pipeline";   "$BIN" pipeline --weights "$WORK/weights.npz" --bits 8 --model-id ci/tiny \
                     --artifacts-root "$WORK/artifacts" --db "$WORK/runs.db"
step "verify";     "$BIN" verify "$ART"
step "tiny-check"; "$BIN" tiny-check "$WORK/weights.npz" "$ART/weights.npz" --bits 8 --min-cosine 0.999
step "gate";       "$BIN" gate --model ci/tiny --original "$WORK/weights.npz" --quantized "$ART/weights.npz" \
                     --bits 8 --required layer --db "$WORK/runs.db"
step "report";     "$BIN" report --db "$WORK/runs.db"
step "publish";    "$BIN" publish "$ART" --namespace ci > "$WORK/publish.out"; head -n 12 "$WORK/publish.out"

step "negative: a corrupted artifact must be rejected"
printf 'tampered' > "$ART/weights.npz"
if "$BIN" verify "$ART"; then echo "verify accepted a tampered artifact" >&2; exit 1; fi

step "negative: an unreachable quality bar must fail the pipeline"
if "$BIN" pipeline --weights "$WORK/weights.npz" --bits 4 --min-cosine 0.9999999 --model-id ci/strict \
     --artifacts-root "$WORK/artifacts"; then echo "pipeline ignored min-cosine" >&2; exit 1; fi

echo; echo "e2e OK"
