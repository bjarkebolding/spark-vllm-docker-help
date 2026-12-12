#!/bin/bash
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PARENT=$(dirname "$REPO_DIR")
if [ ! -x "$PARENT/run-recipe.sh" ]; then
    echo "[SKIP] not inside a spark-vllm-docker checkout"
    exit 0
fi

cd "$PARENT"
for recipe in "$REPO_DIR"/recipes/*.yaml; do
    rel="$(basename "$REPO_DIR")/recipes/$(basename "$recipe")"
    if ! output=$(./run-recipe.sh "$rel" --solo --dry-run 2>&1); then
        echo "[FAIL] $rel: dry run failed" >&2
        echo "$output" | tail -5 >&2
        exit 1
    fi
    if grep -q "Mod path not found" <<< "$output"; then
        echo "[FAIL] $rel: $(grep 'Mod path not found' <<< "$output")" >&2
        exit 1
    fi
    if grep -q '"method":"dflash"' "$recipe" \
        && ! grep -q '"attention_backend":"TRITON_ATTN"' "$recipe"; then
        echo "[FAIL] $rel: DFlash2 drafter must use attention_backend TRITON_ATTN" >&2
        exit 1
    fi
    echo "[PASS] $rel"
done
