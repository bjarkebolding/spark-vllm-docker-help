#!/bin/bash
set -euo pipefail

PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MOD="$PROJECT_DIR/mods/qwen4-spark-decode/run.sh"
FIXTURE="$PROJECT_DIR/tests/fixtures/qwen4-spark-decode/vllm"
MARK="# [qwen4-spark-decode:dflash2]"
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

run_mod() {
    VLLM_PACKAGE_ROOT="$1" QWEN4_SPARK_DIR="$TMP_DIR/opt" bash "$MOD"
}

tree_hash() {
    (cd "$1" && find . -name '*.py' -not -path '*/__pycache__/*' -print0 \
        | sort -z | xargs -0 sha256sum)
}

# Applies
VLLM_ROOT="$TMP_DIR/ok/vllm"
mkdir -p "$(dirname "$VLLM_ROOT")"
cp -r "$FIXTURE" "$VLLM_ROOT"
first_output=$(run_mod "$VLLM_ROOT")
grep -Fq 'SM12x small-M HC kernel: disabled' <<< "$first_output"
grep -Fq 'DFlash2 for Qwen4Exp: applied 21 edits.' <<< "$first_output"
grep -Fq 'Installed draft token map' <<< "$first_output"
cmp "$PROJECT_DIR/mods/qwen4-spark-decode/qwen4-sharegpt-64k.pt" \
    "$TMP_DIR/opt/qwen4-sharegpt-64k.pt"

HC="$VLLM_ROOT/models/qwen4_exp/nvidia/hyperconnection.py"
grep -Fq 'if False:  # qwen4-spark-decode: unfused path on SM12x' "$HC"
if grep -Eq '^ *or current_platform.is_device_capability_family\(120\)$' "$HC"; then
    echo "[FAIL] SM12x small-M HC dispatch is still enabled" >&2
    exit 1
fi
test "$(grep -c '_use_hc_up_gate_mix_triton and num_tokens > 32' "$HC")" = 1
test "$(grep -rF "$MARK" "$VLLM_ROOT" --include='*.py' | wc -l)" -ge 21
for f in $(cd "$VLLM_ROOT" && find . -name '*.py' -not -path '*/__pycache__/*'); do
    python3 -m py_compile "$VLLM_ROOT/$f"
done

python3 - "$VLLM_ROOT" <<'PY'
import ast
import sys
from pathlib import Path

root = Path(sys.argv[1])


def tree(rel):
    return ast.parse((root / rel).read_text())


def bases(rel, name):
    for node in ast.walk(tree(rel)):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return {ast.unparse(b) for b in node.bases}
    raise AssertionError(f"{name} not found in {rel}")


model = "models/qwen4_exp/nvidia/model.py"
assert "EagleModelMixin" in bases(model, "Qwen4ExpModel")
assert "SupportsEagle3" in bases(model, "Qwen4ExpForCausalLM")
assert '"dflash"' in (root / "model_executor/models/config.py").read_text()
spec = (root / "config/speculative.py").read_text()
assert "quantization_config: dict[str, Any] | None = None" in spec
assert 'self.method not in ("mtp", "dflash")' in spec
assert "_spark_draft_head(" in (root / "v1/worker/gpu/spec_decode/dflash/utils.py").read_text()
assert "_spark_d2t" in (root / "model_executor/models/qwen3_dflash2.py").read_text()
PY

# Idempotent
before=$(tree_hash "$VLLM_ROOT")
second_output=$(run_mod "$VLLM_ROOT")
after=$(tree_hash "$VLLM_ROOT")
test "$before" = "$after"
grep -Fq 'DFlash2 for Qwen4Exp: already present.' <<< "$second_output"
if grep -Fq 'HC kernel: disabled' <<< "$second_output"; then
    echo "[FAIL] HC edit ran again on an already patched file" >&2
    exit 1
fi

# Missing anchor
BAD_ROOT="$TMP_DIR/bad/vllm"
mkdir -p "$(dirname "$BAD_ROOT")"
cp -r "$FIXTURE" "$BAD_ROOT"
sed -i 's/return self.candidate_logits_processor.get_top_k_tokens(/return self.candidate_logits_processor.top_k(/' \
    "$BAD_ROOT/model_executor/models/qwen3_dflash2.py"
bad_before=$(tree_hash "$BAD_ROOT" | grep -v 'hyperconnection\.py')
if run_mod "$BAD_ROOT" >/dev/null 2>&1; then
    echo "[FAIL] mod accepted a vLLM without the DFlash2 anchors" >&2
    exit 1
fi
bad_after=$(tree_hash "$BAD_ROOT" | grep -v 'hyperconnection\.py')
test "$bad_before" = "$bad_after"

# Unexpected hyper-connection layout
HC_ROOT="$TMP_DIR/hc/vllm"
mkdir -p "$(dirname "$HC_ROOT")"
cp -r "$FIXTURE" "$HC_ROOT"
sed -i 's/and num_tokens <= 32:/and num_tokens <= 64:/' \
    "$HC_ROOT/models/qwen4_exp/nvidia/hyperconnection.py"
if run_mod "$HC_ROOT" >/dev/null 2>&1; then
    echo "[FAIL] mod accepted an unexpected hyper-connection dispatch" >&2
    exit 1
fi

echo "[PASS] qwen4-spark-decode mod is targeted, valid, and idempotent"
