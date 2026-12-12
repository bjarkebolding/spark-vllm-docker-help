#!/bin/bash
set -euo pipefail

PREFIX="[qwen4-spark-decode]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOKEN_MAP="$MOD_DIR/qwen4-sharegpt-64k.pt"
TOKEN_MAP_DEST="${QWEN4_SPARK_DIR:-/opt/qwen4-spark}/qwen4-sharegpt-64k.pt"

# Locate vLLM without importing it (tests set VLLM_PACKAGE_ROOT).
if [ -z "${VLLM_PACKAGE_ROOT:-}" ]; then
    VLLM_PACKAGE_ROOT="$(python3 - <<'PY'
from importlib.util import find_spec

spec = find_spec("vllm")
if spec is None or not spec.submodule_search_locations:
    raise SystemExit("[qwen4-spark-decode] vLLM is not installed for python3.")
print(next(iter(spec.submodule_search_locations)))
PY
    )"
fi
export VLLM_PACKAGE_ROOT

# vllm#71783
HC="$VLLM_PACKAGE_ROOT/models/qwen4_exp/nvidia/hyperconnection.py"
python3 - "$HC" "$PREFIX" <<'PY'
import sys
from pathlib import Path

path, prefix = Path(sys.argv[1]), sys.argv[2]
src = path.read_text()
mark = "if False:  # qwen4-spark-decode: unfused path on SM12x"
if mark in src:
    sys.exit(0)
warmup = "            or current_platform.is_device_capability_family(120)\n"
gates = [
    "if not lora and sm120 and self._use_hc_up_gate_mix_small_m and num_tokens <= 32:",
    "if self._use_hc_up_gate_mix_small_m and num_tokens <= 32:",
]
gate = next((g for g in gates if src.count(g) == 1), None)
if src.count(warmup) != 1 or gate is None:
    sys.exit(f"{prefix} hyperconnection.py does not match the expected layout.")
path.write_text(src.replace(warmup, "", 1).replace(gate, mark, 1))
print(f"{prefix} SM12x small-M HC kernel: disabled (unfused path is faster on GB10).")
PY
python3 -m py_compile "$HC"

# vllm#73348
if grep -q "_use_hc_up_gate_mix_triton and num_tokens > 32" "$HC"; then
    echo "$PREFIX SM12x Triton HC kernel: already present."
else
    python3 - "$HC" "$PREFIX" <<'PY'
import sys
from pathlib import Path

path, prefix = Path(sys.argv[1]), sys.argv[2]
src = path.read_text()
anchor = "        gate = self.input_mix_weight_up(lowrank)  # [M, D]\n"
if src.count(anchor) != 1:
    sys.exit(f"{prefix} hyperconnection.py does not match the expected layout.")
path.write_text(src.replace(anchor, """\
        if not lora and current_platform.is_device_capability_family(120):
            if self._use_hc_up_gate_mix_triton and num_tokens > 32:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

""" + anchor))
PY
    python3 -m py_compile "$HC"
    echo "$PREFIX SM12x Triton HC kernel: enabled above 32 tokens (vllm#73348)."
fi

python3 "$MOD_DIR/dflash2.py"

mkdir -p "$(dirname "$TOKEN_MAP_DEST")"
cp "$TOKEN_MAP" "$TOKEN_MAP_DEST"
echo "$PREFIX Installed draft token map at $TOKEN_MAP_DEST."
