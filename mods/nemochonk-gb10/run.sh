#!/bin/bash
set -euo pipefail

PREFIX="[nemochonk-gb10]"

if [ -z "${VLLM_PACKAGE_ROOT:-}" ]; then
    VLLM_PACKAGE_ROOT="$(python3 - <<'PY'
from importlib.util import find_spec

spec = find_spec("vllm")
if spec is None or not spec.submodule_search_locations:
    raise SystemExit("[nemochonk-gb10] vLLM is not installed for python3.")
print(next(iter(spec.submodule_search_locations)))
PY
    )"
fi

ML5="$VLLM_PACKAGE_ROOT/models/mistral/mistral_large5/nvidia"

python3 - "$ML5" "$PREFIX" <<'PY'
import sys
from pathlib import Path

root, prefix = Path(sys.argv[1]), sys.argv[2]
sm12x = (
    "(current_platform.is_device_capability(90)"
    " or current_platform.is_device_capability_family(120))"
)
edits = {
    "moe.py": (
        "            and current_platform.is_device_capability(90)\n"
        "        ):\n"
        '            moe_config.moe_backend = "humming"',
        f"            and {sm12x}\n"
        "        ):\n"
        '            moe_config.moe_backend = "humming"',
    ),
    "mtp.py": (
        "        shortcut_in = residual if self.has_shortcut else None\n",
        "        shortcut_in = residual.clone() if self.has_shortcut else None\n",
    ),
    "mxfp4_routed_experts.py": (
        "            if current_platform.is_device_capability(90):\n"
        "                if self.packed_routed_experts:",
        f"            if {sm12x}:\n"
        "                if self.packed_routed_experts:",
    ),
}
for name, (old, new) in edits.items():
    path = root / name
    src = path.read_text()
    if new in src:
        continue
    if src.count(old) != 1:
        sys.exit(f"{prefix} {name}: expected source not found; fork changed?")
    path.write_text(src.replace(old, new))
    print(f"{prefix} patched {name}")
PY

python3 - "$VLLM_PACKAGE_ROOT" "$PREFIX" <<'PY'
import sys
from pathlib import Path

root, prefix = Path(sys.argv[1]), sys.argv[2]
edits = [
    (
        "v1/worker/gpu/spec_decode/eagle/config.py",
        "        and draft.head_dtype != draft.dtype\n",
        "        and draft.head_dtype != draft.dtype\n"
        '        and str(draft.head_dtype) != "torch.float32"\n',
    ),
    (
        "model_executor/layers/logits_processor.py",
        "        if not isinstance(\n"
        "            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)\n"
        "        ):\n"
        "            raise ValueError(",
        "        if not isinstance(\n"
        "            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)\n"
        "        ) and self.head_dtype == torch.float32:\n"
        "            return lm_head.quant_method.apply(\n"
        "                lm_head, hidden_states, bias=embedding_bias\n"
        "            ).to(self.head_dtype)\n"
        "        if not isinstance(\n"
        "            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)\n"
        "        ):\n"
        "            raise ValueError(",
    ),
    (
        "v1/worker/gpu/spec_decode/eagle/utils.py",
        '    return getattr(target_language_model, "lm_head", None) or getattr(\n'
        '        target_model, "lm_head", None\n'
        "    )\n",
        '    head = getattr(target_language_model, "lm_head", None) or getattr(\n'
        '        target_model, "lm_head", None\n'
        "    )\n"
        "    import os\n\n"
        '    quant = os.environ.get("NEMOCHONK_VERIFIER_HEAD", "").lower()\n'
        '    if quant in ("fp8", "nvfp4") and head is not None and not getattr(\n'
        '        head, "nemochonk_verifier", False\n'
        '    ):\n'
        "        owner = (\n"
        "            target_language_model\n"
        '            if getattr(target_language_model, "lm_head", None) is head\n'
        "            else target_model\n"
        "        )\n"
        "        verifier = quantized_lm_head_copy(head, quant)\n"
        "        verifier.nemochonk_verifier = True\n"
        "        del owner.lm_head\n"
        "        owner.lm_head = verifier\n"
        "    return head\n",
    ),
]
for rel, old, new in edits:
    path = root / rel
    src = path.read_text()
    if new in src:
        continue
    if src.count(old) != 1:
        sys.exit(f"{prefix} {rel}: expected source not found; fork changed?")
    path.write_text(src.replace(old, new))
    print(f"{prefix} patched {rel}")
PY

python3 - "$ML5/fp8_scales.py" "$PREFIX" <<'PY'
import sys
from pathlib import Path

path, prefix = Path(sys.argv[1]), sys.argv[2]
src = path.read_text()
mark = "def _local_safetensors(checkpoint: str)"
if mark in src:
    sys.exit(0)
old = "        for path in list_safetensors(path=checkpoint)\n"
anchor = "def _read_tensor_names(checkpoint: str) -> frozenset[str]:\n"
if src.count(old) != 1 or src.count(anchor) != 1:
    sys.exit(f"{prefix} fp8_scales.py: expected source not found; fork changed?")
helper = '''def _local_safetensors(checkpoint: str) -> list[str]:
    from vllm.transformers_utils.runai_utils import is_runai_obj_uri

    if is_runai_obj_uri(checkpoint):
        return list_safetensors(path=checkpoint)
    root = Path(checkpoint)
    if not root.is_dir():
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(checkpoint, local_files_only=True))
    return sorted(str(p) for p in root.glob("*.safetensors"))


'''
src = src.replace(anchor, helper + anchor)
src = src.replace(old, "        for path in _local_safetensors(checkpoint)\n")
path.write_text(src)
print(f"{prefix} patched fp8_scales.py")
PY

python3 - "$VLLM_PACKAGE_ROOT/model_executor/kernels/linear/__init__.py" "$PREFIX" <<'PY'
import sys
from pathlib import Path

path, prefix = Path(sys.argv[1]), sys.argv[2]
src = path.read_text()
old = '''        if compute_capability in (100, 103) and cutedsl_ok:
            force_kernel = FlashInferCuteDslNvFp4W4A16LinearKernel
        elif not prefers_humming(compute_capability):
            force_kernel = MarlinNvFp4LinearKernel'''
new = '''        humming_ok = (
            compute_capability in (120, 121)
            and HummingNvFp4LinearKernel.is_supported(compute_capability)[0]
            and HummingNvFp4LinearKernel.can_implement(config)[0]
        )
        if compute_capability in (100, 103) and cutedsl_ok:
            force_kernel = FlashInferCuteDslNvFp4W4A16LinearKernel
        elif humming_ok:
            force_kernel = HummingNvFp4LinearKernel
        elif not prefers_humming(compute_capability):
            force_kernel = MarlinNvFp4LinearKernel'''
if new not in src:
    if src.count(old) != 1:
        sys.exit(f"{prefix} kernels/linear/__init__.py: expected source not found; fork changed?")
    path.write_text(src.replace(old, new))
    print(f"{prefix} patched kernels/linear/__init__.py")
PY
