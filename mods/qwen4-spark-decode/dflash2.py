#!/usr/bin/env python3
"""Add DFlash2 speculative decoding for Qwen4Exp to the installed vLLM."""
from __future__ import annotations

import os
import sys
from importlib.util import find_spec
from pathlib import Path

MARK = "# [qwen4-spark-decode:dflash2]"
if os.environ.get("VLLM_PACKAGE_ROOT"):
    VLLM = Path(os.environ["VLLM_PACKAGE_ROOT"])
else:
    spec = find_spec("vllm")
    if spec is None or not spec.origin:
        sys.exit("[qwen4-spark-decode] vLLM is not installed for python3.")
    VLLM = Path(spec.origin).parent

# (path, [(label, old, new)])
EDITS: list[tuple[str, list[tuple[str, str, str]]]] = [
    ("model_executor/models/config.py", [
        ("allow dflash for Qwen4Exp",
         '            "mtp",\n            "ngram",\n            "ngram_gpu",\n        }:',
         '            "mtp",\n            "ngram",\n            "ngram_gpu",\n'
         f'            "dflash",  {MARK}\n        }}:'),
    ]),
    ("models/qwen4_exp/nvidia/model.py", [
        ("import EAGLE-3 interfaces",
         "    SupportsReplaySSM,\n    _require_is_multimodal,\n)",
         "    SupportsReplaySSM,\n    _require_is_multimodal,\n"
         f"    EagleModelMixin,  {MARK}\n    SupportsEagle3,\n)\n"
         "import os as _spark_os\n\n"
         '_SPARK_TAP_MEAN = _spark_os.environ.get("QWEN4_SPARK_TAP", "mix") == "mean"'),
        ("decoder layer takes a tap list",
         "        ngram_context: torch.Tensor | None,\n    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:",
         "        ngram_context: torch.Tensor | None,\n"
         f"        aux_hidden_states: list[torch.Tensor] | None = None,  {MARK}\n"
         "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:"),
        ("capture the mixed attention input",
         "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
         '        if self.layer_type == "linear_attention":',
         "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
         f"        if aux_hidden_states is not None:  {MARK}\n"
         "            if _SPARK_TAP_MEAN:\n"
         "                tap = hidden_states.unflatten(\n"
         "                    -1, (attn_hc.hc_count, attn_hc.hidden_size)\n"
         "                ).mean(dim=-2)\n"
         "                if self.use_hc_sequence_parallel:\n"
         "                    tap = sp_all_gather(tap)[: positions.shape[-1]]\n"
         "                aux_hidden_states.append(tap)\n"
         "            else:\n"
         "                aux_hidden_states.append(block_input.clone())\n"
         '        if self.layer_type == "linear_attention":'),
        ("Qwen4ExpModel holds the tap layers",
         "class Qwen4ExpModel(nn.Module):",
         f"class Qwen4ExpModel(nn.Module, EagleModelMixin):  {MARK}"),
        ("tap list per forward",
         "        block_output = None\n        injection = None\n        last_layer = None\n",
         "        block_output = None\n        injection = None\n        last_layer = None\n"
         f"        aux_hidden_states: list[torch.Tensor] = []  {MARK}\n"),
        ("pass the tap list to tapped layers",
         "                ngram_context=ngram_context,\n            )",
         "                ngram_context=ngram_context,\n"
         f"                aux_hidden_states=(  {MARK}\n"
         "                    aux_hidden_states\n"
         "                    if layer_idx in self.aux_hidden_state_layers\n"
         "                    else None\n"
         "                ),\n"
         "            )"),
        ("return the taps when requested",
         "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
         "        return sample_hidden_states",
         "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
         f"        if self.aux_hidden_state_layers:  {MARK}\n"
         "            return sample_hidden_states, aux_hidden_states\n"
         "        return sample_hidden_states"),
        ("Qwen4ExpForCausalLM supports EAGLE-3 style taps",
         "    IsHybrid,\n    SupportsReplaySSM,\n):",
         f"    IsHybrid,\n    SupportsReplaySSM,\n    SupportsEagle3,  {MARK}\n):"),
    ]),
    ("v1/worker/gpu/spec_decode/dflash/config.py", [
        ("import the head-quantization check",
         "from vllm.v1.worker.gpu.spec_decode.eagle.config import wrap_eagle_hf_config",
         "from vllm.v1.worker.gpu.spec_decode.eagle.config import (  " + MARK + "\n"
         "    check_draft_lm_head_quantization,\n"
         "    wrap_eagle_hf_config,\n)"),
        ("accept draft_lm_head_quantization",
         "    uses_target_hidden_states = True\n    parallel_drafting = True",
         f'    supported_options = frozenset({{"draft_lm_head_quantization"}})  {MARK}\n'
         "    uses_target_hidden_states = True\n    parallel_drafting = True"),
        ("validate draft_lm_head_quantization",
         "        wrap_eagle_hf_config(spec, cls.base_method)\n",
         "        wrap_eagle_hf_config(spec, cls.base_method)\n\n"
         f"    @classmethod  {MARK}\n"
         '    def apply_options(cls, spec: "SpeculativeConfig") -> None:\n'
         "        check_draft_lm_head_quantization(spec)\n"),
    ]),
    ("config/speculative.py", [
        ("allow draft_token_map with dflash",
         '        if self.draft_token_map is not None and self.method != "mtp":',
         f'        if self.draft_token_map is not None and self.method not in ("mtp", "dflash"):  {MARK}'),
        ("draft online quantization field",
         '    takes effect when using the draft model-based speculative method."""\n'
         "    moe_backend: MoEBackend | None = None",
         '    takes effect when using the draft model-based speculative method."""\n'
         f"    quantization_config: dict[str, Any] | None = None  {MARK}\n"
         '    """Online quantization of draft model layers, same schema as\n'
         '    --quantization-config (e.g. {"targets": {...}})."""\n'
         "    moe_backend: MoEBackend | None = None"),
        ("draft quantization_config is not a compile factor",
         '            "quantization",\n            "moe_backend",',
         f'            "quantization",\n            "quantization_config",  {MARK}\n            "moe_backend",'),
    ]),
    ("v1/worker/gpu/spec_decode/speculator_config.py", [
        ("resolve the draft quantization_config",
         "        draft_hf_overrides = cls.draft_hf_overrides(spec)\n"
         "        spec.draft_model_config = ModelConfig(",
         "        draft_hf_overrides = cls.draft_hf_overrides(spec)\n"
         f"        draft_quant_config = None  {MARK}\n"
         "        if spec.quantization_config is not None:\n"
         "            from vllm.config.quantization import resolve_quantization_config\n\n"
         "            draft_quant_config = resolve_quantization_config(\n"
         "                spec.quantization, spec.quantization_config\n"
         "            )\n"
         "        spec.draft_model_config = ModelConfig("),
        ("pass it to the draft ModelConfig",
         "            quantization_config=cls.draft_quantization_config(spec),\n",
         f"            quantization_config=(  {MARK}\n"
         "                draft_quant_config\n"
         "                if draft_quant_config is not None\n"
         "                else cls.draft_quantization_config(spec)\n"
         "            ),\n"),
        ("unquantized drafts use online quantization",
         "            config_format=target.config_format,\n        )\n\n"
         "        config_cls = _resolve_checkpoint_config_class(spec, cls)",
         "            config_format=target.config_format,\n        )\n"
         f"        if (  {MARK}\n"
         "            draft_quant_config is not None\n"
         "            and spec.quantization is None\n"
         "            and spec.draft_model_config.quantization is None\n"
         "        ):\n"
         '            spec.quantization = "online"\n'
         "            return cls.configure(spec)\n\n"
         "        config_cls = _resolve_checkpoint_config_class(spec, cls)"),
    ]),
    ("v1/worker/gpu/spec_decode/dflash/utils.py", [
        ("quantized / token-mapped draft head",
         "    target_lm_head = get_target_lm_head(target_model, target_language_model)\n"
         '    draft_lm_head = getattr(dflash_model, "lm_head", None)\n'
         "    if (\n"
         "        target_lm_head is not None\n"
         '        and not getattr(dflash_model.config, "has_own_lm_head", False)\n'
         "        and _should_share(\n"
         '            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head\n'
         "        )\n"
         "    ):\n"
         "        if draft_lm_head is not None:\n"
         "            del dflash_model.lm_head\n"
         "        dflash_model.lm_head = target_lm_head\n",
         "    target_lm_head = get_target_lm_head(target_model, target_language_model)\n"
         '    draft_lm_head = getattr(dflash_model, "lm_head", None)\n'
         "    if (\n"
         "        target_lm_head is not None\n"
         '        and not getattr(dflash_model.config, "has_own_lm_head", False)\n'
         "        and _should_share(\n"
         '            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head\n'
         "        )\n"
         "    ):\n"
         "        if draft_lm_head is not None:\n"
         "            del dflash_model.lm_head\n"
         "        dflash_model.lm_head = target_lm_head\n"
         f"        _spark_draft_head(  {MARK}\n"
         "            dflash_model, target_model, target_language_model,\n"
         "            target_lm_head, speculative_config,\n"
         "        )\n"),
        ("draft head helper",
         "def load_dflash_model(",
         f"def _spark_draft_head(  {MARK}\n"
         "    dflash_model, target_model, target_language_model, target_lm_head, spec\n"
         ") -> None:\n"
         '    """Quantized and/or FR-Spec-trimmed draft head; optional FP8 verifier."""\n'
         "    import os\n\n"
         "    import torch\n\n"
         "    from vllm.logger import init_logger\n"
         "    from vllm.model_executor.layers.logits_processor import LogitsProcessor\n"
         "    from vllm.model_executor.layers.quantization.online.lm_head import (\n"
         "        quantized_lm_head_copy,\n"
         "    )\n\n"
         "    log = init_logger(__name__)\n"
         "    quant = spec.draft_lm_head_quantization\n"
         "    if spec.draft_token_map is not None:\n"
         "        if quant is None:\n"
         "            raise ValueError(\n"
         '                "draft_token_map with dflash needs draft_lm_head_quantization."\n'
         "            )\n"
         "        ids = torch.load(spec.draft_token_map, map_location=\"cpu\")\n"
         "        ids = torch.as_tensor(ids, dtype=torch.long).unique(sorted=True)\n"
         "        ids = ids.to(target_lm_head.weight.device)\n"
         "        dflash_model.lm_head = quantized_lm_head_copy(\n"
         "            target_lm_head, quant, token_ids=ids\n"
         "        )\n"
         "        dflash_model._spark_d2t = ids\n"
         "        old = dflash_model.candidate_logits_processor\n"
         "        dflash_model.candidate_logits_processor = LogitsProcessor(\n"
         "            ids.numel(), scale=old.scale, soft_cap=old.soft_cap\n"
         "        )\n"
         '        log.info("DFlash2 draft head: %s, %d mapped rows.", quant, ids.numel())\n'
         "    elif quant is not None:\n"
         "        dflash_model.lm_head = quantized_lm_head_copy(target_lm_head, quant)\n"
         '        log.info("DFlash2 draft head: %s, full vocabulary.", quant)\n'
         '    verifier_quant = os.environ.get("QWEN4_SPARK_VERIFIER_HEAD", "bf16").lower()\n'
         '    if verifier_quant in ("fp8", "nvfp4"):\n'
         '        verifier = quantized_lm_head_copy(target_lm_head, verifier_quant)\n'
         "        owner = (\n"
         "            target_language_model\n"
         '            if getattr(target_language_model, "lm_head", None) is target_lm_head\n'
         "            else target_model\n"
         "        )\n"
         "        del owner.lm_head\n"
         "        owner.lm_head = verifier\n"
         '        log.info("DFlash2 verifier head: %s copy of the target lm_head.", verifier_quant)\n'
         "\n\n"
         "def load_dflash_model("),
    ]),
    ("model_executor/models/qwen3_dflash2.py", [
        ("map trimmed candidate ids to the full vocabulary",
         "        return self.candidate_logits_processor.get_top_k_tokens(\n"
         "            self.lm_head, hidden_states, self.model.candidate_selector.top_k\n"
         "        )",
         "        ids, scores = self.candidate_logits_processor.get_top_k_tokens(\n"
         "            self.lm_head, hidden_states, self.model.candidate_selector.top_k\n"
         "        )\n"
         f'        d2t = getattr(self, "_spark_d2t", None)  {MARK}\n'
         "        if d2t is not None:\n"
         "            ids = d2t[ids]\n"
         "        return ids, scores"),
    ]),
]


def main() -> None:
    plans: list[tuple[Path, str]] = []
    pending = 0
    for rel, edits in EDITS:
        path = VLLM / rel
        text = path.read_text()
        for label, old, new in edits:
            if new in text:
                continue
            if text.count(old) != 1:
                sys.exit(
                    f"[qwen4-spark-decode] DFlash2: anchor for '{label}' in {rel} "
                    f"found {text.count(old)} times; nothing changed."
                )
            text = text.replace(old, new, 1)
            pending += 1
        compile(text, str(path), "exec")
        plans.append((path, text))
    if not pending:
        print("[qwen4-spark-decode] DFlash2 for Qwen4Exp: already present.")
        return
    for path, text in plans:
        if path.read_text() != text:
            path.write_text(text)
    print(f"[qwen4-spark-decode] DFlash2 for Qwen4Exp: applied {pending} edits.")


if __name__ == "__main__":
    main()
