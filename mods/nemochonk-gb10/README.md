# nemochonk-gb10

Patches Mistral's NemoChonk vLLM fork (commit `16916ca8`) at container start.
Stops with an error if the source does not match. Safe to run twice.

- Routes MXFP4 experts to Humming on GB10 (SM121). The fork only allows CuTe-DSL
  there, which is SM100/103 only.
- MTP shortcut MoE reads the pre-attention residual (vllm#75718).
- `draft_lm_head_quantization` works with the FP32 lm_head.
- `NEMOCHONK_VERIFIER_HEAD=fp8|nvfp4`: quantized copy of the target lm_head.
- Reads FP8 scale names from the local HF cache instead of requiring runai.
- Weight-only NVFP4 linears use Humming instead of Marlin on SM12x (vllm#70823).
