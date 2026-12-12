# qwen4-spark-decode

Patches vLLM at container start. Stops with an error if vLLM does not match.

- `dflash2.py`: DFlash2 for Qwen4, draft head and draft layer quantization, and
  `QWEN4_SPARK_VERIFIER_HEAD=fp8|nvfp4|bf16`.
- `qwen4-sharegpt-64k.pt`: the 64K-token draft vocabulary.
- `run.sh`: also enables the Triton hyper-connection kernel above 32 tokens
  (vllm#73348) and disables the small-batch one (vllm#71783), which fails to
  start on GB10 with CUTLASS DSL 4.7.0.

Use `"attention_backend":"TRITON_ATTN"` for the drafter. FlashInfer does not
handle its freed sliding-window KV blocks (vllm#64109) past 2,112 tokens.
