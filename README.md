<p align="center">
  <img alt="Fast models on one DGX Spark" src="docs/banner.svg" width="100%">
</p>

Recipes and mods for eugr's community
[spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) that make big
models fast on a single DGX Spark. Plain vLLM, pinned versions, one command to
build, download and run.

| Model | 1 request | 8 requests | Prompt processing | Context |
|---|---|---|---|---|
| [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) | ~66 tok/s | ~188 tok/s | ~2,900 tok/s | 1M |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | ~120-135 tok/s | ~390 tok/s | ~6,300 tok/s | 1M |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/throughput-dark.svg">
  <img alt="Total throughput versus concurrent requests: NemoChonk 67, 127, 188 tok/s at 1, 4 and 8 requests (the recipe's cap) and Qwen4 128, 265, 390, 540 tok/s at 1, 4, 8 and 16 requests" src="docs/throughput-light.svg" width="820">
</picture>

## Quick start

This repo plugs into eugr's spark-vllm-docker, which builds the image,
downloads the model and launches the container. Clone it first, then this repo
inside it:

```bash
git clone https://github.com/eugr/spark-vllm-docker ~/spark-vllm-docker
cd ~/spark-vllm-docker
git clone https://github.com/bjarkebolding/spark-vllm-docker-help

# NemoChonk-Nano-95B-A7B: builds the image (~43 GB) and downloads the model (~59 GB)
./run-recipe.sh spark-vllm-docker-help/recipes/nemochonk-nano-95b-a7b-mxfp4.yaml --solo --setup
```

- Later runs: drop `--setup`. Add `-d` to run in the background.
- API: `http://localhost:8000/v1` (OpenAI-compatible).
- Stop: `./launch-cluster.sh --solo stop`. One model at a time.
- Keep the folder name `spark-vllm-docker-help`; the recipes use it to find their mods.

Other recipes:

| Recipe | Serves |
|---|---|
| `nemochonk-nano-95b-a7b-mxfp4.yaml` | NemoChonk-Nano-95B-A7B, Mistral's official weights |
| `nemochonk-nano-95b-a7b-uncensored.yaml` | NemoChonk with OpenUncensored's abliteration, built locally |
| `qwen4-35b-a3b-nvfp4-fast.yaml` | Qwen4-35B-A3B, RadixArk NVFP4 + DFlash2 |
| `qwen4-35b-a3b-nvfp4-lean.yaml` | Qwen4-35B-A3B in ~30 GiB, one user |

## NemoChonk-Nano-95B-A7B

Mistral's official
[checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on
Mistral's [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview),
pinned to commit `16916ca8`. No community requants: a small
[mod](mods/nemochonk-gb10) patches the fork for GB10 when the container starts.
The weights take ~57 GiB of memory. API model name:
`mistralai/NemoChonk-Nano-95B-A7B-Preview`.

| Metric | Result |
|---|---|
| 1 request | ~66 tok/s on average, 53-80 depending on the text |
| 4 / 8 requests | ~127 / 188 tok/s in total (the recipe serves up to 8 at once; more wait in the queue) |
| Prompt processing | ~2,900-3,000 tok/s (17K-70K-token prompts), ~2,200 at 290K |
| Tool calling | 94-95/100 (tool-eval-bench hardmode, 3 seeds) |
| GSM8K (1319, low effort) | 96.8-97.0% (BF16 trunk: 97.1%) |
| Context | 1M tokens, 20/20 needles found |
| KV cache | ~5.5M tokens at `gpu_memory_utilization: 0.8` |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/nemochonk-steps-dark.svg">
  <img alt="NemoChonk single-request decode by step: BF16 trunk 28.5, NVFP4 trunk 48.8, NVFP4 drafter 50.0, NVFP4 draft head 55.2, FP8 verifier head 60.3, 2 MTP tokens 62.1, NVFP4 verifier head and Humming trunk 65.8 tok/s" src="docs/nemochonk-steps-light.svg" width="820">
</picture>

### What the recipe changes

- **Experts on Humming W4A16.** The fork's MXFP4 kernel is SM100/103 only.
- **NVFP4 trunk and drafter.** The checkpoint stores these as BF16 with MXFP8
  scales. Online NVFP4 is 1.7x faster than BF16/MXFP8 on GB10. It runs on
  Humming rather than Marlin (vllm#70823): prompt processing +4-5%.
- **Cheaper heads.** NVFP4 draft and verifier heads.
  `NEMOCHONK_VERIFIER_HEAD: fp8` is ~3% slower with slightly less logit drift.
- **2-token MTP.** Fewer tokens per verify step read fewer experts; faster
  than 3 or 4 here.
- **Sized for up to 8 requests.** `--max-num-seqs 8` shrinks CUDA graphs from
  ~7 GiB to 0.7 GiB, which goes to the KV cache. 8,192-token prefill chunks
  (the GB10 default is 2,048) and 1 MTP token instead of 2 at 5-8 requests
  raise prompt processing by ~25% and 5-request decode by ~60%.
- **MTP fix** from vllm#75718.

Speed depends on the text: the more predictable it is, the more drafted tokens
are accepted per step.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/nemochonk-prompts-dark.svg">
  <img alt="NemoChonk decode by prompt type: json 80.3, math 72.5, edit 68.6, translate 67.1, code 65.8, prose 64.7, summary 61.9, chat 52.9 tok/s" src="docs/nemochonk-prompts-light.svg" width="820">
</picture>

### Uncensored variant

```bash
./run-recipe.sh spark-vllm-docker-help/recipes/nemochonk-nano-95b-a7b-uncensored.yaml --solo --setup
```

Serves `NemoChonk-Nano-95B-A7B-Uncensored` with the same settings. On first
start the [mod](mods/nemochonk-uncensored) downloads
[OpenUncensored's](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)
1 MB abliteration edit (pinned, hash-checked), applies it to Mistral's
checkpoint in about a minute, and checks the result against their published
hashes. The model (59 GB) goes to `~/.cache/huggingface/local`.

Measured side by side on the same settings:

| | Official | Uncensored |
|---|---|---|
| 1 request | 65.8 tok/s | 64.5 tok/s |
| GSM8K | 97.0% | 97.0% |
| Tool calling | 94-96/100 | 91-92/100 (safety-capped: it no longer refuses) |

### Measure it yourself

`tools/nemochonk_bench.py`, `nemochonk_gsm8k.py` and `nemochonk_ppl.py` measure
decode speed with MTP acceptance, GSM8K, and logprob drift against a running
server. The charts are drawn by `docs/charts.py`.

## Qwen4-35B-A3B

Two parts:

- **A recipe** that runs [RadixArk's NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
  with [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) speculative decoding.
- **A converter** that turns BF16 fine-tunes and abliterations of Qwen4-35B-A3B
  into the same NVFP4 format, so they run just as fast.

| | |
|---|---|
| 1 request | ~120-135 tok/s on average, 90-175 depending on the text |
| 4 / 8 / 16 requests | ~265 / 390 / 540 tok/s in total |
| Prompt processing | ~6,100-6,500 tok/s |
| Tool calling | 92-95/100 (tool-eval-bench hardmode) |
| Context | 1M tokens, 20/20 needles found; KV cache 4.4M tokens |

Run it as in [Quick start](#quick-start), with `qwen4-35b-a3b-nvfp4-fast.yaml`; it needs ~95 GB of free disk space.
API model name: `RadixArk/Qwen4-35B-A3B-NVFP4`.

### Lean recipe

`recipes/qwen4-35b-a3b-nvfp4-lean.yaml` runs the same model for one user next to
other GPU work, such as ComfyUI. It takes ~30 GiB instead of ~93 GiB:

- It reads the n-gram table from the checkpoint on disk (`disk_offload`)
  instead of holding all ~20 GiB of it in memory.
- It uses a fixed 4 GiB KV cache (~320K tokens) and 262K context.
- It serves one request at a time.

| | fast | lean |
|---|---|---|
| Memory | ~93 GiB | ~30 GiB |
| 1 request | ~126 tok/s | ~122 tok/s |
| Prompt processing | ~6,600 tok/s | ~5,400 tok/s |

### Bring your own fine-tune

![NVFP4 FORGE converting a fine-tune](docs/nvfp4-forge.gif)

```bash
cd ~/spark-vllm-docker
./launch-cluster.sh --solo stop        # the build needs the memory
spark-vllm-docker-help/tools/qwen4-nvfp4-from-bf16.sh <hf-repo-or-folder> --name MyModel
./run-recipe.sh spark-vllm-docker-help/recipes/local/MyModel.yaml --solo       # fast
./run-recipe.sh spark-vllm-docker-help/recipes/local/MyModel-lean.yaml --solo  # lean
```

- **Keeps what didn't change.** Expert layers the fine-tune left alone stay
  bit-for-bit RadixArk's calibrated weights; only changed layers are
  re-quantized. Other weights come from the fine-tune; config, tokenizer and
  code come from RadixArk.
- **Nothing to install.** It runs inside eugr's image, downloads missing models,
  and writes ready-to-run fast and lean recipes to `recipes/local/`. The model (~44 GB) goes
  to `~/.cache/huggingface/local/<name>-NVFP4`; the API model name is `<name>`.
- **About 20 minutes** per build, with a live dashboard.
- **Fails cleanly.** On an error it says why and what to do, and removes the
  half-written folder. Every run logs to `logs/` (`logs/latest.log` is the newest).
- Options: `--check-only` checks the source without writing, `--force`
  replaces an earlier build, `--plain` prints lines instead of the dashboard.

Tested with [OBLITERATUS/Qwen4-35B-A3B-OBLITERATED](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED):
same speed as RadixArk, NLL within ~1-2%, tool calling 87-89/100. The drop is
safety checks, as expected once refusals are removed.

This is an early build, tested on one model so far. Issues and feedback are welcome.

### What the recipe changes

- **DFlash2 for Qwen4.** A small model drafts 5 tokens per step and Qwen4 checks
  them. Faster here than Qwen4's built-in MTP.
- **Smaller reads per step.** FP8 output heads, a 64K-token draft vocabulary, and
  NVFP4 or FP8 for the large layers the checkpoint leaves in BF16.
- **GB10 kernel choice.** Triton hyper-connection kernel above 32 tokens (vllm#73348,
  prompt processing +7%); the unfused path for small batches.
- **More KV cache.** The PLE table lives in GPU memory instead of pinned host
  memory: 4.4M tokens of KV cache instead of 3.2M.
- **Rust frontend.** Faster with many streaming clients. The Anthropic-style
  `/v1/messages` endpoint needs the Python frontend: set
  `VLLM_USE_RUST_FRONTEND: "0"` in the recipe if you use it.
- **No "tk tk tk" output.** On FlashInfer the draft model breaks past 2,112
  tokens of context; the recipe runs it on Triton attention instead.

The recipe pins eugr's image `nightly-20261210` (vLLM `0.35.0rc1.dev754`). The
[mod](mods/qwen4-spark-decode) patches vLLM when the container starts and stops
with an error if vLLM does not match.

## Thanks

[eugr](https://github.com/eugr/spark-vllm-docker) for spark-vllm-docker,
RadixArk for the NVFP4 checkpoint and DFlash2, Mistral for NemoChonk and its
vLLM fork, and OpenUncensored for the abliteration edit.

## License

MIT. The vLLM code in `tests/fixtures/` is Apache-2.0. Models keep their own
licenses: NemoChonk uses the Mistral 5 Ecosystem Open-Weight License.
