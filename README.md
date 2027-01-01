# Fast models on one DGX Spark

Recipes and mods for eugr's community
[spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) that make
large models fast on a single DGX Spark.

| Model | 1 request | 16 requests | Context |
|---|---|---|---|
| [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) | ~62 tok/s | ~256 tok/s | 1M |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | ~120-135 tok/s | ~540 tok/s | 1M |

## Quick start

With [spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) cloned:

```bash
cd ~/spark-vllm-docker
git clone https://github.com/bjarkebolding/spark-vllm-docker-help

# NemoChonk-Nano-95B-A7B: builds the image (~43 GB) and downloads the model (~59 GB)
./run-recipe.sh spark-vllm-docker-help/recipes/nemochonk-nano-95b-a7b-mxfp4.yaml --solo --setup

# or Qwen4-35B-A3B: pulls eugr's image and downloads the model (~95 GB in total)
./run-recipe.sh spark-vllm-docker-help/recipes/qwen4-35b-a3b-nvfp4-fast.yaml --solo --setup
```

- Keep the folder name; the recipes use it to find their mods.
- Later runs: drop `--setup`. Add `-d` to run in the background.
- API: `http://localhost:8000/v1` (OpenAI-compatible).
- Stop: `./launch-cluster.sh --solo stop`. One model at a time.

## NemoChonk-Nano-95B-A7B

`recipes/nemochonk-nano-95b-a7b-mxfp4.yaml` runs Mistral's official
[checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on
Mistral's [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview),
pinned to commit `16916ca8`. `--setup` builds the image from it (~43 GB) and
downloads the model (~59 GB); the weights take ~57 GiB of memory. API model
name: `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

| | |
|---|---|
| 1 request | ~62 tok/s on average, 50-76 depending on the text |
| 4 / 8 / 16 requests | ~132 / 182 / 256 tok/s in total |
| Prompt processing | ~2,400-2,450 tok/s |
| Tool calling | 93-97/100 (tool-eval-bench hardmode) |
| GSM8K (1319, low effort) | 96.7-97.2% (BF16 trunk: 97.1%) |
| Context | 1M tokens, 20/20 needles found; KV cache 4.75M tokens |

### What the recipe changes

- **Experts on Humming W4A16.** The fork's MXFP4 kernel is SM100/103 only.
- **NVFP4 trunk and drafter.** The checkpoint stores these as BF16 with MXFP8
  scales. Online NVFP4 (Marlin) is 1.7x faster than BF16/MXFP8 on GB10.
- **Cheaper heads.** NVFP4 draft head, FP8 verifier head.
  `NEMOCHONK_VERIFIER_HEAD: nvfp4` is ~5% faster with slightly more logit drift.
- **2-token MTP.** Fewer tokens per verify step read fewer experts; faster
  than 3 or 4 here.
- **MTP fix** from vllm#75718.

### Uncensored variant

```bash
./run-recipe.sh spark-vllm-docker-help/recipes/nemochonk-nano-95b-a7b-uncensored.yaml --solo --setup
```

Same setup, serving `NemoChonk-Nano-95B-A7B-Uncensored`. On first start the
`nemochonk-uncensored` mod downloads OpenUncensored's 1 MB abliteration edit,
applies it to Mistral's official checkpoint (about a minute, 59 GB written to
`~/.cache/huggingface/local`), and checks the result against their published
hashes. Measured: 61.3 tok/s, GSM8K 97.0%, tool calling 93/100 on all three
seeds.

`tools/nemochonk_bench.py`, `nemochonk_gsm8k.py` and `nemochonk_ppl.py` measure
speed, GSM8K and logprob drift against a running server.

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

Run it as in [Quick start](#quick-start); it needs ~95 GB of free disk space.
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

eugr for spark-vllm-docker, RadixArk for the NVFP4 checkpoint and DFlash2, and
Mistral for NemoChonk and its vLLM fork.

## License

MIT. The vLLM code in `tests/fixtures/` is Apache-2.0.
