"""Rebuild OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored from Mistral's checkpoint and abliteration_edit.safetensors.

    pip install torch safetensors
    python apply_edit.py <mistral checkpoint dir> abliteration_edit.safetensors <output dir>

The input is mistralai/NemoChonk-Nano-95B-A7B-Preview (consolidated-*.safetensors, consolidated.safetensors.index.json,
params.json, tekken.json). Tensors with MXFP8 scales come out bit-identical to this repo's; in BF16 tensors about
0.01% of values can come out a few last bits apart (float64 summation order differs between CPUs).

What it does, per block b listed in the edit file (blocks 8 to 35), on every dense residual writer of the block
(attention.wo, shared_experts.w2, routed_expert_up_proj, ffn.ffn.w2):

    T = W - B_b diag(s_b) B_b^T W          B_b: orthonormal basis [3072, k], s_b: strengths [k]

  * BF16 tensors: T is rounded to BF16, with the rounding error fed back along B_b for 3 rounds.
  * Tensors with an MXFP8 qscale_weight (1x32 blocks, power-of-two scales, applied by vLLM when it loads the model):
    T is stored on the FP8 grid vLLM serves, so the loader's own rounding is exact. A block's scale is doubled only
    where an edited value would exceed the FP8 maximum (448), and the rounding error is fed back along B_b for 5
    rounds. Mistral's BF16 values are mostly not on their own FP8 grid, so for these tensors the stored difference
    from the stock checkpoint also holds that rounding (which vLLM applies to the stock weights at load anyway).
    Check them in the edit directions: B_b^T W_new ~= (1 - s) B_b^T W_old.

Everything else (MXFP4 routed experts, router, norms, vision encoder, MTP drafter, other blocks) is copied as is.
"""
import json
import os
import re
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

WRITER = re.compile(r"^layers\.(\d+)\.(attention\.wo|shared_experts\.w2|routed_expert_up_proj|ffn\.ffn\.w2)\.weight$")
FP8 = torch.float8_e4m3fn


def blocks_of_layers(pattern: str) -> list[int]:
    """Block of each checkpoint layer: a new block starts at every mixer (M or *) of hybrid_layer_pattern."""
    out, b = [], -1
    for c in pattern:
        if c in "M*":
            b += 1
        out.append(b)
    return out


def edit_tensor(W0: torch.Tensor, B: torch.Tensor, s: torch.Tensor, qscale=None):
    """The edited tensor (BF16) and its qscale (or None)."""
    B, s, W0 = B.double(), s.double(), W0.double()
    T = W0 - B @ (s[:, None] * (B.T @ W0))
    if qscale is None:
        tgt = T.clone()
        for _ in range(3):
            W1 = tgt.to(torch.bfloat16).double()
            tgt = tgt + B @ (B.T @ (T - W1))
        return W1.to(torch.bfloat16), None
    sc = qscale.double()
    r, c = W0.shape
    need = (T.abs().view(r, c // 32, 32).amax(-1) / sc) > 448
    while need.any():
        sc = torch.where(need, sc * 2, sc)
        need = (T.abs().view(r, c // 32, 32).amax(-1) / sc) > 448
    S = sc.repeat_interleave(32, dim=1)
    tgt = T.clone()
    for _ in range(5):
        deq = (tgt / S).clamp(-448, 448).float().to(FP8).double() * S
        tgt = tgt + B @ (B.T @ (T - deq))
    return deq.to(torch.bfloat16), sc.float()


def main(src: str, edit_path: str, dst: str) -> None:
    torch.set_num_threads(os.cpu_count() or 8)
    params = json.load(open(os.path.join(src, "params.json")))
    blocks = blocks_of_layers(params["hybrid_layer_pattern"])
    E = load_file(edit_path)
    index = json.load(open(os.path.join(src, "consolidated.safetensors.index.json")))
    os.makedirs(dst, exist_ok=True)
    for name in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
        shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(os.path.join(src, shard), "pt") as f:
            meta, keys = f.metadata(), list(f.keys())
            todo = [k for k in keys if (m := WRITER.match(k)) and f"B.{blocks[int(m.group(1))]}" in E]
            if not todo:
                shutil.copyfile(os.path.join(src, shard), os.path.join(dst, shard))
                print(shard, "copied unchanged", flush=True)
                continue
            out = {k: f.get_tensor(k) for k in keys}
        for k in todo:
            b = blocks[int(WRITER.match(k).group(1))]
            sk = k.replace(".weight", ".qscale_weight")
            out[k], sc = edit_tensor(out[k], E[f"B.{b}"], E[f"s.{b}"], out.get(sk))
            if sc is not None:
                out[sk] = sc
        save_file(out, os.path.join(dst, shard), metadata=meta)
        print(shard, len(todo), "tensors edited", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
