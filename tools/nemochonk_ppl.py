#!/usr/bin/env python3
"""Teacher-forced per-token log-probs of fixed passages, for head/quant comparisons."""
import json
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PASSAGES = [
    (REPO.parent / "README.md").read_text()[:6000],
    (REPO.parent / "launch-cluster.sh").read_text()[:6000],
    (REPO / "tools/qwen4-nvfp4-from-bf16.py").read_text()[:6000],
]


def logprobs(base, model, text):
    body = {"model": model, "prompt": text, "max_tokens": 1, "prompt_logprobs": 0, "temperature": 0}
    req = urllib.request.Request(f"{base}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=600))
    out = []
    for tok in d["choices"][0]["prompt_logprobs"][1:]:
        out.append(next(iter(tok.values()))["logprob"])
    return out


def main():
    base = "http://localhost:8000"
    model = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    res = [logprobs(base, model, p) for p in PASSAGES]
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(res))
    flat = [x for r in res for x in r]
    print(f"tokens={len(flat)} mean_nll={-sum(flat)/len(flat):.4f}")
    if len(sys.argv) > 2:
        ref = [x for r in json.loads(Path(sys.argv[2]).read_text()) for x in r]
        diff = [abs(a - b) for a, b in zip(flat, ref)]
        print(f"vs ref: mean |dlogprob|={sum(diff)/len(diff):.4f} max={max(diff):.3f}")


if __name__ == "__main__":
    main()
