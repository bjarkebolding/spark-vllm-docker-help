#!/usr/bin/env python3
"""Single-stream decode benchmark with MTP acceptance and run-to-run spread."""
import argparse
import json
import re
import time
import urllib.request

PROMPTS = {
    "code": "Write a Python CLI task manager with tests.",
    "prose": "Write a 900-word narrative about a lighthouse keeper.",
    "math": "A train leaves at 9:40 and travels 312 km at 78 km/h, then 145 km at 58 km/h "
    "after a 25 minute stop. When does it arrive? Show your work.",
    "edit": "Refactor this function for readability and explain each change:\n"
    "def f(a):\n r=[]\n for i in range(len(a)):\n  if a[i]%2==0 and a[i]>0: r.append(a[i]*a[i])\n"
    "  elif a[i]<0: r.append(-a[i])\n return r",
    "json": "Produce a JSON array of 15 fictional employees with name, role, team, start_date "
    "and a list of skills. Output only JSON.",
    "translate": "Translate into French, German and Spanish: 'The quarterly report shows revenue "
    "growth in every region, but rising costs reduced the operating margin. The board will "
    "review the hiring plan next month.'",
    "summary": "Explain how a CPU cache hierarchy works, then summarize the key points as a "
    "bulleted list for a beginner.",
    "chat": "I'm planning a three-day trip to Lisbon in March. What should I see and eat, and "
    "how should I get around?",
}


def spec_counters(base):
    text = urllib.request.urlopen(f"{base}/metrics", timeout=30).read().decode()
    out = {}
    for name in ("num_drafts_total", "num_accepted_tokens_total"):
        m = re.search(rf"^vllm:spec_decode_{name}\{{[^}}]*\}} ([0-9.e+]+)$", text, re.M)
        out[name] = float(m.group(1)) if m else 0.0
    return out


def run(base, model, prompt, max_tokens, effort):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.time()
    first = None
    tokens = 0
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                tokens = chunk["usage"]["completion_tokens"]
            if first is None and chunk.get("choices"):
                delta = chunk["choices"][0].get("delta", {})
                if delta.get("content") or delta.get("reasoning"):
                    first = time.time()
    end = time.time()
    return tokens, first - start, end - first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out")
    args = ap.parse_args()

    run(args.base, args.model, "Hi", 16, args.effort)
    rows = []
    for rep in range(args.runs):
        for name, prompt in PROMPTS.items():
            before = spec_counters(args.base)
            tokens, ttft, decode_s = run(args.base, args.model, prompt, args.max_tokens, args.effort)
            after = spec_counters(args.base)
            drafts = after["num_drafts_total"] - before["num_drafts_total"]
            accepted = after["num_accepted_tokens_total"] - before["num_accepted_tokens_total"]
            rows.append(
                {
                    "label": args.label,
                    "rep": rep,
                    "prompt": name,
                    "tokens": tokens,
                    "ttft_s": round(ttft, 3),
                    "decode_s": round(decode_s, 3),
                    "drafts": drafts,
                    "accepted": accepted,
                }
            )

    if args.out:
        with open(args.out, "a") as fh:
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            for r in rows:
                fh.write(json.dumps({"time": stamp, **r}) + "\n")

    print(f"{'prompt':10s} {'tok/s':>7s} {'accept':>7s} {'steps/s':>8s}")
    for name in PROMPTS:
        rs = [r for r in rows if r["prompt"] == name]
        tps = sum(r["tokens"] for r in rs) / sum(r["decode_s"] for r in rs)
        acc = 1 + sum(r["accepted"] for r in rs) / sum(r["drafts"] for r in rs)
        print(f"{name:10s} {tps:7.1f} {acc:7.2f} {tps / acc:8.1f}")
    per_rep = []
    for rep in range(args.runs):
        rs = [r for r in rows if r["rep"] == rep]
        per_rep.append(sum(r["tokens"] for r in rs) / sum(r["decode_s"] for r in rs))
    tps = sum(r["tokens"] for r in rows) / sum(r["decode_s"] for r in rows)
    acc = 1 + sum(r["accepted"] for r in rows) / sum(r["drafts"] for r in rows)
    spread = (max(per_rep) - min(per_rep)) / tps * 100 if len(per_rep) > 1 else 0.0
    print(
        f"{'ALL':10s} {tps:7.1f} {acc:7.2f} {tps / acc:8.1f}   "
        f"runs: {', '.join(f'{x:.1f}' for x in per_rep)} (spread {spread:.1f}%)"
    )


if __name__ == "__main__":
    main()
