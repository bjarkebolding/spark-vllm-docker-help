#!/usr/bin/env python3
"""GSM8K accuracy on the first N test problems against a running server."""
import argparse
import glob
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq

INSTRUCTION = "Solve the problem. End your answer with a final line of the form '#### <number>'."


def load(n):
    root = os.path.expanduser("~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots")
    path = sorted(glob.glob(f"{root}/*/main/test-*.parquet"))[0]
    rows = pq.read_table(path).to_pylist()[:n]
    return [(r["question"], r["answer"].split("####")[-1].strip().replace(",", "")) for r in rows]


def extract(text):
    m = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"(-?[\d,]*\.?\d+)", text)
    return m[-1].replace(",", "").rstrip(".") if m else None


def same(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def ask(base, model, effort, question):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": f"{INSTRUCTION}\n\n{question}"}],
        "max_tokens": 8192,
        "temperature": 0,
        "reasoning_effort": effort,
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    return d["choices"][0]["message"].get("content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out")
    args = ap.parse_args()

    problems = load(args.n)
    start = time.time()
    with ThreadPoolExecutor(args.concurrency) as pool:
        answers = list(pool.map(lambda p: ask(args.base, args.model, args.effort, p[0]), problems))
    results = [same(extract(a), gold) for a, (_, gold) in zip(answers, problems)]
    correct = sum(results)
    print(f"{args.label}: {correct}/{len(results)} ({100 * correct / len(results):.1f}%) in {time.time() - start:.0f}s")
    if args.out:
        with open(args.out, "a") as fh:
            fh.write(
                json.dumps(
                    {
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "label": args.label,
                        "effort": args.effort,
                        "correct": correct,
                        "n": len(results),
                        "per_problem": results,
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
