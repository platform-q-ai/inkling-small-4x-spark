#!/usr/bin/env python3
"""Verify 100% greedy parity between head2 (2-bit screen + exact BF16 top-128 rescore)
and full-vocab exact BF16 (triggered via logprobs=True) across 5 diverse prompts.

Usage:
    python3 scripts/verify_greedy_parity.py --url http://127.0.0.1:8100/v1
"""
import argparse
import json
import sys
import time
import urllib.request

PROMPTS = [
    "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq.",
    "Explain why TCP uses a three-way handshake in exactly three bullet points.",
    "Count from 1 to 40 separated by commas, no extra text.",
    "Output a JSON object with keys name, version, features (list of 4 strings), and stable (bool) for a fictional database.",
    "Derive the closed-form sum of the first n squares step by step.",
]


def call(url: str, model: str, prompt: str, max_tokens: int, logprobs: bool):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "logprobs": logprobs,
    }
    if logprobs:
        body["top_logprobs"] = 5
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read())
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    ntok = data["usage"]["completion_tokens"]
    text = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
    return text, ntok, dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8100/v1")
    ap.add_argument("--model", default="ink2")
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    matches = 0
    for idx, prompt in enumerate(PROMPTS, 1):
        fast_txt, n_fast, t_fast = call(args.url, args.model, prompt, args.max_tokens, False)
        exact_txt, n_exact, t_exact = call(args.url, args.model, prompt, args.max_tokens, True)
        same = fast_txt == exact_txt
        matches += int(same)
        print(
            f"Prompt {idx}: exact_match={same} | "
            f"head2={n_fast / t_fast:.1f} tok/s ({n_fast}t/{t_fast:.2f}s) | "
            f"full_bf16={n_exact / t_exact:.1f} tok/s ({n_exact}t/{t_exact:.2f}s)"
        )
        if not same:
            for k in range(min(len(fast_txt), len(exact_txt))):
                if fast_txt[k] != exact_txt[k]:
                    print(f"  First diff at char {k}: head2={fast_txt[max(0,k-20):k+40]!r} vs full={exact_txt[max(0,k-20):k+40]!r}")
                    break

    print(f"GREEDY PARITY: {matches}/{len(PROMPTS)}")
    return 0 if matches == len(PROMPTS) else 1


if __name__ == "__main__":
    sys.exit(main())
