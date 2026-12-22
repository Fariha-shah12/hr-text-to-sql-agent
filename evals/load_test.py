"""Measure latency and throughput of the served model at several concurrency levels.

Usage: python -m evals.load_test --setup small --concurrency 1 4 16
"""

import argparse
import asyncio
import time

from hr_agent.llm import build_messages, load_llm
from hr_agent.semantic import build_context

from .run_eval import load_golden, percentile


async def measure(llm, prompts: list, concurrency: int, requests: int) -> dict:
    gate = asyncio.Semaphore(concurrency)

    async def one(index: int):
        async with gate:
            return await llm.complete(prompts[index % len(prompts)])

    start = time.perf_counter()
    replies = await asyncio.gather(*(one(i) for i in range(requests)))
    elapsed = time.perf_counter() - start
    seconds = [r.seconds for r in replies]
    return {"p50": percentile(seconds, 0.5), "p95": percentile(seconds, 0.95),
            "requests_per_s": requests / elapsed,
            "output_tokens_per_s": sum(r.output_tokens for r in replies) / elapsed}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", choices=["small", "large"], default="small")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--requests", type=int, default=64)
    args = parser.parse_args()
    llm = load_llm(args.setup)
    prompts = [build_messages(build_context(q["question"]), q["question"])
               for q in load_golden("dev")]
    await measure(llm, prompts, 4, 8)  # Warm up first, so the numbers are fair.
    print("| Concurrency | p50 s | p95 s | Requests/s | Output tokens/s |\n|---|---|---|---|---|")
    for level in args.concurrency:
        m = await measure(llm, prompts, level, args.requests)
        print(f"| {level} | {m['p50']:.2f} | {m['p95']:.2f} | {m['requests_per_s']:.1f} | "
              f"{m['output_tokens_per_s']:.0f} |")


if __name__ == "__main__":
    asyncio.run(main())
