"""Evaluate one setup on the golden questions and update the results table.

Examples:
    python -m evals.run_eval --setup large
    python -m evals.run_eval --setup small --label "small + QLoRA + 4-bit"
    python -m evals.run_eval --setup router --min-accuracy 80
"""

import argparse
import asyncio
import json
import re
import statistics
import sys

import yaml
from mcp import Client

from hr_agent import database
from hr_agent.agent import build_agent, mcp_over_stdio
from hr_agent.config import GOLDEN_PATH, ROOT

from .compare import results_match

RESULTS = ROOT / "results"


def load_golden(split: str) -> list[dict]:
    return [q for q in yaml.safe_load(GOLDEN_PATH.read_text()) if q["split"] == split]


async def evaluate(agent, questions: list[dict], runs: int) -> list[dict]:
    records = []
    for run in range(1, runs + 1):
        for item in questions:
            result = await agent.ask(item["question"])
            expected = database.run_query(item["sql"]).rows
            correct = result.error is None and results_match(
                expected, result.rows, item.get("ordered", False))
            records.append({
                "run": run, "id": item["id"], "difficulty": item["difficulty"],
                "correct": correct, "sql": result.sql, "error": result.error,
                "attempts": result.attempts, "seconds": round(result.seconds, 4),
                "cost_usd": result.cost_usd, "models": result.models})
        print(f"Run {run}/{runs} finished", file=sys.stderr)
    return records


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(records: list[dict]) -> dict:
    def accuracy(rows):
        return 100 * sum(r["correct"] for r in rows) / len(rows)

    by_run = [accuracy([r for r in records if r["run"] == n])
              for n in sorted({r["run"] for r in records})]
    costs = [r["cost_usd"] for r in records]
    seconds = [r["seconds"] for r in records]
    return {
        "questions": len({r["id"] for r in records}), "runs": len(by_run),
        "accuracy": statistics.mean(by_run),
        "accuracy_std": statistics.stdev(by_run) if len(by_run) > 1 else 0.0,
        "by_difficulty": {level: accuracy([r for r in records if r["difficulty"] == level])
                          for level in ("easy", "medium", "hard")
                          if any(r["difficulty"] == level for r in records)},
        "p50_seconds": percentile(seconds, 0.5), "p95_seconds": percentile(seconds, 0.95),
        "usd_per_1k": None if None in costs else 1000 * sum(costs) / len(costs)}


def write_table() -> str:
    lines = ["| Setup | Accuracy % (mean ± std) | Easy | Medium | Hard | p50 s | p95 s "
             "| USD per 1K |",
             "|---|---|---|---|---|---|---|---|"]
    for path in sorted(RESULTS.glob("*.json")):
        data = json.loads(path.read_text())
        if data["split"] != "test":
            continue
        s = data["summary"]
        levels = [f"{s['by_difficulty'].get(k, float('nan')):.1f}"
                  for k in ("easy", "medium", "hard")]
        cost = "n/a" if s["usd_per_1k"] is None else f"{s['usd_per_1k']:.3f}"
        lines.append(f"| {data['label']} | {s['accuracy']:.1f} ± {s['accuracy_std']:.1f} | "
                     f"{' | '.join(levels)} | {s['p50_seconds']:.2f} | {s['p95_seconds']:.2f} | "
                     f"{cost} |")
    table = "\n".join(lines) + "\n"
    (RESULTS / "summary.md").write_text(table)
    return table


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", choices=["small", "large", "router"], required=True)
    parser.add_argument("--label", help="Name shown in the results table")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--min-accuracy", type=float, help="Exit with an error below this score")
    args = parser.parse_args()

    label = args.label or args.setup
    async with Client(mcp_over_stdio()) as client:
        records = await evaluate(build_agent(args.setup, client), load_golden(args.split),
                                 args.runs)
    summary = summarize(records)
    RESULTS.mkdir(exist_ok=True)
    name = re.sub(r"[^a-z0-9]+", "-", f"{label} {args.split}".lower()).strip("-")
    (RESULTS / f"{name}.json").write_text(json.dumps(
        {"label": label, "split": args.split, "summary": summary, "records": records}, indent=2))
    print(json.dumps(summary, indent=2))
    print(write_table())
    if args.min_accuracy is not None and summary["accuracy"] < args.min_accuracy:
        sys.exit(f"Accuracy {summary['accuracy']:.1f}% is below {args.min_accuracy}%")


if __name__ == "__main__":
    asyncio.run(main())
