"""The agent: read the schema, write SQL, run it, and repair it when it fails."""

import argparse
import asyncio
import os
import sys
import time
from dataclasses import dataclass, field

from mcp import Client, StdioServerParameters

from .llm import build_messages, extract_sql, load_config, load_llm
from .router import complexity_score


@dataclass
class AgentResult:
    question: str
    sql: str = ""
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    error: str | None = None
    attempts: int = 0
    seconds: float = 0.0
    cost_usd: float | None = 0.0
    models: list[str] = field(default_factory=list)


def _add_cost(total: float | None, extra: float | None) -> float | None:
    return None if total is None or extra is None else total + extra


class Agent:
    """Uses the database only through MCP tools, never directly."""

    def __init__(self, llm, client: Client, max_attempts: int = 3):
        self.llm, self.client, self.max_attempts = llm, client, max_attempts

    async def ask(self, question: str) -> AgentResult:
        start = time.perf_counter()
        result = AgentResult(question, models=[self.llm.name])
        schema = await self.client.call_tool("get_schema", {"question": question})
        messages = build_messages(schema.content[0].text, question)
        for result.attempts in range(1, self.max_attempts + 1):
            reply = await self.llm.complete(messages)
            result.cost_usd = _add_cost(result.cost_usd, reply.cost_usd)
            result.sql = extract_sql(reply.text)
            response = await self.client.call_tool("run_query", {"sql": result.sql})
            output = response.structured_content
            result.error = None if output["ok"] else output["error"]
            if output["ok"]:
                result.columns, result.rows = output["columns"], output["rows"]
                break
            messages += [{"role": "assistant", "content": result.sql},
                         {"role": "user", "content": f"That query failed: {result.error}\n"
                                                     "Return a corrected query only."}]
        result.seconds = time.perf_counter() - start
        return result


class RoutedAgent:
    """Send easy questions to the small model. Escalate hard or failed ones to the large model."""

    def __init__(self, small: Agent, large: Agent, threshold: int):
        self.small, self.large, self.threshold = small, large, threshold

    async def ask(self, question: str) -> AgentResult:
        if complexity_score(question) >= self.threshold:
            return await self.large.ask(question)
        first = await self.small.ask(question)
        if first.error is None:
            return first
        second = await self.large.ask(question)
        second.attempts += first.attempts
        second.seconds += first.seconds
        second.cost_usd = _add_cost(first.cost_usd, second.cost_usd)
        second.models = first.models + second.models
        return second


def build_agent(setup: str, client: Client) -> Agent | RoutedAgent:
    config = load_config()
    attempts = config["agent"]["max_attempts"]
    if setup == "router":
        return RoutedAgent(Agent(load_llm("small"), client, attempts),
                           Agent(load_llm("large"), client, attempts),
                           config["router"]["threshold"])
    return Agent(load_llm(setup), client, attempts)


def mcp_over_stdio() -> StdioServerParameters:
    # The server gets a minimal environment, so API keys are never passed to it.
    env = {k: os.environ[k] for k in ("HR_DB_PATH", "PYTHONPATH") if k in os.environ}
    return StdioServerParameters(command=sys.executable, args=["-m", "hr_agent.mcp_server"],
                                 env=env)


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Ask the HR database a question.")
    parser.add_argument("question")
    parser.add_argument("--setup", choices=["small", "large", "router"], default="router")
    args = parser.parse_args()
    async with Client(mcp_over_stdio()) as client:
        result = await build_agent(args.setup, client).ask(args.question)
    print(f"Model: {' -> '.join(result.models)} | attempts: {result.attempts} "
          f"| {result.seconds:.2f}s\n\n{result.sql}\n")
    if result.error:
        sys.exit(f"Failed: {result.error}")
    print(" | ".join(result.columns))
    for row in result.rows[:20]:
        print(" | ".join(str(v) for v in row))


if __name__ == "__main__":
    asyncio.run(_main())
