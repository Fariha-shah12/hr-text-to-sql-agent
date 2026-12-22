import asyncio

import pytest
import yaml
from mcp import Client

from evals.compare import results_match
from evals.run_eval import evaluate, summarize
from hr_agent.agent import Agent, RoutedAgent, mcp_over_stdio
from hr_agent.config import GOLDEN_PATH
from hr_agent.database import run_query
from hr_agent.llm import Completion, extract_sql
from hr_agent.mcp_server import server
from hr_agent.router import complexity_score
from hr_agent.semantic import build_context, match_metrics

GOLDEN = yaml.safe_load(GOLDEN_PATH.read_text())
GOOD, BAD = "SELECT COUNT(*) FROM employees", "SELECT missing_column FROM employees"


class FakeLLM:
    """Returns prepared answers, so tests need no model or API key."""

    def __init__(self, name, *replies):
        self.name, self.replies, self.seen = name, list(replies), []

    async def complete(self, messages):
        self.seen.append([dict(m) for m in messages])
        return Completion(self.replies.pop(0), cost_usd=0.01)


class OracleLLM:
    """Looks up the reference answer, to prove the evaluation itself is correct."""

    name = "oracle"

    async def complete(self, messages):
        answer = next(q["sql"] for q in GOLDEN if f"Question: {q['question']}\n"
                      in messages[-1]["content"])
        return Completion(f"```sql\n{answer};\n```", cost_usd=0.0)


def run(coroutine_function, transport=server):
    async def inner():
        async with Client(transport) as client:
            return await coroutine_function(client)
    return asyncio.run(inner())


def test_mcp_tools_over_stdio():
    async def check(client):
        tools = {t.name for t in (await client.list_tools()).tools}
        good = await client.call_tool("run_query", {"sql": GOOD})
        bad = await client.call_tool("run_query", {"sql": "DROP TABLE employees"})
        return tools, good.structured_content, bad.structured_content

    tools, good, bad = run(check, mcp_over_stdio())
    assert tools == {"get_schema", "run_query"}
    assert good["rows"] == [[300]] and bad["ok"] is False


def test_agent_repairs_a_failed_query():
    llm = FakeLLM("small", BAD, GOOD)
    result = run(lambda c: Agent(llm, c).ask("How many employees are there?"))
    assert result.error is None and result.attempts == 2 and result.rows == [[300]]
    assert "missing_column" in llm.seen[1][-1]["content"]
    assert result.cost_usd == pytest.approx(0.02)


def test_router_escalates_after_failure():
    small, large = FakeLLM("small", BAD), FakeLLM("large", GOOD)
    result = run(lambda c: RoutedAgent(Agent(small, c, 1), Agent(large, c, 1), 3)
                 .ask("How many employees are there?"))
    assert result.models == ["small", "large"] and result.attempts == 2


def test_router_sends_hard_questions_to_large():
    small, large = FakeLLM("small"), FakeLLM("large", GOOD)
    result = run(lambda c: RoutedAgent(Agent(small, c), Agent(large, c), 3)
                 .ask("What was the attrition rate by department?"))
    assert result.models == ["large"]


def test_complexity_rises_with_difficulty():
    def mean(level):
        scores = [complexity_score(q["question"]) for q in GOLDEN
                  if q["split"] == "dev" and q["difficulty"] == level]
        return sum(scores) / len(scores)
    assert mean("easy") < mean("hard")


def test_perfect_answers_score_100():
    records = run(lambda c: evaluate(Agent(OracleLLM(), c), GOLDEN, 1))
    assert [r["id"] for r in records if not r["correct"]] == []
    assert summarize(records)["accuracy"] == 100


def test_golden_set_is_valid():
    assert len({q["id"] for q in GOLDEN}) == len({q["question"] for q in GOLDEN}) == len(GOLDEN)
    for item in GOLDEN:
        result = run_query(item["sql"])
        assert result.rows and not result.truncated, item["id"]


def test_result_comparison():
    assert results_match([("A", 1.234)], [(1.23, "A")])
    assert results_match([(1,), (2,)], [[2], [1]])
    assert not results_match([(1,), (2,)], [[2], [1]], ordered=True)
    assert not results_match([(1,)], [[2]])
    assert not results_match([(1,)], [])


def test_semantic_layer_adds_matching_metrics_only():
    assert "attrition_rate" in match_metrics("What was turnover last year?")
    assert "Metric definitions" not in build_context("List all departments.")


def test_extract_sql():
    assert extract_sql("Here:\n```sql\nSELECT 1;\n```") == extract_sql("SELECT 1;") == "SELECT 1"
