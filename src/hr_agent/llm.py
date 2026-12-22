"""One small client for every model. vLLM, Azure OpenAI and OpenAI share the same API shape."""

import os
import re
import time
from dataclasses import dataclass

import yaml
from openai import AsyncOpenAI

from .config import MODELS_PATH

SYSTEM_PROMPT = (
    "You write DuckDB SQL for an HR database. Use only the tables and columns given. "
    "Use the metric definitions when they apply. Return one SELECT query and nothing else.")


def build_messages(context: str, question: str) -> list[dict]:
    """The same prompt is used for training and for inference."""
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{context}\n\nQuestion: {question}\nSQL:"}]


def extract_sql(text: str) -> str:
    block = re.search(r"```(?:sql|duckdb)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (block.group(1) if block else text).strip().rstrip(";")


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    cost_usd: float | None = None


class LLM:
    def __init__(self, name: str, settings: dict):
        self.name = name
        self.settings = settings
        self.model = os.environ.get(settings["model_env"], settings.get("model", ""))
        base_url = os.environ.get(settings["base_url_env"], settings.get("base_url", ""))
        if not self.model or not base_url:
            raise ValueError(f"Set {settings['model_env']} and {settings['base_url_env']} "
                             f"to use the '{name}' model.")
        self.client = AsyncOpenAI(
            base_url=base_url, api_key=os.environ.get(settings["api_key_env"], "not-needed"))

    async def complete(self, messages: list[dict]) -> Completion:
        start = time.perf_counter()
        reply = await self.client.chat.completions.create(
            model=self.model, messages=messages, **self.settings.get("request", {}))
        seconds = time.perf_counter() - start
        usage = reply.usage
        tokens_in, tokens_out = (usage.prompt_tokens, usage.completion_tokens) if usage else (0, 0)
        return Completion(reply.choices[0].message.content or "", tokens_in, tokens_out, seconds,
                          self._cost(tokens_in, tokens_out, seconds))

    def _cost(self, tokens_in: int, tokens_out: int, seconds: float) -> float | None:
        s = self.settings
        if s.get("gpu_usd_per_hour") is not None:
            return s["gpu_usd_per_hour"] * seconds / 3600
        if s.get("usd_per_million_input") is None or s.get("usd_per_million_output") is None:
            return None  # Prices not filled in, so cost is reported as n/a.
        return (tokens_in * s["usd_per_million_input"]
                + tokens_out * s["usd_per_million_output"]) / 1e6


def load_config() -> dict:
    return yaml.safe_load(MODELS_PATH.read_text())


def load_llm(name: str) -> LLM:
    return LLM(name, load_config()["models"][name])
