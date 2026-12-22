"""Turn the database schema and semantic layer into context for the model."""

import re
from functools import lru_cache

import yaml

from .config import SEMANTIC_PATH
from .database import get_columns


@lru_cache
def load_semantic_layer() -> dict:
    return yaml.safe_load(SEMANTIC_PATH.read_text())


def match_metrics(question: str) -> dict[str, str]:
    """Return the metrics whose name or synonym appears in the question."""
    text = question.lower()
    found = {}
    for name, metric in load_semantic_layer()["metrics"].items():
        terms = [name.replace("_", " "), *metric["synonyms"]]
        if any(re.search(rf"\b{re.escape(term)}\b", text) for term in terms):
            found[name] = metric["definition"]
    return found


def build_context(question: str) -> str:
    layer = load_semantic_layer()
    lines = ["Tables:"]
    for table, columns in get_columns().items():
        cols = ", ".join(f"{name} {kind}" for name, kind in columns)
        lines.append(f"- {table}({cols})\n  {layer['tables'][table]}")
    lines += ["Joins:", *(f"- {join}" for join in layer["joins"])]
    lines += ["Notes:", *(f"- {note}" for note in layer["notes"])]
    metrics = match_metrics(question)
    if metrics:
        lines += ["Metric definitions:", *(f"- {k}: {v}" for k, v in metrics.items())]
    return "\n".join(lines)
