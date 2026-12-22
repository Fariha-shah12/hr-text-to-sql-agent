"""Project paths, in one place."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.environ.get("HR_DB_PATH", ROOT / "data" / "hr.duckdb"))
SEMANTIC_PATH = ROOT / "semantic_layer.yaml"
MODELS_PATH = ROOT / "models.yaml"
GOLDEN_PATH = ROOT / "evals" / "golden.yaml"
