import yaml

from hr_agent.config import GOLDEN_PATH
from training.make_dataset import build, skeleton


def test_no_golden_query_leaks_into_training():
    examples, stats = build(limit_per_template=10)
    golden = {skeleton(q["sql"]) for q in yaml.safe_load(GOLDEN_PATH.read_text())}
    assert stats["kept"] > 100
    assert not golden & {skeleton(e["completion"][0]["content"]) for e in examples}


def test_skeleton_ignores_values_and_aliases():
    a = skeleton("SELECT e.status FROM employees e WHERE e.employee_id = 1")
    b = skeleton("SELECT x.status FROM employees AS x WHERE x.employee_id = 99")
    assert a == b
