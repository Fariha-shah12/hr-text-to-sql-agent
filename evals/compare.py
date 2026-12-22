"""Execution accuracy: a query is correct when it returns the right data.

Column names and column order are ignored, extra columns are allowed, and row order counts only
when the question asks for an order. Numbers match within 0.006, so ROUND(x, 2) is accepted.
"""

import math
from itertools import permutations

TOLERANCE = 0.006
MAX_COLUMNS = 7


def _normalize(value):
    if value is None:
        return (0, "")
    if isinstance(value, (bool, int, float)) or hasattr(value, "as_tuple"):
        return (1, float(value))
    return (2, str(value).removesuffix(" 00:00:00"))


def _cells_match(a, b) -> bool:
    if a[0] != b[0]:
        return False
    return math.isclose(a[1], b[1], abs_tol=TOLERANCE) if a[0] == 1 else a[1] == b[1]


def results_match(expected: list, actual: list, ordered: bool = False) -> bool:
    if len(expected) != len(actual):
        return False
    if not expected:
        return True
    want = [tuple(_normalize(v) for v in row) for row in expected]
    got = [tuple(_normalize(v) for v in row) for row in actual]
    if not len(want[0]) <= len(got[0]) <= MAX_COLUMNS:
        return False
    if not ordered:
        want.sort()
    for columns in permutations(range(len(got[0])), len(want[0])):
        candidate = [tuple(row[i] for i in columns) for row in got]
        if not ordered:
            candidate.sort()
        if all(_cells_match(a, b) for w, c in zip(want, candidate, strict=True)
               for a, b in zip(w, c, strict=True)):
            return True
    return False
