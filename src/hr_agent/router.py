"""A small, explainable router: score how hard a question looks from its wording.

This is a baseline on purpose. Tune the threshold on the dev split, never on the test split.
"""

import re

SIGNALS = {
    r"\b(rate|percent|percentage|share|ratio)\b": 2,
    r"\b(attrition|turnover|tenure)\b": 1,
    r"\b(compare|compared|difference|change|growth|trend|month over month|year over year)\b": 2,
    r"\b(never|without|no longer|not have|did not|have not|haven't)\b": 2,
    r"\b(rank|highest-paid|top \w+ (in|per|for) each|each department's)\b": 2,
    r"\b(above|below|more than|less than|exceeds?) (the |their )?(\w+ )?(average|midpoint)\b": 2,
    r"\b(both|as well as|who also)\b": 1,
    r"\b(per|by|for each|in each|every)\b": 1,
    r"\b(average|median)\b": 1,
}


def complexity_score(question: str) -> int:
    text = question.lower()
    score = sum(weight for pattern, weight in SIGNALS.items() if re.search(pattern, text))
    return score + (len(text.split()) > 18)
