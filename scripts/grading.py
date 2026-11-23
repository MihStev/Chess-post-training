"""Grading formulas reconstructed from the instructor's preliminary table (2026-11-19).

Every row of that table is reproduced by:
    P = (S1 + S2 + S3) / 3                       engine score, level 0 is NOT counted
    A = 0.5 * clip((P - P_BASE) / (0.8 * (P_REF - P_BASE)), 0, 1)
    B = 0.5 * clip((Elo - ELO_FLOOR) / ELO_SPAN, 0, 1)
    grade = A + B
The constants may be re-tuned by the instructor after the final tournament.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping

P_BASE = 0.088
P_REF = 0.184
ELO_FLOOR = 900.0
ELO_SPAN = 140.0
SCORED_LEVELS = ("1", "2", "3")


def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def p_from_levels(per_level: Mapping[str, float]) -> float:
    return sum(per_level[k] for k in SCORED_LEVELS) / len(SCORED_LEVELS)


def points_a(p: float) -> float:
    return 0.5 * clip01((p - P_BASE) / (0.8 * (P_REF - P_BASE)))


def points_b(elo: float) -> float:
    return 0.5 * clip01((elo - ELO_FLOOR) / ELO_SPAN)


def p_full_marks() -> float:
    return P_BASE + 0.8 * (P_REF - P_BASE)


def elo_full_marks() -> float:
    return ELO_FLOOR + ELO_SPAN


def elo_from_score(s: float, anchor: float = 1000.0) -> float:
    s = min(max(s, 1e-3), 1 - 1e-3)
    return anchor + 400 * math.log10(s / (1 - s))


def score_se(scores: Iterable[float]) -> float:
    xs = list(scores)
    n = len(xs)
    if n < 2:
        return float("nan")
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)


def grade(p: float, elo: float) -> Dict[str, float]:
    a, b = points_a(p), points_b(elo)
    return {"P": p, "A": a, "Elo": elo, "B": b, "grade": a + b}
