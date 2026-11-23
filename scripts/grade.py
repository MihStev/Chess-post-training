#!/usr/bin/env python3
"""Estimated grade per model: P from work/eval_multi.json, Elo from work/league_ratings.json.

    python scripts/grade.py                      # every model present in both files
    python scripts/grade.py --p 0.17 --elo 1010  # what-if
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from grading import elo_full_marks, grade, p_full_marks  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default=str(ROOT / "work/eval_multi.json"))
    ap.add_argument("--league", default=str(ROOT / "work/league_ratings.json"))
    ap.add_argument("--p", type=float, default=None)
    ap.add_argument("--elo", type=float, default=None)
    a = ap.parse_args()

    print(f"full marks: P >= {p_full_marks():.3f} (A = 0.5), Elo >= {elo_full_marks():.0f} (B = 0.5)")
    if a.p is not None or a.elo is not None:
        g = grade(a.p or 0.0, a.elo or 0.0)
        print(" ".join(f"{k} {v:.3f}" for k, v in g.items()))
        return

    ev = json.loads(Path(a.eval).read_text()) if Path(a.eval).exists() else {}
    lg = json.loads(Path(a.league).read_text())["elo"] if Path(a.league).exists() else {}
    names = sorted(set(ev) | set(lg))
    rows = []
    for m in names:
        p = ev.get(m, {}).get("P")
        elo = lg.get(m)
        g = grade(p if p is not None else 0.0, elo if elo is not None else 0.0)
        rows.append((m, p, elo, g))
    rows.sort(key=lambda r: -r[3]["grade"])
    print(f"{'model':40s} {'P':>6} {'A':>5} {'Elo':>6} {'B':>5} {'grade':>6}")
    for m, p, elo, g in rows:
        ps = f"{p:6.3f}" if p is not None else "     -"
        es = f"{elo:6.0f}" if elo is not None else "     -"
        print(f"{m:40s} {ps} {g['A']:5.2f} {es} {g['B']:5.2f} {g['grade']:6.2f}")
    print("(missing P or Elo counts as 0 points for that part)")


if __name__ == "__main__":
    main()
