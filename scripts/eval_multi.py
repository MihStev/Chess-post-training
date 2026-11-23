#!/usr/bin/env python3
"""Part A estimate: engine evaluation over several seeds, official rules (chess_hw.match).

    python scripts/eval_multi.py --models work/best base_model --seeds 100 101 102 --n_openings 50 --workers 14

All games (models x seeds x levels x openings x colours) run in ONE process pool.
Reports per-level scores, P = mean(L1, L2, L3) with its standard error, and points A.
Results are merged into work/eval_multi.json (key = model path).
Seeds 0 and 1 were used for model selection in phase A: use >= 100 for held-out numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chess_hw.match import _engine_task, run_tasks, score_for, select_openings, summarize_vs_engine  # noqa: E402
from grading import SCORED_LEVELS, p_from_levels, points_a, score_se  # noqa: E402


def model_name(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--n_openings", type=int, default=50)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", default=str(ROOT / "work/eval_multi.json"))
    a = ap.parse_args()

    paths = {model_name(Path(m)): str(Path(m)) for m in a.models}
    tasks = [(name, lvl, seed, oid, color)
             for name in paths for seed in a.seeds for oid in select_openings(seed, a.n_openings)
             for lvl in a.levels for color in ("white", "black")]
    t0 = time.time()
    recs = run_tasks(_engine_task, tasks, paths, a.workers, progress=True)
    minutes = (time.time() - t0) / 60

    by_model = defaultdict(list)
    for task, rec in zip(tasks, recs):
        by_model[task[0]].append(rec)

    out = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    print(f"\n{len(tasks)} games in {minutes:.1f} min | seeds {a.seeds} | {a.n_openings} openings x 2 colours")
    print(f"{'model':40s} " + " ".join(f"L{l:<5d}" for l in a.levels) + "   P      +-SE    A     rand%")
    for name, rs in by_model.items():
        summ = summarize_vs_engine(rs)
        per = {k: v["score"] for k, v in summ["per_level"].items()}
        entry = {"per_level": per, "seeds": a.seeds, "n_openings": a.n_openings,
                 "random_move_rate": summ["random_move_rate"], "legal_first_try": summ["legal_first_try"]}
        if all(k in per for k in SCORED_LEVELS):
            game_p = defaultdict(list)
            for r in rs:
                color = chess.WHITE if r["meta"]["model_color"] == "white" else chess.BLACK
                if str(r["meta"]["level"]) in SCORED_LEVELS:
                    game_p[(r["meta"]["seed"], r["opening_id"], r["meta"]["model_color"])].append(
                        score_for(r["result"], color))
            p = p_from_levels(per)
            entry.update({"P": p, "P_se": score_se(sum(v) / len(v) for v in game_p.values()), "A": points_a(p)})
        out[name] = entry
        cols = " ".join(f"{per.get(str(l), float('nan')):.3f}" for l in a.levels)
        tail = f"  {entry['P']:.3f}  {entry['P_se']:.3f}  {entry['A']:.2f}" if "P" in entry else ""
        print(f"{name:40s} {cols}{tail}  {100 * summ['random_move_rate']:.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
