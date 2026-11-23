#!/usr/bin/env python3
"""Part B estimate: round-robin league between candidate models, Elo anchored at base = 1000.

    python scripts/league.py --models work/best work/night/dagger_round2 --n 100 --workers 14

The base model is always included. Every pair plays n openings x 2 colours with the
tournament rules (chess_hw.match._pair_task). Pair results are cached in work/league.json,
so adding a model only plays its new pairs. Ratings: Bradley-Terry maximum likelihood
(draw = half point), fitted with the MM algorithm, then shifted so that base = 1000.
Also prints how games end: a high threefold-repetition rate means draws that a
less deterministic or more ambitious policy could convert.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import chess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chess_hw.match import _pair_task, run_tasks, score_for, select_openings  # noqa: E402
from grading import points_b  # noqa: E402

BASE = "base_model"


def model_name(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def pair_key(a: str, b: str, seed: int, n: int) -> str:
    return f"{a}|{b}|{seed}|{n}"


def play_pairs(pairs: List[Tuple[str, str]], paths: Dict[str, str], seed: int, n: int, workers: int) -> Dict[str, dict]:
    oids = select_openings(seed, n)
    tasks = [(a, b, oid, aw) for a, b in pairs for oid in oids for aw in (True, False)]
    recs = run_tasks(_pair_task, tasks, paths, workers, progress=True)
    res = {pair_key(a, b, seed, n): {"a": a, "b": b, "score_a": 0.0, "W": 0, "D": 0, "L": 0, "terminations": Counter()}
           for a, b in pairs}
    for (a, b, _, aw), r in zip(tasks, recs):
        e = res[pair_key(a, b, seed, n)]
        s = score_for(r["result"], chess.WHITE if aw else chess.BLACK)
        e["score_a"] += s
        e["W"] += s == 1.0
        e["D"] += s == 0.5
        e["L"] += s == 0.0
        e["terminations"][r["termination"]] += 1
    for e in res.values():
        e["terminations"] = dict(e["terminations"])
    return res


def fit_elo(names: List[str], results: List[dict], iters: int = 2000) -> Dict[str, float]:
    idx = {m: i for i, m in enumerate(names)}
    k = len(names)
    games = [[0.0] * k for _ in range(k)]
    wins = [0.0] * k
    for e in results:
        i, j = idx[e["a"]], idx[e["b"]]
        n = e["W"] + e["D"] + e["L"]
        games[i][j] += n + 1  # +1 virtual draw per pair keeps the MLE finite
        games[j][i] += n + 1
        wins[i] += e["score_a"] + 0.5
        wins[j] += n - e["score_a"] + 0.5
    g = [1.0] * k
    for _ in range(iters):
        new = []
        for i in range(k):
            den = sum(games[i][j] / (g[i] + g[j]) for j in range(k) if j != i and games[i][j])
            new.append(wins[i] / den if den else g[i])
        g = new
    ref = g[idx[BASE]]
    return {m: 1000 + 400 * math.log10(g[idx[m]] / ref) for m in names}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--base", default=str(ROOT / "base_model"))
    ap.add_argument("--seed", type=int, default=7, help="selects the openings")
    ap.add_argument("--n", type=int, default=100, help="openings per pair (each played with both colours)")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--cache", default=str(ROOT / "work/league.json"))
    a = ap.parse_args()

    paths = {BASE: a.base}
    for m in a.models:
        name = model_name(Path(m))
        if name != BASE:
            paths[name] = str(Path(m))
    names = list(paths)

    cache = json.loads(Path(a.cache).read_text()) if Path(a.cache).exists() else {}
    pairs = list(itertools.combinations(names, 2))
    todo = [(x, y) for x, y in pairs
            if pair_key(x, y, a.seed, a.n) not in cache and pair_key(y, x, a.seed, a.n) not in cache]
    if todo:
        t0 = time.time()
        print(f"playing {len(todo)} new pairs x {2 * a.n} games")
        cache.update(play_pairs(todo, paths, a.seed, a.n, a.workers))
        Path(a.cache).parent.mkdir(parents=True, exist_ok=True)
        Path(a.cache).write_text(json.dumps(cache, indent=2))
        print(f"done in {(time.time() - t0) / 60:.1f} min")

    results = [cache[pair_key(x, y, a.seed, a.n)] if pair_key(x, y, a.seed, a.n) in cache
               else cache[pair_key(y, x, a.seed, a.n)] for x, y in pairs]
    elo = fit_elo(names, results)
    cache_path = Path(a.cache)
    cache_path.with_name(f"{cache_path.stem}_ratings.json").write_text(json.dumps({"seed": a.seed, "n": a.n, "elo": elo}, indent=2))

    term = Counter()
    for e in results:
        term.update(e["terminations"])
    tot = sum(term.values())

    games_per_model = 2 * a.n * (len(names) - 1)
    se = 400 / math.log(10) / math.sqrt(0.25 * games_per_model)
    print(f"\nLeague: {len(names)} models, seed {a.seed}, {games_per_model} games per model (Elo SE <~{se:.0f})")
    print(f"{'model':40s} {'Elo':>6} {'B':>5}")
    for m in sorted(names, key=lambda m: -elo[m]):
        print(f"{m:40s} {elo[m]:6.0f} {points_b(elo[m]):5.2f}")
    print("\npairwise (score of row model):")
    for e in results:
        n = e["W"] + e["D"] + e["L"]
        print(f"  {e['a']:32s} vs {e['b']:32s} W{e['W']:4d} D{e['D']:4d} L{e['L']:4d}  {e['score_a'] / n:.3f}")
    print("\nterminations: " + ", ".join(f"{k} {100 * v / tot:.1f}%" for k, v in term.most_common()))


if __name__ == "__main__":
    main()
