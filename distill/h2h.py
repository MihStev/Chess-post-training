#!/usr/bin/env python3
"""Head-to-head: each model vs the base model, with the tournament's rules (chess_hw.match).

    python -m distill.h2h                                  # all models under work/
    python -m distill.h2h --models work/best work/night/dagger_round2 --n 250 --workers 12

Elo is estimated against the base model (rated 1000): Elo = 1000 + 400*log10(s / (1 - s)).
The course tournament rates every submission against all others, so this is only an estimate.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chess_hw.match import _pair_task, run_tasks, score_for, select_openings  # noqa: E402


def default_models():
    w = ROOT / "work"
    cands = [w / "a0/model", w / "a1/round0", w / "a1/round1", w / "best"]
    cands += sorted((w / "night").glob("sweep_*")) + sorted((w / "night").glob("dagger_round*"))
    cands += sorted((w / "ppo").glob("*")) if (w / "ppo").exists() else []
    return [c for c in cands if (c / "model.safetensors").exists()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--base", default=str(ROOT / "base_model"))
    ap.add_argument("--seed", type=int, default=7, help="selects the openings")
    ap.add_argument("--n", type=int, default=250, help="openings (each played with both colours)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "work/h2h.json"))
    a = ap.parse_args()
    models = [Path(m) for m in a.models] if a.models else default_models()
    oids = select_openings(a.seed, a.n)
    out = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    for path in models:
        name = str(path.relative_to(ROOT)) if path.is_absolute() else str(path)
        t = time.time()
        tasks = [(name, "base", oid, aw) for oid in oids for aw in (True, False)]
        recs = run_tasks(_pair_task, tasks, {name: str(path), "base": a.base}, a.workers, progress=False)
        w = d = l = 0
        for r in recs:
            s = score_for(r["result"], chess.WHITE if r["meta"]["a_white"] else chess.BLACK)
            w += s == 1.0
            d += s == 0.5
            l += s == 0.0
        n = w + d + l
        s = (w + 0.5 * d) / n
        elo = 1000 + 400 * math.log10(max(s, 1e-3) / max(1 - s, 1e-3))
        out[name] = dict(W=w, D=d, L=l, score=s, elo=elo, se=math.sqrt(s * (1 - s) / n), seed=a.seed, n=a.n)
        print(f"{name:32s} W{w:4d} D{d:4d} L{l:4d} score {s:.3f}  Elo {elo:.0f}  ({time.time() - t:.0f}s)", flush=True)
        Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
