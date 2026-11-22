#!/usr/bin/env python3
"""Phase A: Stockfish distillation (offline on Lichess, then on-policy DAgger rounds).

Run from the repository root:
    python -m distill.pipeline label   --n_games 20000 --workers 10 --nodes 10000      # A0 data
    python -m distill.pipeline train   --data work/a0/lichess --out work/a0/model         # A0 training
    python -m distill.pipeline dagger  --init work/a0/model --rounds 4 --games 3000      # A1
    python evaluate.py --model work/a1/round3 --levels 0 1 2 3 --n_openings 50 --seed 1

Everything is written under work/ and can be resumed. Stockfish: $STOCKFISH or tools/.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chess_hw import load_model, save_model  # noqa: E402

from distill.data import load_dir, n_positions  # noqa: E402
from distill.train import train  # noqa: E402
from distill.workers import collect_onpolicy, label_lichess  # noqa: E402


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def limit_threads():
    """In a container, torch sees the host's cores; use the cgroup CPU limit instead."""
    try:
        q, p = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if q != "max":
            n = max(1, int(q) // int(p))
            torch.set_num_threads(n)
            print(f"torch threads limited to {n} (cgroup)")
    except (OSError, ValueError):
        pass


def split(recs, val_frac=0.02, seed=0):
    recs = list(recs)
    random.Random(seed).shuffle(recs)
    nv = max(1, int(len(recs) * val_frac)) if len(recs) > 50 else 0
    return recs[nv:], recs[:nv]


def quick_eval(model_dir, n_openings, workers, seed=1, levels=(0, 1, 2, 3)):
    from chess_hw.match import evaluate_vs_engine

    s = evaluate_vs_engine(str(model_dir), levels, n_openings, seed, workers, progress=False)
    per = " ".join(f"L{k}={v['score']:.3f}" for k, v in s["per_level"].items())
    print(f"  EVAL {model_dir} seed={seed} n={n_openings}: mean {s['mean_score']:.3f} | {per} | "
          f"legal1 {s['legal_first_try']:.3f} random {s['random_move_rate']:.4f}", flush=True)
    return s


def cmd_label(a):
    t = time.time()
    n = label_lichess(a.parquet, a.start, a.n_games, a.out, a.workers, a.nodes, a.multipv)
    print(f"done: {n} new positions in {(time.time() - t) / 60:.1f} min -> {a.out}")


def cmd_train(a):
    recs = []
    for d in a.data:
        r = load_dir(d)
        print(f"loaded {len(r)} games / {n_positions(r)} positions from {d}")
        recs += r
    tr, va = split(recs)
    dev = device()
    torch.manual_seed(a.seed)
    model = load_model(a.init, device=dev)
    print(f"training on {dev}: {len(tr)} games, val {len(va)}")
    train(model, tr, dev, epochs=a.epochs, bs=a.bs, lr=a.lr, tau=a.tau, lam_legal=a.lam_legal,
          val=va, seed=a.seed, max_steps=a.max_steps)
    p = save_model(model.cpu(), a.out)
    print("saved", p)
    if a.eval_openings:
        quick_eval(a.out, a.eval_openings, a.workers)


def cmd_dagger(a):
    out = Path(a.out)
    dev = device()
    replay = []
    for d in a.replay:
        replay += load_dir(d)
    print(f"replay pool: {len(replay)} games")
    cur = Path(a.init)
    model = load_model(cur, device=dev)
    log = []
    for r in range(a.start_round, a.rounds):
        rd = out / f"data_round{r}"
        if not any(rd.glob("part_*.pkl")):
            t = time.time()
            n = collect_onpolicy(str(cur), a.games, str(rd), a.workers, a.nodes, seed=1000 + r, eps=a.eps)
            print(f"round {r}: collected {n} positions in {(time.time() - t) / 60:.1f} min", flush=True)
        onp = []
        for rr in range(r + 1):  # DAgger: aggregate all rounds
            onp += load_dir(out / f"data_round{rr}")
        rng = random.Random(r)
        rep = rng.sample(replay, min(len(replay), int(a.replay_ratio * len(onp)))) if replay else []
        tr, va = split(onp + rep, seed=r)
        print(f"round {r}: training on {len(tr)} games ({len(onp)} on-policy + {len(rep)} replay)", flush=True)
        t = time.time()
        train(model, tr, dev, epochs=a.epochs, bs=a.bs, lr=a.lr, tau=a.tau, lam_legal=a.lam_legal,
              val=va, seed=r, warmup=50)
        cur = save_model(model.cpu(), out / f"round{r}").parent
        model.to(dev)
        print(f"round {r}: trained in {(time.time() - t) / 60:.1f} min -> {cur}", flush=True)
        if a.eval_openings:
            s = quick_eval(cur, a.eval_openings, a.workers)
            log.append({"round": r, "mean": s["mean_score"], "per_level": s["per_level"]})
            (out / "log.json").write_text(json.dumps(log, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("label")
    p.add_argument("--parquet", default=str(ROOT / "work/data/train-00001.parquet"))
    p.add_argument("--start", type=int, default=940000, help="first Lichess row (base model saw rows < 940000)")
    p.add_argument("--n_games", type=int, default=20000)
    p.add_argument("--out", default=str(ROOT / "work/a0/lichess"))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--nodes", type=int, default=10000)
    p.add_argument("--multipv", type=int, default=5)
    p.set_defaults(fn=cmd_label)

    def train_args(p):
        p.add_argument("--epochs", type=int, default=3)
        p.add_argument("--bs", type=int, default=64)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--tau", type=float, default=75.0)
        p.add_argument("--lam_legal", type=float, default=0.5)
        p.add_argument("--workers", type=int, default=10)
        p.add_argument("--eval_openings", type=int, default=20, help="quick eval after training (0 = skip)")

    p = sub.add_parser("train")
    p.add_argument("--data", nargs="+", default=[str(ROOT / "work/a0/lichess")])
    p.add_argument("--init", default=str(ROOT / "base_model"))
    p.add_argument("--out", default=str(ROOT / "work/a0/model"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=None)
    train_args(p)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("dagger")
    p.add_argument("--init", default=str(ROOT / "work/a0/model"))
    p.add_argument("--out", default=str(ROOT / "work/a1"))
    p.add_argument("--replay", nargs="*", default=[str(ROOT / "work/a0/lichess")])
    p.add_argument("--replay_ratio", type=float, default=0.5, help="replay games per on-policy game")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--start_round", type=int, default=0)
    p.add_argument("--games", type=int, default=3000)
    p.add_argument("--nodes", type=int, default=10000)
    p.add_argument("--eps", type=float, default=0.0, help="random-move exploration while collecting")
    train_args(p)
    p.set_defaults(fn=cmd_dagger, epochs=2)

    a = ap.parse_args()
    limit_threads()
    a.fn(a)


if __name__ == "__main__":
    main()
