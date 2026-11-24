#!/usr/bin/env python3
"""Targeted anti-repetition fine-tune (B + C). Run from the repository root:

    python -m rl.antirep gen   --policy work/submission/rl_critic2_iter0055 --out work/antirep/r1 --n_open 300
    python -m rl.antirep train --data work/antirep/r1 --init work/submission/rl_critic2_iter0055 --out work/antirep/m1

gen:   official greedy games vs a pool of models and engine levels 1-3, branching at our repetitions while
       ahead (rl/branch.py). Openings used by our league (seed 7) and eval (seeds 0, 100-102) are excluded.
train: cross-entropy on the won-branch moves + KL(ref || policy) on every other position of ours in the
       generated games and on Lichess replay games, so the policy only changes where a label says so.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import List

import chess
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chess_hw import load_model, save_model  # noqa: E402
from chess_hw.match import load_openings, select_openings  # noqa: E402
from chess_hw.tokenizer import ChessTokenizer  # noqa: E402

from rl import branch  # noqa: E402

TOK = ChessTokenizer()
SUBMITTED = "work/submission/rl_critic2_iter0055"
TRAIN_OPPONENTS = [
    "1", "2", "3", "self", "base_model", "work/night/dagger_round3", "work/best", "work/night/sweep_lr1e-3_tau25",
    "work/rl/ppo_base_kl30_T05/iter_0075", "work/rl/ppo_base_kl05/iter_0065",
    "work/rl/elo_cdraw10_from55/iter_0060", "work/rl/ppo_critic2_from75/iter_0030",
]
OPENING_PLIES = 8


def reserved_openings() -> set:
    s = set(select_openings(7, 100)) | set(select_openings(0, 20))
    for seed in (100, 101, 102):
        s |= set(select_openings(seed, 50))
    return s


def cmd_gen(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    free = sorted(set(range(len(load_openings()))) - reserved_openings())
    oids = random.Random(f"antirep-{a.seed}").sample(free, a.n_open)
    tasks = [{"policy": a.policy, "opponent": a.policy if o == "self" else o, "oid": oid, "our_white": w,
              "phi_min": a.phi_min, "topk": a.topk}
             for o in a.opponents for oid in oids for w in (True, False)]
    random.Random(0).shuffle(tasks)
    t0, done = time.time(), [0]

    def tick(i, rec):
        done[0] += 1
        if done[0] % 500 == 0:
            print(f"  {done[0]}/{len(tasks)} games, {(time.time() - t0) / 60:.1f} min", flush=True)

    recs = branch.run(tasks, a.workers, a.nodes, on_result=tick)
    with open(out / "data.pkl", "wb") as f:
        pickle.dump(recs, f)
    summary = summarize(recs)
    (out / "summary.json").write_text(json.dumps({"args": vars(a), "by_opponent": summary}, indent=2))
    print(f"{len(recs)} games in {(time.time() - t0) / 60:.1f} min -> {out}")
    print_summary(summary)


def summarize(recs: List[dict]) -> dict:
    by = defaultdict(lambda: {"games": 0, "score": 0.0, "wins": 0, "points": 0, "branches": 0, "won": 0, "labels": 0})
    for r in recs:
        for k in (r["opponent"], "ALL"):
            e = by[k]
            e["games"] += 1
            e["score"] += r["score"]
            e["wins"] += r["score"] == 1.0
            e["points"] += r["points"] > 0
            e["branches"] += r["branches"]
            e["labels"] += len(r["labels"])
            e["won"] += bool(r["labels"])
    for e in by.values():
        e["score"] /= e["games"]
    return dict(by)


def print_summary(by: dict):
    print(f"{'opponent':42s} {'games':>6} {'score':>6} {'wins':>5} {'loopy':>6} {'replays':>7} {'won':>5} {'labels':>6}")
    for k, e in by.items():
        print(f"{k:42s} {e['games']:6d} {e['score']:6.3f} {e['wins']:5d} {e['points']:6d} {e['branches']:7d} {e['won']:5d} {e['labels']:6d}")


def load_games(dirs: List[str]) -> List[dict]:
    recs = []
    for d in dirs:
        with open(Path(d) / "data.pkl", "rb") as f:
            recs.extend(pickle.load(f))
    return recs


def pad(seqs: List[np.ndarray], device: str) -> torch.Tensor:
    x = np.zeros((len(seqs), max(len(s) for s in seqs)), dtype=np.int64)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = s
    return torch.from_numpy(x).to(device)


def build(recs: List[dict]):
    """Labels: (prefix ids, last index, target id) from won replays. Anchors: (ids[:-1], our ply indices),
    cut at the first deviation so no anchor position contradicts a label."""
    labels, anchors = {}, []
    for r in recs:
        ids = np.array(TOK.encode(r["moves"]), dtype=np.int64)
        stop = len(r["moves"])
        if r["labels"]:
            won = r["moves_won"]
            for d in r["labels"]:
                t = d["ply"]
                labels[tuple(won[:t])] = (np.array(TOK.encode(won[:t]), dtype=np.int64), t, TOK.token_to_id[d["move"]])
            stop = r["labels"][0]["ply"]
        par = 0 if r["our_white"] else 1
        plies = np.array([t for t in range(OPENING_PLIES, stop) if t % 2 == par], dtype=np.int64)
        if len(plies):
            anchors.append((ids[:-1], plies))
    return list(labels.values()), anchors


def kl_ref(policy, ref, batch, device):
    """Mean KL(ref || policy) over the given positions and argmax agreement."""
    x = pad([b[0] for b in batch], device)
    rows = torch.cat([torch.full((len(b[1]),), i) for i, b in enumerate(batch)]).to(device)
    cols = torch.from_numpy(np.concatenate([b[1] for b in batch])).to(device)
    lp = policy(x)[rows, cols].log_softmax(-1)
    with torch.no_grad():
        lq = ref(x)[rows, cols].log_softmax(-1)
    kl = (lq.exp() * (lq - lp)).sum(-1).mean()
    return kl, (lp.argmax(-1) == lq.argmax(-1)).float().mean().item()


def label_loss(policy, batch, device):
    x = pad([b[0] for b in batch], device)
    idx = torch.tensor([b[1] for b in batch], device=device)
    y = torch.tensor([b[2] for b in batch], device=device)
    logits = policy(x)[torch.arange(len(batch), device=device), idx]
    return F.cross_entropy(logits, y), (logits.argmax(-1) == y).float().mean().item()


@torch.no_grad()
def evaluate(policy, ref, labels, hold, replay, device) -> dict:
    policy.eval()
    acc = [label_loss(policy, labels[s:s + 64], device)[1] * len(labels[s:s + 64]) for s in range(0, len(labels), 64)]
    agree = [kl_ref(policy, ref, hold[s:s + 32], device) for s in range(0, len(hold), 32)]
    from rl.cli import drift

    d = drift(policy, ref, replay, device)
    policy.train()
    return {"label_acc": sum(acc) / max(len(labels), 1), "hold_kl": float(np.mean([a[0].item() for a in agree])),
            "hold_top1": float(np.mean([a[1] for a in agree])), **d}


def cmd_train(a):
    from distill.data import load_dir

    torch.manual_seed(0)
    rng = random.Random(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels, anchors = build(load_games(a.data))
    rng.shuffle(anchors)
    n_hold = min(300, len(anchors) // 5)
    hold, anchors = anchors[:n_hold], anchors[n_hold:]
    lichess = load_dir(ROOT / "work/a0/lichess")
    drift_recs = lichess[-300:]
    lichess = [(np.asarray(r["ids"][:-1], dtype=np.int64), np.arange(len(r["ids"]) - 1)) for r in lichess[:-300]]
    print(f"{len(labels)} labels, {len(anchors)} anchor games (+{len(hold)} held out), {len(lichess)} Lichess games")

    policy, ref = load_model(a.init, device=device), load_model(a.ref or a.init, device=device)
    ref.eval()
    policy.train()
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=0.0)
    log = [{"step": 0, **evaluate(policy, ref, labels, hold, drift_recs, device)}]
    print(log[-1], flush=True)
    for step in range(1, a.steps + 1):
        ce, _ = label_loss(policy, rng.choices(labels, k=a.bs_label), device)
        kl_g, _ = kl_ref(policy, ref, rng.sample(anchors, min(a.bs_anchor, len(anchors))), device)
        kl_l, _ = kl_ref(policy, ref, rng.sample(lichess, a.bs_replay), device)
        loss = ce + a.beta * (kl_g + kl_l)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            log.append({"step": step, "ce": ce.item(), "kl_games": kl_g.item(), "kl_lichess": kl_l.item(),
                        **evaluate(policy, ref, labels, hold, drift_recs, device)})
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in log[-1].items()}, flush=True)
    path = save_model(policy.cpu().float(), a.out)
    Path(a.out, "train_log.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=2))
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--policy", default=SUBMITTED)
    g.add_argument("--out", required=True)
    g.add_argument("--opponents", nargs="+", default=TRAIN_OPPONENTS)
    g.add_argument("--n_open", type=int, default=300)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--phi_min", type=float, default=0.35, help="Phi >= 0.35 is about +130 cp")
    g.add_argument("--topk", type=int, default=3)
    g.add_argument("--nodes", type=int, default=2000)
    g.add_argument("--workers", type=int, default=14)
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--init", default=SUBMITTED)
    t.add_argument("--ref", default=None, help="KL anchor (default: --init)")
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=400)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--beta", type=float, default=1.0)
    t.add_argument("--bs_label", type=int, default=32)
    t.add_argument("--bs_anchor", type=int, default=32)
    t.add_argument("--bs_replay", type=int, default=16)
    t.add_argument("--eval_every", type=int, default=50)
    a = ap.parse_args()
    {"gen": cmd_gen, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
