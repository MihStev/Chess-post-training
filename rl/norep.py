#!/usr/bin/env python3
"""Anti-repetition v2: masked self-distillation + a repetition head. Run from the repository root:

    python -m rl.norep annotate --data work/antirep/r1 --out work/norep/a1
    python -m rl.norep train --ann work/norep/a1 --hold work/norep/ah --out work/norep/m1

Diagnosis of v1 (rl/antirep.py): at held-out deviation points the fine-tuned model still played a move that
repeats in 63% of cases, so the failure is mostly *detecting* repetition, not choosing the alternative.

annotate: for every position of ours in the given games (official greedy games and won replays), the
          danger of each legal move (rl.branch.Improved.danger: 2 = revisits / stalemates / lets the
          opponent claim, 1 = some reply revisits) and, where any move is dangerous, Stockfish Phi.
train:    target q = the reference (submitted) policy's distribution; where Phi >= phi_min, moves more
          dangerous than the safest legal move are removed from q and q is renormalised. Loss KL(q || pi)
          on all our positions (weight w_rep on the masked ones) and on Lichess games, an unlikelihood term
          -log(1 - pi(dropped moves)) on the masked positions, plus a training-only
          RepHead that predicts from the hidden state which legal moves have danger 2 (BCE with pos_weight,
          since only ~2% of legal moves are). The argmax of the
          masked q is exactly the rule that converts a third of loopy games in rl/branch.py (rank 0).
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import List

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chess_hw import load_model, save_model  # noqa: E402
from chess_hw.tokenizer import ChessTokenizer  # noqa: E402

from rl import branch  # noqa: E402
from rl.board import phi_from_cp  # noqa: E402

TOK = ChessTokenizer()
V = TOK.vocab_size
SUBMITTED = "work/submission/rl_critic2_iter0055"
OPENING_PLIES = 8


def game_lines(dirs: List[str]) -> List[dict]:
    """Official games plus the won replays from rl.antirep gen outputs."""
    out = []
    for d in dirs:
        with open(Path(d) / "data.pkl", "rb") as f:
            for r in pickle.load(f):
                g = {"our_white": r["our_white"], "opponent": r["opponent"]}
                out.append({**g, "moves": r["moves"]})
                if r.get("moves_won"):
                    out.append({**g, "moves": r["moves_won"]})
    return out


def annotate_game(g: dict) -> dict:
    b = chess.Board()
    imp = branch.Improved(None, b, 0.0, 0)
    our = chess.WHITE if g["our_white"] else chess.BLACK
    ann = []
    for t, u in enumerate(g["moves"]):
        if b.turn == our and t >= OPENING_PLIES:
            moves = list(b.legal_moves)
            danger = np.array([imp.danger(b, m) for m in moves], dtype=np.int8)
            if danger.any():
                ann.append({"ply": t, "legal": np.array([TOK.token_to_id[b.uci(m)] for m in moves], dtype=np.int16),
                            "danger": danger, "phi": phi_from_cp(branch._W["eval"].cp(b))})
        b.push_uci(u)
        imp.seen[branch._key(b)] += 1
    return {**g, "ann": ann}


def cmd_annotate(a):
    games = game_lines(a.data)
    t0 = time.time()
    with get_context("spawn").Pool(a.workers, initializer=branch._init, initargs=(a.nodes,)) as pool:
        out = pool.map(annotate_game, games, chunksize=8)
        pool.terminate()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(Path(a.out) / "ann.pkl", "wb") as f:
        pickle.dump(out, f)
    n = sum(len(g["ann"]) for g in out)
    ahead = sum(p["phi"] >= a.phi_min for g in out for p in g["ann"])
    print(f"{len(out)} games, {n} positions with a dangerous move, {ahead} of them at Phi >= {a.phi_min} "
          f"({(time.time() - t0) / 60:.1f} min) -> {a.out}")


class RepHead(nn.Module):
    """Training only: logit that a move (vocabulary id) revisits a position / allows a draw claim."""

    def __init__(self, n_embd: int = 128):
        super().__init__()
        self.proj = nn.Linear(n_embd, V)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h)


def load_ann(d: str) -> List[dict]:
    with open(Path(d) / "ann.pkl", "rb") as f:
        return pickle.load(f)


def prep(games: List[dict], phi_min: float, drop_level: int = 1) -> List[dict]:
    """Per game: ids, our plies, and per annotated ply the dropped and danger-2 vocabulary ids."""
    out = []
    for g in games:
        par = 0 if g["our_white"] else 1
        plies = [t for t in range(OPENING_PLIES, len(g["moves"])) if t % 2 == par]
        if not plies:
            continue
        ann = {}
        for p in g["ann"]:
            d = p["danger"]
            sel = (d > d.min()) & (d >= drop_level)
            drop = p["legal"][sel].astype(np.int64) if p["phi"] >= phi_min else np.zeros(0, np.int64)
            ann[p["ply"]] = (drop, p["legal"].astype(np.int64), (d == 2).astype(np.float32), p["phi"] >= phi_min)
        out.append({"ids": np.array(TOK.encode(g["moves"]), dtype=np.int64)[:-1], "plies": np.array(plies), "ann": ann,
                    "engine": g["opponent"].isdigit()})
    return out


def batch_tensors(batch: List[dict], device: str):
    x = np.zeros((len(batch), max(len(b["ids"]) for b in batch)), dtype=np.int64)
    rows, cols, masked, drop_r, drop_c, rep_r, rep_c, rep_y = [], [], [], [], [], [], [], []
    for i, b in enumerate(batch):
        x[i, :len(b["ids"])] = b["ids"]
        for t in b["plies"]:
            k = len(rows)
            rows.append(i)
            cols.append(t)
            a = b["ann"].get(int(t))
            masked.append(a is not None and len(a[0]) > 0)
            if a is None:
                continue
            drop_r += [k] * len(a[0])
            drop_c += a[0].tolist()
            rep_r += [k] * len(a[1])
            rep_c += a[1].tolist()
            rep_y += a[2].tolist()
    f = lambda v, dt=torch.long: torch.tensor(v, dtype=dt, device=device)  # noqa: E731
    return (torch.from_numpy(x).to(device), f(rows), f(cols), f(masked, torch.bool), f(drop_r), f(drop_c),
            f(rep_r), f(rep_c), f(rep_y, torch.float))


def losses(policy, ref, head, batch, device, pos_weight: float = 1.0):
    """Per position KL(q || pi) and unlikelihood -log(1 - pi(dropped)); RepHead BCE over annotated legal moves."""
    x, rows, cols, masked, drop_r, drop_c, rep_r, rep_c, rep_y = batch_tensors(batch, device)
    h = policy.hidden_states(x)[rows, cols]
    lp = F.linear(h, policy.wte.weight).log_softmax(-1)
    with torch.no_grad():
        q = ref(x)[rows, cols].softmax(-1)
        q[drop_r, drop_c] = 0.0
        q = q / q.sum(-1, keepdim=True)
    kl = (q * (q.clamp_min(1e-12).log() - lp)).sum(-1)
    p_drop = lp.new_zeros(len(kl)).index_add(0, drop_r, lp[drop_r, drop_c].exp())
    ul = -torch.log1p(-p_drop.clamp(max=1 - 1e-6))
    pw = torch.tensor(pos_weight, device=device)
    rep = (F.binary_cross_entropy_with_logits(head(h)[rep_r, rep_c], rep_y, pos_weight=pw)
           if len(rep_y) else lp.new_zeros(()))
    return kl, masked, rep, lp, q, ul


def lichess_kl(policy, ref, recs, device):
    x = torch.zeros((len(recs), max(len(r) for r in recs)), dtype=torch.long, device=device)
    valid = torch.zeros_like(x, dtype=torch.bool)
    for i, r in enumerate(recs):
        x[i, :len(r)] = torch.from_numpy(r)
        valid[i, :len(r)] = True
    lp = policy(x)[valid].log_softmax(-1)
    with torch.no_grad():
        lq = ref(x)[valid].log_softmax(-1)
    return (lq.exp() * (lq - lp)).sum(-1).mean()


@torch.no_grad()
def evaluate(policy, ref, head, hold, device) -> dict:
    """safe_rate: at masked positions, share where the policy's top legal move is not dropped (= safest).
    ref_safe_rate is the same for the reference. top1_plain: argmax agreement with ref elsewhere."""
    policy.eval()
    safe = ref_safe = n_m = same = n_p = tp = fp = fn = 0.0
    for s in range(0, len(hold), 32):
        batch = hold[s:s + 32]
        x, rows, cols, masked, drop_r, drop_c, rep_r, rep_c, rep_y = batch_tensors(batch, device)
        _, _, _, lp, q, _ = losses(policy, ref, head, batch, device)
        lr = ref(x)[rows, cols]
        legal = torch.zeros_like(lp, dtype=torch.bool)
        legal[rep_r, rep_c] = True
        dropped = torch.zeros_like(legal)
        dropped[drop_r, drop_c] = True
        m = masked
        pick = lp.masked_fill(~legal, -1e9).argmax(-1)
        rpick = lr.masked_fill(~legal, -1e9).argmax(-1)
        safe += (~dropped.gather(1, pick[:, None])[:, 0] & m).sum().item()
        ref_safe += (~dropped.gather(1, rpick[:, None])[:, 0] & m).sum().item()
        n_m += m.sum().item()
        same += ((lp.argmax(-1) == lr.argmax(-1)) & ~m).sum().item()
        n_p += (~m).sum().item()
        if len(rep_y):
            h = policy.hidden_states(x)[rows, cols]
            pred = head(h)[rep_r, rep_c] > 0
            tp += (pred & (rep_y > 0)).sum().item()
            fp += (pred & (rep_y == 0)).sum().item()
            fn += (~pred & (rep_y > 0)).sum().item()
    policy.train()
    return {"safe_rate": safe / max(n_m, 1), "ref_safe_rate": ref_safe / max(n_m, 1),
            "top1_plain": same / max(n_p, 1), "rep_precision": tp / max(tp + fp, 1), "rep_recall": tp / max(tp + fn, 1)}


def cmd_train(a):
    from distill.data import load_dir

    torch.manual_seed(0)
    rng = random.Random(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    games = prep([g for d in a.ann for g in load_ann(d)], a.phi_min, a.drop_level)
    hold = prep(load_ann(a.hold), a.phi_min, a.drop_level)
    masked_games = [g for g in games if any(len(v[0]) for v in g["ann"].values())] or games
    engine_games = [g for g in games if g["engine"]]
    lichess = [np.asarray(r["ids"][:-1], dtype=np.int64) for r in load_dir(ROOT / "work/a0/lichess")]
    print(f"{len(games)} games ({len(masked_games)} with masked positions, {len(engine_games)} vs engine), "
          f"{len(hold)} held out, {len(lichess)} Lichess")

    policy, ref = load_model(a.init, device=device), load_model(a.ref or a.init, device=device)
    ref.eval()
    policy.train()
    head = RepHead(policy.cfg.n_embd).to(device)
    opt = torch.optim.AdamW(list(policy.parameters()) + list(head.parameters()), lr=a.lr, weight_decay=0.0)
    log = [{"step": 0, **evaluate(policy, ref, head, hold, device)}]
    print(log[-1], flush=True)
    for step in range(1, a.steps + 1):
        n_eng = int(a.bs * a.engine_frac)
        n_mask = (a.bs - n_eng) // 2
        batch = (rng.sample(masked_games, n_mask) + rng.sample(games, a.bs - n_eng - n_mask)
                 + rng.sample(engine_games, n_eng))
        kl, masked, rep, _, _, ul = losses(policy, ref, head, batch, device, a.rep_pos_weight)
        w = 1.0 + (a.w_rep - 1.0) * masked.float()
        kl_games = (w * kl).sum() / w.sum()
        kl_l = lichess_kl(policy, ref, rng.sample(lichess, a.bs_replay), device)
        ul_m = ul[masked].mean() if masked.any() else ul.new_zeros(())
        loss = kl_games + kl_l + a.lam_rep * rep + a.c_ul * ul_m
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            log.append({"step": step, "kl_games": kl_games.item(), "kl_masked": kl[masked].mean().item() if masked.any() else 0.0,
                        "kl_lichess": kl_l.item(), "rep_bce": rep.item(), "ul": ul_m.item(), **evaluate(policy, ref, head, hold, device)})
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in log[-1].items()}, flush=True)
            save_model(policy.cpu().float(), Path(a.out) / f"step_{step:05d}")
            policy.to(device)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "train_log.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("annotate")
    n.add_argument("--data", nargs="+", required=True, help="rl.antirep gen output dirs")
    n.add_argument("--out", required=True)
    n.add_argument("--phi_min", type=float, default=0.35)
    n.add_argument("--nodes", type=int, default=2000)
    n.add_argument("--workers", type=int, default=14)
    t = sub.add_parser("train")
    t.add_argument("--ann", nargs="+", required=True)
    t.add_argument("--hold", required=True)
    t.add_argument("--init", default=SUBMITTED)
    t.add_argument("--ref", default=None, help="distillation reference (default: --init)")
    t.add_argument("--out", required=True)
    t.add_argument("--phi_min", type=float, default=0.35)
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--bs", type=int, default=32)
    t.add_argument("--bs_replay", type=int, default=16)
    t.add_argument("--w_rep", type=float, default=5.0)
    t.add_argument("--lam_rep", type=float, default=0.5)
    t.add_argument("--eval_every", type=int, default=250)
    t.add_argument("--rep_pos_weight", type=float, default=20.0, help="danger-2 moves are ~2% of legal moves")
    t.add_argument("--drop_level", type=int, default=1, help="drop only moves with danger >= this (2 = direct revisit/claim)")
    t.add_argument("--engine_frac", type=float, default=0.0,
                   help="share of each batch from games vs engine levels: anchors the positions that decide P")
    t.add_argument("--c_ul", type=float, default=1.0, help="unlikelihood weight on the dropped (dangerous) mass")
    a = ap.parse_args()
    {"annotate": cmd_annotate, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
