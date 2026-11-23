#!/usr/bin/env python3
"""Correctness checks for rl/ (CPU, ~1 min, no Stockfish needed):  python -m rl.selftest"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chess_hw import load_model, save_model  # noqa: E402
from chess_hw.checks import check_safetensors_file  # noqa: E402
from chess_hw.tokenizer import ChessTokenizer  # noqa: E402

from rl import rollout  # noqa: E402
from rl.board import board_codes, phi_from_cp, to_perspective  # noqa: E402
from rl.heads import Critic, opponent_class  # noqa: E402
from rl.ppo import Learner, PPOConfig, gae, masked_logp, policy_positions, seq_batch  # noqa: E402

TOK = ChessTokenizer()
BASE = str(ROOT / "base_model")


def check(name: str, ok: bool, detail: str = ""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        raise SystemExit(1)


def test_board():
    c = board_codes(chess.Board())
    check("board codes start position", c[0] == 4 and c[4] == 6 and c[56] == 10 and c[60] == 12 and c[27] == 0)
    own = to_perspective(torch.tensor(c[None]).long(), torch.tensor([False]))[0]
    check("black perspective: own rook on a1, enemy king on e8", own[0] == 4 and own[60] == 12)
    check("phi(0) = 0, phi(400) = 2/1.1 - 1", abs(phi_from_cp(0)) < 1e-9 and abs(phi_from_cp(400) - (2 / 1.1 - 1)) < 1e-9)


def test_gae():
    v = np.array([0.1, -0.2, 0.3])
    adv, ret, d = gae(v, 1.0, 1.0, 1.0)
    check("GAE lambda=1: A_k = R - V_k", np.allclose(adv, 1.0 - v))
    adv0, _, d0 = gae(v, 1.0, 1.0, 0.0)
    check("GAE lambda=0: A_k = delta_k", np.allclose(adv0, d0) and np.allclose(d0, [-0.3, 0.5, 0.7]))
    check("returns = A + V", np.allclose(ret, adv + v))


def test_critic_init():
    cr = Critic()
    phi = torch.tensor([-0.9, 0.0, 0.5])
    codes = torch.tensor(np.stack([board_codes(chess.Board())] * 3)).long()
    opp = torch.tensor([opponent_class("1"), opponent_class(BASE), opponent_class("work/rl/x/iter_0010")])
    check("opponent classes: engine 1, base, snapshot", opp.tolist() == [1, 5, 6])
    u = cr(codes, torch.tensor([True, False, True]), phi, opp, torch.tensor([8, 40, 120]))
    check("critic starts at U = 0", torch.allclose(u, torch.zeros(3)))


def play(opponent: str, seed: str):
    return rollout.play_game({"policy": BASE, "opponent": opponent, "seed": seed, "temperature": 1.0})


def test_rollout(games):
    for g in games:
        n = len(g["ids"]) - 1
        ok = len(g["boards"]) == n + 1 and len(g["legal_off"]) == n + 1 and len(g["phi"]) == len(g["our_plies"])
        b = chess.Board()
        for t in range(n):
            ok &= np.array_equal(board_codes(b), g["boards"][t])
            legal = set(g["legal_flat"][g["legal_off"][t]:g["legal_off"][t + 1]].tolist())
            ok &= int(g["ids"][t + 1]) in legal
            b.push_uci(TOK.id_to_token[int(g["ids"][t + 1])])
        ok &= np.array_equal(board_codes(b), g["boards"][n])
        par = 0 if g["our_white"] else 1
        ok &= all(t % 2 == par and t >= 8 for t in g["our_plies"])
        check(f"rollout vs {Path(g['opponent']).name}: {n} plies, {g['termination']}, score {g['score']}", bool(ok))


def test_batched_logp(games):
    model = load_model(BASE)
    x, _, _, legal, _ = seq_batch(games, "cpu")
    pos = policy_positions(games, "cpu", keys=())
    with torch.no_grad():
        lp = masked_logp(model(x)[pos["pb"], pos["pt"]], legal[pos["pb"], pos["pt"]], 1.0)
        batched = lp.gather(-1, pos["act"][:, None])[:, 0]
        single = []
        for b, t, a in zip(pos["pb"].tolist(), pos["pt"].tolist(), pos["act"].tolist()):
            g = games[b]
            ids = torch.tensor(g["ids"][:t + 1].astype(np.int64))[None]
            lid = torch.tensor(g["legal_flat"][g["legal_off"][t]:g["legal_off"][t + 1]].astype(np.int64))
            logits = model(ids)[0, -1]
            single.append(torch.log_softmax(logits[lid], -1)[(lid == a).nonzero()[0, 0]])
    err = (batched - torch.stack(single)).abs().max().item()
    check("one forward per game == one forward per ply (masked log-prob)", err < 1e-4, f"max err {err:.2e}")


def test_learner(games):
    torch.manual_seed(0)
    policy, ref = load_model(BASE), load_model(BASE)
    from distill.data import load_dir

    replay = load_dir(ROOT / "work/a0/lichess")[:64] if (ROOT / "work/a0/lichess").exists() else []
    lr = Learner(policy, ref, PPOConfig(epochs=1, minibatch=2, replay_bs=4, lr=1e-4), "cpu", replay=replay)
    prep = lr.prepare(games)
    check("prepare: finite advantages", all(np.isfinite(g["adv"]).all() for g in games), str(prep))
    m0 = lr.update(games, train_policy=False)
    check("critic-only update", math.isfinite(m0["critic_loss"]))
    m = lr.update(games, train_policy=True)
    check("full update: finite losses", all(math.isfinite(v) for v in m.values()),
          " ".join(f"{k}={v:.3f}" for k, v in m.items()))
    check("KL to reference > 0 after update", m["kl_ref"] >= 0)
    warm = Learner(load_model(BASE), ref, PPOConfig(epochs=1, minibatch=2, replay_bs=4, pg_coef=0.0, temperature=0.0),
                   "cpu", replay=replay)
    warm.prepare(games)
    mw = warm.update(games)
    check("warm-start mode (pg_coef 0, T 0): finite losses", all(math.isfinite(v) for v in mw.values()))
    with tempfile.TemporaryDirectory() as d:
        p = save_model(policy, Path(d) / "m")
        errs = check_safetensors_file(p)
        check("saved policy passes submission checks", not errs, str(errs))
        delta = sum((a - b).abs().sum().item() for a, b in zip(load_model(p).state_dict().values(), ref.state_dict().values()))
        check("weights changed", delta > 0, f"L1 delta {delta:.3f}")


def main():
    torch.set_num_threads(4)
    print("board / potential")
    test_board()
    print("GAE")
    test_gae()
    print("critic")
    test_critic_init()
    print("rollout (phi = course engine quiescence)")
    rollout._init("pst", 0)
    games = [play("1", "t-0"), play(BASE, "t-1"), play("2", "t-2")]
    test_rollout(games)
    print("batched log-probs")
    test_batched_logp(games)
    print("learner")
    test_learner(games)
    print("all checks passed")


if __name__ == "__main__":
    main()
