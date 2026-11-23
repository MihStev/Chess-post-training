"""PPO learner: advantages (GAE with a Stockfish-anchored critic) and the combined loss.

Per iteration:
  prepare(games)  with the frozen pre-update policy: old log-probs, critic values U(s_k),
                  terminal reward R, TD errors delta_k = r_k + U(s_{k+1}) - U(s_k), GAE advantages A_k
                  and returns A_k + U(s_k);
  update(games)   a few epochs over minibatches of games; ONE causal forward per game gives the
                  logits at every ply, so all plies of a game are trained at once.

Loss (policy + board head):  pg_coef * PPO-clip  + beta_kl * KL(pi || pi_ref)  + lam_legal * legality
                             + lam_board * board-map CE  + lam_replay * Lichess replay  - c_ent * entropy
Loss (critic, own optimiser): (U(s_k) - return_k)^2
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import chess
import numpy as np
import torch
import torch.nn.functional as F

from chess_hw import ChessGPT
from chess_hw.tokenizer import ChessTokenizer

from .board import board_codes
from .heads import BoardHead, Critic, opponent_class

TOK = ChessTokenizer()
V = TOK.vocab_size
NEG = -1e9


@dataclass
class PPOConfig:
    temperature: float = 1.0
    clip: float = 0.2
    epochs: int = 3
    minibatch: int = 64
    gamma: float = 1.0
    lam: float = 0.95
    lr: float = 2e-5
    critic_lr: float = 1e-3
    beta_kl: float = 0.05
    lam_legal: float = 0.5
    lam_board: float = 0.1
    lam_replay: float = 0.25
    replay_bs: int = 32
    c_ent: float = 0.0
    c_draw: float = 0.3
    pg_coef: float = 1.0
    target_kl: float = 0.03
    grad_clip: float = 1.0


def terminal_reward(game: dict, c_draw: float) -> float:
    if game["score"] == 1.0:
        return 1.0
    if game["score"] == 0.0:
        return -1.0
    return -c_draw * game["final_phi"]


def gae(values: np.ndarray, reward: float, gamma: float, lam: float):
    """values U(s_0..s_{K-1}); reward only at the last step; U(terminal) = 0. Returns (advantages, returns, deltas)."""
    K = len(values)
    rewards = np.zeros(K, dtype=np.float64)
    rewards[-1] = reward
    nxt = np.append(values[1:], 0.0)
    deltas = rewards + gamma * nxt - values
    adv = np.zeros(K, dtype=np.float64)
    run = 0.0
    for k in range(K - 1, -1, -1):
        run = deltas[k] + gamma * lam * run
        adv[k] = run
    return adv.astype(np.float32), (adv + values).astype(np.float32), deltas.astype(np.float32)


def ensure_boards(rec: dict) -> np.ndarray:
    """Board codes after t moves, t = 0..n (computed once for replay records)."""
    if "boards" not in rec:
        b = chess.Board()
        out = [board_codes(b)]
        for i in rec["ids"][1:]:
            b.push_uci(TOK.id_to_token[int(i)])
            out.append(board_codes(b))
        rec["boards"] = np.stack(out).astype(np.int8)
    return rec["boards"]


def seq_batch(recs: List[dict], device: str):
    """x (B,T) = ids[:-1], valid (B,T), legal (B,T,V), boards (B,T,64) target after t moves, y (B,T) next token."""
    B = len(recs)
    T = max(len(r["ids"]) - 1 for r in recs)
    x = np.zeros((B, T), dtype=np.int64)
    y = np.full((B, T), -100, dtype=np.int64)
    valid = np.zeros((B, T), dtype=bool)
    legal = np.zeros((B, T, V), dtype=bool)
    boards = np.zeros((B, T, 64), dtype=np.int64)
    for i, r in enumerate(recs):
        n = len(r["ids"]) - 1
        x[i, :n] = r["ids"][:n]
        y[i, :n] = r["ids"][1:n + 1]
        valid[i, :n] = True
        rows = np.repeat(np.arange(n), np.diff(r["legal_off"][:n + 1]))
        legal[i, rows, r["legal_flat"][:r["legal_off"][n]].astype(np.int64)] = True
        boards[i, :n] = ensure_boards(r)[:n]
    f = lambda a: torch.from_numpy(a).to(device, non_blocking=True)  # noqa: E731
    return f(x), f(y), f(valid), f(legal), f(boards)


def policy_positions(games: List[dict], device: str, keys=("old_logp", "adv", "ret")):
    """Flattened (game row, ply) of our decisions, our actions, critic inputs and prepared per-step arrays."""
    pb, pt, act, codes, white, phi, opp = [], [], [], [], [], [], []
    extra = {k: [] for k in keys}
    for i, g in enumerate(games):
        t = g["our_plies"].astype(np.int64)
        pb.append(np.full(len(t), i))
        pt.append(t)
        act.append(g["ids"][t + 1].astype(np.int64))
        codes.append(g["boards"][t].astype(np.int64))
        white.append(np.full(len(t), g["our_white"]))
        phi.append(g["phi"])
        opp.append(np.full(len(t), opponent_class(g["opponent"])))
        for k in keys:
            if k in g:
                extra[k].append(g[k])
    cat = lambda xs: torch.from_numpy(np.concatenate(xs)).to(device)  # noqa: E731
    out = {"pb": cat(pb), "pt": cat(pt), "act": cat(act), "codes": cat(codes), "white": cat(white).bool(),
           "phi": cat(phi).float(), "opp": cat(opp)}
    out.update({k: cat(v).float() for k, v in extra.items() if v})
    return out


def masked_logp(logits: torch.Tensor, legal: torch.Tensor, temperature: float) -> torch.Tensor:
    return torch.log_softmax((logits / max(temperature, 1e-2)).masked_fill(~legal, NEG), dim=-1)


class Learner:
    def __init__(self, policy: ChessGPT, ref: ChessGPT, cfg: PPOConfig, device: str,
                 replay: Optional[List[dict]] = None, seed: int = 0):
        self.policy, self.ref, self.cfg, self.device = policy, ref.eval(), cfg, device
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.board_head = BoardHead(policy.cfg.n_embd).to(device)
        self.critic = Critic().to(device)
        self.opt = torch.optim.AdamW(list(policy.parameters()) + list(self.board_head.parameters()),
                                     lr=cfg.lr, weight_decay=0.0, betas=(0.9, 0.99))
        self.copt = torch.optim.AdamW(self.critic.parameters(), lr=cfg.critic_lr, weight_decay=0.0)
        self.replay = replay or []
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------ prepare
    @torch.no_grad()
    def prepare(self, games: List[dict], chunk: int = 64) -> Dict[str, float]:
        games[:] = [g for g in games if len(g["our_plies"]) > 0]
        self.policy.eval()
        dphi, deltas = [], []
        for s in range(0, len(games), chunk):
            gs = games[s:s + chunk]
            x, _, _, legal, _ = seq_batch(gs, self.device)
            pos = policy_positions(gs, self.device, keys=())
            logits = self.policy(x)[pos["pb"], pos["pt"]]
            lp = masked_logp(logits, legal[pos["pb"], pos["pt"]], self.cfg.temperature)
            old = lp.gather(-1, pos["act"][:, None])[:, 0].cpu().numpy()
            u = self.critic(pos["codes"], pos["white"], pos["phi"], pos["opp"], pos["pt"]).cpu().numpy()
            o = 0
            for g in gs:
                K = len(g["our_plies"])
                g["old_logp"] = old[o:o + K]
                g["values"] = u[o:o + K].astype(np.float64)
                o += K
        for g in games:
            g["reward"] = terminal_reward(g, self.cfg.c_draw)
            g["adv"], g["ret"], d = gae(g["values"], g["reward"], self.cfg.gamma, self.cfg.lam)
            deltas.append(d)
            dphi.append(np.diff(np.append(g["phi"], g["final_phi"])))
        allv = np.concatenate([g["values"] for g in games])
        allr = np.concatenate([g["ret"] for g in games])
        alla = np.concatenate([g["adv"] for g in games])
        mu, sd = float(alla.mean()), float(alla.std() + 1e-8)
        for g in games:
            g["adv"] = ((g["adv"] - mu) / sd).astype(np.float32)
        ev = 1 - np.var(allr - allv) / max(np.var(allr), 1e-8)
        return {"positions": int(len(alla)), "explained_var": float(ev),
                "mean_abs_dphi": float(np.abs(np.concatenate(dphi)).mean()),
                "mean_abs_delta": float(np.abs(np.concatenate(deltas)).mean())}

    # ------------------------------------------------------------------ update
    def _replay_loss(self):
        recs = self.rng.sample(self.replay, min(self.cfg.replay_bs, len(self.replay)))
        x, y, valid, _, boards = seq_batch(recs, self.device)
        h = self.policy.hidden_states(x)
        logits = F.linear(h, self.policy.wte.weight)
        ce = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), ignore_index=-100)
        bl = F.cross_entropy(self.board_head(h)[valid].reshape(-1, 13), boards[valid].reshape(-1))
        return ce, bl

    def update(self, games: List[dict], train_policy: bool = True) -> Dict[str, float]:
        cfg = self.cfg
        self.policy.train()
        agg: Dict[str, float] = {}
        n = 0
        stop = False
        for _ in range(cfg.epochs):
            order = list(range(len(games)))
            self.rng.shuffle(order)
            for s in range(0, len(order), cfg.minibatch):
                gs = [games[i] for i in order[s:s + cfg.minibatch]]
                m = self._step(gs, train_policy)
                for k, v in m.items():
                    agg[k] = agg.get(k, 0.0) + v
                n += 1
                if train_policy and m["approx_kl"] > 1.5 * cfg.target_kl:
                    stop = True
                    break
            if stop:
                break
        self.policy.eval()
        out = {k: v / max(n, 1) for k, v in agg.items()}
        out["minibatches"] = n
        out["early_stop"] = float(stop)
        return out

    def _step(self, gs: List[dict], train_policy: bool) -> Dict[str, float]:
        cfg = self.cfg
        x, _, valid, legal, boards = seq_batch(gs, self.device)
        pos = policy_positions(gs, self.device)
        u = self.critic(pos["codes"], pos["white"], pos["phi"], pos["opp"], pos["pt"])
        critic_loss = F.mse_loss(u, pos["ret"])
        stats = {"critic_loss": critic_loss.item()}
        if not train_policy:
            self.copt.zero_grad(set_to_none=True)
            critic_loss.backward()
            self.copt.step()
            return stats | {"approx_kl": 0.0}

        h = self.policy.hidden_states(x)
        logits = F.linear(h, self.policy.wte.weight)
        lg = logits[pos["pb"], pos["pt"]]
        lm = legal[pos["pb"], pos["pt"]]
        zero = torch.zeros((), device=self.device)
        if cfg.pg_coef > 0:
            lp_all = masked_logp(lg, lm, cfg.temperature)
            lp = lp_all.gather(-1, pos["act"][:, None])[:, 0]
            log_r = lp - pos["old_logp"]
            ratio = torch.exp(log_r)
            adv = pos["adv"]
            pg = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
            p_all = lp_all.exp()
            entropy = -(torch.where(lm, p_all * lp_all, torch.zeros_like(p_all))).sum(-1).mean()
        else:
            log_r = ratio = None
            pg = entropy = zero

        with torch.no_grad():
            ref_lp = torch.log_softmax(self.ref(x)[pos["pb"], pos["pt"]].float(), -1)
        cur_lp = torch.log_softmax(lg.float(), -1)
        kl_ref = (cur_lp.exp() * (cur_lp - ref_lp)).sum(-1).mean()

        vf = valid.float()
        legal_lp = torch.logsumexp(logits.masked_fill(~legal, NEG), -1) - torch.logsumexp(logits, -1)
        legal_loss = -(legal_lp * vf).sum() / vf.sum()
        bh = self.board_head(h)[valid]
        board_loss = F.cross_entropy(bh.reshape(-1, 13), boards[valid].reshape(-1))

        loss = cfg.pg_coef * pg + cfg.beta_kl * kl_ref + cfg.lam_legal * legal_loss \
            + cfg.lam_board * board_loss - cfg.c_ent * entropy
        rep_ce = rep_board = torch.zeros((), device=self.device)
        if self.replay and cfg.lam_replay > 0:
            rep_ce, rep_board = self._replay_loss()
            loss = loss + cfg.lam_replay * rep_ce + cfg.lam_board * rep_board

        self.opt.zero_grad(set_to_none=True)
        self.copt.zero_grad(set_to_none=True)
        (loss + critic_loss).backward()
        torch.nn.utils.clip_grad_norm_(list(self.policy.parameters()) + list(self.board_head.parameters()), cfg.grad_clip)
        self.opt.step()
        self.copt.step()

        with torch.no_grad():
            approx_kl = ((log_r.exp() - 1) - log_r).mean().item() if log_r is not None else 0.0
            clipfrac = ((ratio - 1).abs() > cfg.clip).float().mean().item() if ratio is not None else 0.0
            board_acc = (bh.argmax(-1) == boards[valid]).float().mean().item()
            legal1 = (legal.gather(-1, logits.argmax(-1, keepdim=True))[..., 0].float() * vf).sum().item() / vf.sum().item()
        return stats | {
            "pg_loss": pg.item(), "kl_ref": kl_ref.item(), "legal_loss": legal_loss.item(),
            "board_loss": board_loss.item(), "board_acc": board_acc, "legal1": legal1,
            "entropy": entropy.item(), "approx_kl": approx_kl, "clipfrac": clipfrac,
            "replay_ce": rep_ce.item(), "replay_board": rep_board.item(),
        }

    # ------------------------------------------------------------------ state
    def state_dict(self) -> dict:
        return {"board_head": self.board_head.state_dict(), "critic": self.critic.state_dict(),
                "opt": self.opt.state_dict(), "copt": self.copt.state_dict(), "cfg": asdict(self.cfg)}

    def load_state_dict(self, sd: dict) -> None:
        self.board_head.load_state_dict(sd["board_head"])
        self.critic.load_state_dict(sd["critic"])
        self.opt.load_state_dict(sd["opt"])
        self.copt.load_state_dict(sd["copt"])
