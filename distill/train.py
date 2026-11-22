"""Distillation training: KL(teacher || model) on every ply + legality loss.

    loss = KL(p_T || p_theta)  +  lam_legal * ( -log sum_{legal} p_theta )
with p_T(a) ∝ exp((cp(a) - cp_best) / tau) over the teacher's top-K moves.
Reported metrics: KL, top-1 agreement with the teacher's best move, and the fraction
of positions where the model's argmax is a legal move.
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from chess_hw import ChessGPT

from .data import make_batch

NEG = -1e9


def losses(model: ChessGPT, batch, tau: float):
    x, valid, legal, t_ids, t_cp, t_ok = batch
    logits = model(x).float()
    logp = F.log_softmax(logits, dim=-1)
    vf = valid.float()
    nv = vf.sum().clamp_min(1)
    legal_lp = torch.logsumexp(logp.masked_fill(~legal, NEG), dim=-1)
    l_legal = -(legal_lp * vf).sum() / nv
    z = (t_cp - t_cp.masked_fill(~t_ok, NEG).amax(-1, keepdim=True)) / tau
    z = z.masked_fill(~t_ok, NEG)
    q = torch.softmax(z, dim=-1) * t_ok
    has_t = (t_ok.any(-1) & valid).float()
    lp_t = logp.gather(-1, t_ids)
    kl = (q * (torch.log(q.clamp_min(1e-12)) - lp_t)).sum(-1)
    l_kl = (kl * has_t).sum() / has_t.sum().clamp_min(1)
    with torch.no_grad():
        am = logits.argmax(-1)
        top1 = ((am == t_ids[..., 0]).float() * has_t).sum() / has_t.sum().clamp_min(1)
        leg1 = (legal.gather(-1, am[..., None])[..., 0].float() * vf).sum() / nv
    return l_kl, l_legal, {"kl": l_kl.item(), "legal_loss": l_legal.item(), "top1": top1.item(), "legal1": leg1.item()}


@torch.no_grad()
def evaluate(model, recs, tau, device, bs=64) -> Dict[str, float]:
    model.eval()
    tot, w = {}, 0
    for s in range(0, len(recs), bs):
        chunk = recs[s:s + bs]
        _, _, m = losses(model, make_batch(chunk, device), tau)
        for k, v in m.items():
            tot[k] = tot.get(k, 0.0) + v * len(chunk)
        w += len(chunk)
    return {k: v / w for k, v in tot.items()}


def train(model: ChessGPT, recs: List[Dict], device: str, epochs: int = 2, bs: int = 64, lr: float = 3e-4,
          tau: float = 75.0, lam_legal: float = 0.5, warmup: int = 100, val: Optional[List[Dict]] = None,
          seed: int = 0, log_every: int = 50, max_steps: Optional[int] = None):
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
    steps_per_epoch = math.ceil(len(recs) / bs)
    total = steps_per_epoch * epochs if max_steps is None else min(max_steps, steps_per_epoch * epochs)

    def lr_at(s):
        if s < warmup:
            return lr * (s + 1) / warmup
        p = (s - warmup) / max(1, total - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    if val:
        print(f"  val before: {fmt(evaluate(model, val, tau, device))}", flush=True)
    step, t0 = 0, time.time()
    for ep in range(epochs):
        # length bucketing to reduce padding: shuffle, sort inside chunks of 50 batches, shuffle batches
        order = list(range(len(recs)))
        rng.shuffle(order)
        batches = []
        for c in (order[i:i + bs * 50] for i in range(0, len(order), bs * 50)):
            c = sorted(c, key=lambda i: len(recs[i]["ids"]))
            batches += [c[i:i + bs] for i in range(0, len(c), bs)]
        rng.shuffle(batches)
        model.train()
        agg, na = {}, 0
        for b in batches:
            if step >= total:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            l_kl, l_legal, m = losses(model, make_batch([recs[i] for i in b], device), tau)
            loss = l_kl + lam_legal * l_legal
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v
            na += 1
            if step % log_every == 0:
                print(f"  ep {ep} step {step}/{total} lr {lr_at(step):.2e} {fmt({k: v / na for k, v in agg.items()})} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                agg, na = {}, 0
        if val:
            print(f"  val after epoch {ep}: {fmt(evaluate(model, val, tau, device))}", flush=True)
    model.eval()
    return model


def fmt(m: Dict[str, float]) -> str:
    return " ".join(f"{k} {v:.4f}" for k, v in m.items())
