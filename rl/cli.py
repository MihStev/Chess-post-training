#!/usr/bin/env python3
"""Phase B training loop (resumable). Run from the repository root:

    python -m rl.cli --run ppo_kl05 --init base_model --iters 100 --games 512 --workers 14
    python -m rl.cli --run warm --init base_model --pg_coef 0 --temperature 0 --iters 4 --games 3000   # B1 warm start

One iteration: save policy -> rollout (pool of workers, opponent mix) -> prepare (GAE) -> update.
Every --eval_every iterations: greedy quick eval (engine L1-3) + games vs base, logged to progress.txt.
State: work/rl/<run>/state.json, train_state.pt (heads + optimisers), iter_XXXX/model.safetensors.
--pg_coef 0 turns PPO off: only legality + board map + replay on on-policy games (B1 warm start).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

import chess
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chess_hw import load_model, save_model  # noqa: E402
from chess_hw.match import _pair_task, evaluate_vs_engine, run_tasks, score_for, select_openings  # noqa: E402

from rl.ppo import NEG, Learner, PPOConfig, seq_batch  # noqa: E402
from rl.rollout import RolloutPool, make_tasks  # noqa: E402


def parse_opponents(s: str) -> dict:
    out = {}
    for part in s.split(","):
        k, v = part.split(":")
        out[k.strip()] = float(v)
    return out


def quick_eval(policy_dir: Path, base: str, n_engine: int, n_h2h: int, workers: int) -> dict:
    s = evaluate_vs_engine(str(policy_dir), (1, 2, 3), n_engine, seed=0, workers=workers, progress=False)
    per = {k: v["score"] for k, v in s["per_level"].items()}
    oids = select_openings(7, n_h2h)
    tasks = [("p", "base", oid, aw) for oid in oids for aw in (True, False)]
    recs = run_tasks(_pair_task, tasks, {"p": str(policy_dir), "base": base}, workers, progress=False)
    sc = [score_for(r["result"], chess.WHITE if r["meta"]["a_white"] else chess.BLACK) for r in recs]
    vs_base = sum(sc) / len(sc)
    from grading import elo_from_score, grade, p_from_levels

    p = p_from_levels(per)
    elo = elo_from_score(vs_base)
    return {"per_level": per, "P": p, "vs_base": vs_base, "elo_vs_base": elo,
            "random_rate": s["random_move_rate"], **{f"est_{k}": v for k, v in grade(p, elo).items() if k in ("A", "B", "grade")}}


@torch.no_grad()
def drift(policy, ref, recs: list, device: str, bs: int = 50) -> dict:
    """Legal-masked KL(policy || ref) and top-1 agreement with ref on fixed human positions."""
    kl = same = n = 0.0
    for s in range(0, len(recs), bs):
        x, _, valid, legal, _ = seq_batch(recs[s:s + bs], device)
        lg = legal[valid]
        a = policy(x)[valid].masked_fill(~lg, NEG).log_softmax(-1)
        b = ref(x)[valid].masked_fill(~lg, NEG).log_softmax(-1)
        kl += torch.where(lg, a.exp() * (a - b), torch.zeros_like(a)).sum().item()
        same += (a.argmax(-1) == b.argmax(-1)).sum().item()
        n += valid.sum().item()
    return {"kl_legal_ref": kl / max(n, 1), "top1_ref": same / max(n, 1)}


def rollout_stats(games: list) -> dict:
    by = {}
    term = {}
    for g in games:
        o = g["opponent"] if g["opponent"].isdigit() else ("base" if g["opponent"].endswith("base_model") else "snap")
        by.setdefault(o, []).append(g["score"])
        term[g["termination"]] = term.get(g["termination"], 0) + 1
    return {"score_" + k: sum(v) / len(v) for k, v in sorted(by.items())} | \
        {"term_" + k: v / len(games) for k, v in term.items()} | \
        {"plies": sum(len(g["ids"]) - 1 for g in games) / len(games)}


def prune(run: Path, state: dict, keep_last: int) -> None:
    """Delete iteration dirs except snapshots, evaluated checkpoints and the last `keep_last`."""
    keep = {Path(p).name for p in state["snapshots"]}
    keep |= {f"iter_{h['iter'] + 1:04d}" for h in state["history"] if "eval" in h}
    dirs = sorted(run.glob("iter_*"))
    keep |= {d.name for d in dirs[-keep_last:]}
    for d in dirs:
        if d.name not in keep:
            for f in d.glob("*"):
                f.unlink()
            d.rmdir()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--init", default=str(ROOT / "base_model"))
    ap.add_argument("--ref", default=None, help="KL reference policy (default: --init)")
    ap.add_argument("--base", default=str(ROOT / "base_model"))
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--opponents", default="1:0.25,2:0.20,3:0.15,base:0.25,snap:0.15")
    ap.add_argument("--phi", choices=["sf", "pst"], default="sf")
    ap.add_argument("--nodes", type=int, default=2000)
    ap.add_argument("--critic_warmup", type=int, default=2, help="first iterations train only the critic")
    ap.add_argument("--snap_every", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--eval_engine", type=int, default=20, help="openings per level in the quick eval")
    ap.add_argument("--eval_h2h", type=int, default=50, help="openings vs base in the quick eval")
    ap.add_argument("--replay", nargs="*", default=[str(ROOT / "work/a0/lichess")])
    ap.add_argument("--keep_iters", type=int, default=3, help="non-snapshot iteration dirs kept on disk")
    for f in fields(PPOConfig):
        ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    a = ap.parse_args()

    run = ROOT / "work" / "rl" / a.run
    run.mkdir(parents=True, exist_ok=True)
    state_path = run / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"iter": 0, "history": [], "snapshots": [], "args": vars(a)}
    progress = open(run / "progress.txt", "a")

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        progress.write(line + "\n")
        progress.flush()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PPOConfig(**{f.name: getattr(a, f.name) for f in fields(PPOConfig)})
    start_dir = run / f"iter_{state['iter']:04d}" if state["iter"] > 0 else Path(a.init)
    policy = load_model(start_dir, device=dev)
    ref = load_model(a.ref or a.init, device=dev)
    replay = []
    if a.replay and cfg.lam_replay > 0:
        from distill.data import load_dir

        for d in a.replay:
            replay += load_dir(d)
    drift_recs = replay[-300:]
    learner = Learner(policy, ref, cfg, dev, replay=replay, seed=state["iter"])
    if (run / "train_state.pt").exists():
        learner.load_state_dict(torch.load(run / "train_state.pt", map_location=dev, weights_only=False))
    log(f"start run={a.run} iter={state['iter']} device={dev} replay={len(replay)} games cfg={cfg}")

    opponents = parse_opponents(a.opponents)
    with RolloutPool(a.workers, a.phi, a.nodes) as pool:
        while state["iter"] < a.iters:
            it = state["iter"]
            t0 = time.time()
            cur = run / f"iter_{it:04d}"
            save_model(policy, cur)
            tasks = make_tasks(str(cur), opponents, a.games, it, cfg.temperature, state["snapshots"], a.base)
            games = pool.collect(tasks)
            t_roll = time.time() - t0

            prep = learner.prepare(games)
            warm = it < a.critic_warmup and cfg.pg_coef > 0
            upd = learner.update(games, train_policy=not warm)
            rec = {"iter": it, "rollout_s": round(t_roll), "total_s": round(time.time() - t0), "critic_only": warm,
                   **rollout_stats(games), **prep, **upd}
            state["iter"] = it + 1
            nxt = run / f"iter_{it + 1:04d}"
            save_model(policy, nxt)
            torch.save(learner.state_dict(), run / "train_state.pt")

            if (it + 1) % a.snap_every == 0:
                state["snapshots"].append(str(nxt))
            if (it + 1) % a.eval_every == 0 or it + 1 == a.iters:
                rec["eval"] = quick_eval(nxt, a.base, a.eval_engine, a.eval_h2h, a.workers)
                if drift_recs:
                    rec["eval"] |= drift(policy, ref, drift_recs, dev)
            state["history"].append(rec)
            state_path.write_text(json.dumps(state, indent=2))

            prune(run, state, a.keep_iters)

            sc = " ".join(f"{k[6:]}={v:.2f}" for k, v in rec.items() if k.startswith("score_"))
            msg = (f"iter {it} {'(critic) ' if warm else ''}{rec['total_s']}s | {sc} | rep={rec.get('term_threefold_repetition', 0):.2f} "
                   f"plies={rec['plies']:.0f} | |dphi|={prep['mean_abs_dphi']:.3f} |delta|={prep['mean_abs_delta']:.3f} "
                   f"EV={prep['explained_var']:.2f} | pg={upd.get('pg_loss', 0):.3f} kl_ref={upd.get('kl_ref', 0):.4f} "
                   f"akl={upd.get('approx_kl', 0):.4f} clip={upd.get('clipfrac', 0):.2f} ent={upd.get('entropy', 0):.2f} "
                   f"legal1={upd.get('legal1', 0):.3f} board={upd.get('board_acc', 0):.3f} critic={upd['critic_loss']:.3f}")
            log(msg)
            if "eval" in rec:
                e = rec["eval"]
                lv = " ".join(f"L{k}={v:.3f}" for k, v in e["per_level"].items())
                log(f"  EVAL iter_{it + 1:04d}: {lv} P={e['P']:.3f} vs_base={e['vs_base']:.3f} (Elo {e['elo_vs_base']:.0f}) "
                    f"random={100 * e['random_rate']:.2f}% est_grade={e['est_grade']:.2f}"
                    + (f" top1_ref={e['top1_ref']:.3f} kl_legal_ref={e['kl_legal_ref']:.3f}" if "top1_ref" in e else ""))
    log("done")


if __name__ == "__main__":
    main()
