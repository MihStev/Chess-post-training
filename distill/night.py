#!/usr/bin/env python3
"""Unattended night run of phase A (resumable, each stage is skipped if already done).

  0. wait until DAgger round 1 has finished collecting, then stop the old pipeline
  1. reference: base model, seed 1
  2. sweep: train from the base model on ALL data (Lichess + on-policy rounds) with several
     configurations, evaluate each on seed 1, pick the best mean score
  3. DAgger rounds 2..4 with the best configuration (collect -> train on all data -> eval)
  4. final evaluation on held-out seeds (0, 2, 3) of base / best sweep / DAgger rounds
  5. SUMMARY.md + best model copied to work/best/

    nohup python -u -m distill.night > work/logs/night.log 2>&1 &
Progress: work/night/progress.txt, state: work/night/state.json (delete an entry to redo it).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chess_hw import load_model, save_model  # noqa: E402
from chess_hw.match import evaluate_vs_engine  # noqa: E402

from distill.data import load_dir, n_positions  # noqa: E402
from distill.pipeline import device, limit_threads, quick_eval, split  # noqa: E402
from distill.train import evaluate, train  # noqa: E402
from distill.workers import collect_onpolicy  # noqa: E402

SWEEP = [  # name, lr, tau (cp; 1 = practically one-hot on Stockfish's best move)
    ("lr1e-3_tau25", 1e-3, 25.0),
    ("lr1e-3_tau75", 1e-3, 75.0),
    ("lr3e-4_tau25", 3e-4, 25.0),
    ("lr1e-3_hard", 1e-3, 1.0),
]

A: argparse.Namespace
NIGHT: Path
STATE: dict = {}


def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(NIGHT / "progress.txt", "a") as f:
        f.write(line + "\n")


def save_state():
    tmp = NIGHT / "state.json.tmp"
    tmp.write_text(json.dumps(STATE, indent=2))
    tmp.replace(NIGHT / "state.json")


def _sh(cmd) -> int:
    try:
        return subprocess.run(cmd, capture_output=True).returncode
    except OSError:  # e.g. pkill missing (local Windows test)
        return 1


def all_data():
    recs = load_dir(A.work / "a0" / "lichess")
    for d in sorted((A.work / "a1").glob("data_round*")):
        recs += load_dir(d)
    return recs


def stage_wait():
    if STATE.get("wait_done"):
        return
    plog = A.work / "logs" / "phase_a.log"
    log("waiting for DAgger round 1 collection to finish ...")
    while not A.skip_wait:
        txt = plog.read_text() if plog.exists() else ""
        running = _sh(["pgrep", "-f", "distill.pipeline dagger"]) == 0
        if "round 1: collected" in txt or not running:
            break
        time.sleep(30)
    for cmd in (["pkill", "-f", "run_phase_a.sh"], ["pkill", "-f", "distill.pipeline dagger"]):
        _sh(cmd)
    time.sleep(5)
    _sh(["pkill", "-9", "-f", "distill.pipeline dagger"])
    STATE["wait_done"] = True
    save_state()
    log("old pipeline stopped")


def ev(model_dir, seed, n):
    s = quick_eval(model_dir, n, A.workers, seed=seed)
    return {"mean": s["mean_score"], "per_level": {k: v["score"] for k, v in s["per_level"].items()},
            "legal1": s["legal_first_try"], "random": s["random_move_rate"]}


def stage_reference():
    if "ref_base" in STATE:
        return
    log("reference eval: base model, seed 1")
    STATE["ref_base"] = ev(ROOT / "base_model", 1, A.eval_openings)
    save_state()
    log(f"base seed1 mean {STATE['ref_base']['mean']:.3f}")


def stage_sweep(dev):
    sw = STATE.setdefault("sweep", {})
    todo = [c for c in SWEEP if c[0] not in sw]
    if todo:
        data = all_data()
        tr, va = split(data, seed=0)
        log(f"sweep data: {len(data)} games / {n_positions(data)} positions")
        for name, lr, tau in todo:
            try:
                log(f"sweep {name}: training {A.sweep_epochs} epochs")
                torch.manual_seed(0)
                model = load_model(ROOT / "base_model", device=dev)
                t = time.time()
                train(model, tr, dev, epochs=A.sweep_epochs, bs=64, lr=lr, tau=tau, lam_legal=0.5,
                      warmup=200, val=None, seed=0, log_every=200)
                out = NIGHT / f"sweep_{name}"
                save_model(model.cpu(), out)
                val = evaluate(model, va, 75.0, dev)
                res = ev(out, 1, A.eval_openings)
                sw[name] = {"lr": lr, "tau": tau, "val": val, "minutes": (time.time() - t) / 60, **res}
                save_state()
                log(f"sweep {name}: mean {res['mean']:.3f} per_level {res['per_level']} val_top1 {val.get('top1', float('nan')):.3f}")
            except Exception:  # noqa: BLE001
                log(f"sweep {name} FAILED:\n{traceback.format_exc()}")
    if sw and "best" not in STATE:
        best = max(sw, key=lambda k: sw[k]["mean"])
        STATE["best"] = best
        save_state()
        log(f"best sweep config: {best} (mean {sw[best]['mean']:.3f})")


def stage_dagger(dev):
    best = STATE.get("best")
    if best:
        cfg = STATE["sweep"][best]
        cur = NIGHT / f"sweep_{best}"
    else:  # sweep failed entirely: fall back to the A0 model and the old settings
        cfg = {"lr": 3e-4, "tau": 75.0}
        cur = A.work / "a0" / "model"
        log("no sweep result, DAgger continues from A0")
    dg = STATE.setdefault("dagger", {})
    for r in A.rounds:
        key = f"round{r}"
        out = NIGHT / f"dagger_{key}"
        if key in dg:
            cur = out
            continue
        try:
            rd = A.work / "a1" / f"data_round{r}"
            if not any(rd.glob("part_*.pkl")):
                log(f"dagger {key}: collecting {A.games} games with {cur}")
                n = collect_onpolicy(str(cur), A.games, str(rd), A.workers, 10000, seed=1000 + r)
                log(f"dagger {key}: {n} positions")
            data = all_data()
            tr, va = split(data, seed=r)
            model = load_model(cur, device=dev)
            log(f"dagger {key}: training {A.dagger_epochs} epochs on {len(tr)} games")
            train(model, tr, dev, epochs=A.dagger_epochs, bs=64, lr=cfg["lr"], tau=cfg["tau"], lam_legal=0.5,
                  warmup=100, val=None, seed=r, log_every=200)
            save_model(model.cpu(), out)
            res = ev(out, 1, A.eval_openings)
            dg[key] = {**res, "val": evaluate(model, va, 75.0, dev)}
            save_state()
            log(f"dagger {key}: mean {res['mean']:.3f} per_level {res['per_level']}")
            cur = out
        except Exception:  # noqa: BLE001
            log(f"dagger {key} FAILED, stopping DAgger:\n{traceback.format_exc()}")
            break


def candidates():
    c = {"base": ROOT / "base_model"}
    if STATE.get("best"):
        c[f"sweep_{STATE['best']}"] = NIGHT / f"sweep_{STATE['best']}"
    for k in STATE.get("dagger", {}):
        c[f"dagger_{k}"] = NIGHT / f"dagger_{k}"
    return c


def stage_final():
    fin = STATE.setdefault("final", {})
    for name, path in candidates().items():
        for seed in A.final_seeds:
            key = f"{name}@{seed}"
            if key in fin:
                continue
            try:
                s = evaluate_vs_engine(str(path), (0, 1, 2, 3), A.final_openings, seed, A.workers, progress=False,
                                       games_out=str(NIGHT / "final" / f"{key}.games.jsonl"))
                fin[key] = {"mean": s["mean_score"], "per_level": {k: v["score"] for k, v in s["per_level"].items()},
                            "legal1": s["legal_first_try"], "random": s["random_move_rate"]}
                save_state()
                log(f"final {key}: mean {s['mean_score']:.3f}")
            except Exception:  # noqa: BLE001
                log(f"final {key} FAILED:\n{traceback.format_exc()}")


def stage_summary():
    fin = STATE.get("final", {})
    rows, best_name, best_mean = [], None, -1.0
    for name, path in candidates().items():
        vals = [fin[f"{name}@{s}"] for s in A.final_seeds if f"{name}@{s}" in fin]
        if not vals:
            continue
        mean = sum(v["mean"] for v in vals) / len(vals)
        lv = {lvl: sum(v["per_level"].get(lvl, 0) for v in vals) / len(vals) for lvl in ("0", "1", "2", "3")}
        rnd = sum(v["random"] for v in vals) / len(vals)
        rows.append((name, mean, lv, rnd, len(vals)))
        if name != "base" and mean > best_mean:
            best_name, best_mean = name, mean
    L = ["# Phase A (distillation) - night run summary", "",
         f"Final evaluation: seeds {A.final_seeds}, {A.final_openings} openings x 2 colours per seed and level.", "",
         "| model | L0 | L1 | L2 | L3 | mean | random moves | seeds |", "|---|---|---|---|---|---|---|---|"]
    for name, mean, lv, rnd, ns in rows:
        L.append(f"| {name} | {lv['0']:.3f} | {lv['1']:.3f} | {lv['2']:.3f} | {lv['3']:.3f} | **{mean:.3f}** | {rnd:.2%} | {ns} |")
    L += ["", "## Sweep (seed 1, used for selection)", "",
          "| config | lr | tau | mean | L0 | L1 | L2 | L3 | val top1 | minutes |", "|---|---|---|---|---|---|---|---|---|---|"]
    if "ref_base" in STATE:
        b = STATE["ref_base"]
        L.append(f"| base (reference) | - | - | {b['mean']:.3f} | " + " | ".join(f"{b['per_level'].get(k, 0):.3f}" for k in "0123") + " | - | - |")
    for name, s in STATE.get("sweep", {}).items():
        L.append(f"| {name} | {s['lr']:g} | {s['tau']:g} | {s['mean']:.3f} | "
                 + " | ".join(f"{s['per_level'].get(k, 0):.3f}" for k in "0123")
                 + f" | {s['val'].get('top1', float('nan')):.3f} | {s['minutes']:.0f} |")
    L += ["", "## DAgger rounds (seed 1)", ""]
    for k, s in STATE.get("dagger", {}).items():
        L.append(f"- {k}: mean {s['mean']:.3f}, per level {s['per_level']}, val top1 {s['val'].get('top1', float('nan')):.3f}")
    if best_name:
        dst = A.work / "best"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(candidates()[best_name] / "model.safetensors", dst / "model.safetensors")
        L += ["", f"**Best model: `{best_name}` (mean {best_mean:.3f}), copied to `work/best/model.safetensors`.**"]
    (A.work / "SUMMARY.md").write_text("\n".join(L) + "\n")
    log("SUMMARY.md written" + (f", best = {best_name} ({best_mean:.3f})" if best_name else ""))


def main():
    global A, NIGHT, STATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "work")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--sweep_epochs", type=int, default=8)
    ap.add_argument("--dagger_epochs", type=int, default=3)
    ap.add_argument("--rounds", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--eval_openings", type=int, default=40)
    ap.add_argument("--final_openings", type=int, default=50)
    ap.add_argument("--final_seeds", type=int, nargs="+", default=[0, 2, 3])
    ap.add_argument("--skip_wait", action="store_true")
    A = ap.parse_args()
    NIGHT = A.work / "night"
    NIGHT.mkdir(parents=True, exist_ok=True)
    if (NIGHT / "state.json").exists():
        STATE = json.loads((NIGHT / "state.json").read_text())
    limit_threads()
    dev = device()
    log(f"night run start (device {dev})")
    for name, fn in [("wait", stage_wait), ("reference", stage_reference), ("sweep", lambda: stage_sweep(dev)),
                     ("dagger", lambda: stage_dagger(dev)), ("final", stage_final), ("summary", stage_summary)]:
        try:
            log(f"=== stage {name}")
            fn()
        except Exception:  # noqa: BLE001
            log(f"stage {name} FAILED:\n{traceback.format_exc()}")
    log("night run finished")


if __name__ == "__main__":
    main()
