"""Multiprocess workers: label Lichess games, or play on-policy games and label them.

Each worker owns one Stockfish process (Threads=1) and, for on-policy collection, one
CPU copy of the model. Results are written in parts so long runs can be resumed.
"""

from __future__ import annotations

import random
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import chess
import torch

from chess_hw import Engine, ModelPlayer, load_model
from chess_hw.match import MAX_PLIES, load_openings

from .data import lichess_to_uci, load_dir, make_record, save_part
from .teacher import Teacher

_W: Dict = {}


def _init(nodes: int, multipv: int, model_path: Optional[str]):
    torch.set_num_threads(1)
    # No exit hook for Stockfish: a graceful quit() at worker exit can deadlock the pool.
    # Workers are terminated after the last result; Stockfish exits on stdin EOF.
    _W["teacher"] = Teacher(nodes=nodes, multipv=multipv)
    _W["player"] = ModelPlayer(load_model(model_path)) if model_path else None


def _label_moves(moves: List[str]):
    t = _W["teacher"]
    b = chess.Board()
    labels = []
    for u in moves:
        labels.append(t.analyse(b))
        b.push_uci(u)
    return labels


def _lichess_task(task):
    gid, text = task
    moves = lichess_to_uci(text)
    if not moves or len(moves) < 10:
        return None
    return make_record(moves, _label_moves(moves), {"src": "lichess", "gid": gid})


# Opponent mix for on-policy games: engine level -> weight ("self" = model vs itself)
DEFAULT_OPP = {0: 0.2, 1: 0.3, 2: 0.3, 3: 0.2}


def _play_task(task):
    gi, seed, opp_weights, eps = task
    rng = random.Random(f"collect-{seed}-{gi}")
    board = chess.Board()
    for u in rng.choice(load_openings()):
        board.push_uci(u)
    levels, weights = zip(*opp_weights.items())
    opp = rng.choices(levels, weights)[0]
    player = _W["player"]
    engine = None if opp == "self" else Engine(int(opp), seed=f"c-{seed}-{gi}")
    model_color = rng.random() < 0.5
    stats = {"fallbacks": 0, "decisions": 0}
    while board.outcome(claim_draw=True) is None and board.ply() < MAX_PLIES:
        if engine is None or board.turn == model_color:
            stats["decisions"] += 1
            if eps > 0 and rng.random() < eps:
                mv = rng.choice(sorted(board.legal_moves, key=lambda m: m.uci()))
            else:
                mv = player.choose(board).move
                if mv is None:
                    stats["fallbacks"] += 1
                    mv = rng.choice(sorted(board.legal_moves, key=lambda m: m.uci()))
        else:
            mv = engine.best_move(board)
        board.push(mv)
    moves = [m.uci() for m in board.move_stack]
    res = board.outcome(claim_draw=True)
    meta = {"src": "onpolicy", "opp": opp, "model_white": model_color,
            "result": res.result() if res else "1/2-1/2", **stats}
    return make_record(moves, _label_moves(moves), meta)


def _run(fn, tasks: Sequence, out_dir: Path, workers: int, nodes: int, multipv: int,
         model_path: Optional[str], part_size: int, start_part: int = 0, desc: str = ""):
    ctx = get_context("spawn")
    t0 = time.time()
    buf, part, done, plies = [], start_part, 0, 0
    with ctx.Pool(workers, initializer=_init, initargs=(nodes, multipv, model_path)) as pool:
        for rec in pool.imap_unordered(fn, tasks, chunksize=2):
            done += 1
            if rec is not None:
                buf.append(rec)
                plies += len(rec["ids"]) - 1
            if len(buf) >= part_size:
                save_part(out_dir, part, buf)
                part, buf = part + 1, []
            if done % 200 == 0 or done == len(tasks):
                dt = time.time() - t0
                eta = dt / done * (len(tasks) - done)
                print(f"  [{desc}] {done}/{len(tasks)} games, {plies} positions, "
                      f"{plies / dt:.0f} pos/s, elapsed {dt / 60:.1f} min, eta {eta / 60:.1f} min", flush=True)
        if buf:  # save before shutting the pool down
            save_part(out_dir, part, buf)
            buf = []
        pool.terminate()  # every task is done; close()+join() could hang on worker exit
    if buf:
        save_part(out_dir, part, buf)
    return plies


def label_lichess(parquet: str, start: int, n_games: int, out_dir: str, workers: int,
                  nodes: int, multipv: int = 5, part_size: int = 500, shard_offset: int = 500000):
    """Label Lichess rows [start, start + n_games). Resumable: rows already saved are skipped."""
    import pyarrow.parquet as pq

    out = Path(out_dir)
    done_ids = {r["meta"]["gid"] for r in load_dir(out)} if out.exists() else set()
    have = len(list(out.glob("part_*.pkl"))) if out.exists() else 0
    texts = pq.read_table(parquet, columns=["text"]).column("text").to_pylist()
    lo = start - shard_offset
    rows = [(g, t) for g, t in enumerate(texts[lo:lo + n_games], start=start) if g not in done_ids]
    print(f"labelling {len(rows)} Lichess games (rows {start}..{start + n_games - 1}, "
          f"{len(done_ids)} already done) with {workers} workers, nodes={nodes}", flush=True)
    return _run(_lichess_task, rows, out, workers, nodes, multipv, None, part_size, have, "lichess")


def collect_onpolicy(model_path: str, n_games: int, out_dir: str, workers: int, nodes: int, seed: int,
                     opp_weights: Optional[dict] = None, eps: float = 0.0, multipv: int = 5, part_size: int = 500):
    tasks = [(g, seed, opp_weights or DEFAULT_OPP, eps) for g in range(n_games)]
    print(f"collecting {n_games} on-policy games with {model_path}, {workers} workers", flush=True)
    return _run(_play_task, tasks, Path(out_dir), workers, nodes, multipv, str(model_path), part_size, 0, "collect")
