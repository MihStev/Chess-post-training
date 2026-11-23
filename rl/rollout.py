"""Rollout workers: the current policy plays sampled games against an opponent pool.

Our moves: softmax(logits / T) restricted to legal moves (no fallback needed).
Opponents: deterministic engine levels 1-4, or a model played greedily with the official rules
(chess_hw.play.ModelPlayer, random legal move if its 3 attempts are illegal), like the tournament.

At every position where we are to move (after the 8-ply opening) the worker stores the potential
Phi(s) from our point of view: Stockfish (`phi="sf"`) or the course engine's quiescence score
(`phi="pst"`, no external binary). One Game record per game, see `play_game`.
"""

from __future__ import annotations

import random
import time
from collections import OrderedDict
from multiprocessing import get_context
from typing import Dict, List, Optional, Sequence

import chess
import chess.engine
import numpy as np
import torch

from chess_hw import Engine, ModelPlayer, load_model
from chess_hw.engine import MATE, evaluate
from chess_hw.match import MAX_PLIES, load_openings
from chess_hw.tokenizer import ChessTokenizer

from .board import board_codes, phi_from_cp

TOK = ChessTokenizer()
OPENING_PLIES = 8
MATE_CP = 3000
_W: Dict = {}


class Evaluator:
    """Centipawn score of a position from the side to move."""

    def __init__(self, kind: str, nodes: int):
        self.kind = kind
        self.nodes = nodes
        self.sf = None
        if kind == "sf":
            from distill.teacher import find_stockfish

            self.sf = chess.engine.SimpleEngine.popen_uci(find_stockfish())
            self.sf.configure({"Threads": 1, "Hash": 16})
        self.qs = Engine(level=1)

    def cp(self, board: chess.Board) -> float:
        if self.sf is not None and not board.is_game_over():
            info = self.sf.analyse(board, chess.engine.Limit(nodes=self.nodes))
            s = info["score"].pov(board.turn)
            m = s.mate()
            if m is not None:
                return MATE_CP - 10 * abs(m) if m > 0 else -MATE_CP + 10 * abs(m)
            return float(s.score())
        if board.is_checkmate():
            return -MATE_CP
        if board.is_game_over():
            return float(evaluate(board))
        v = self.qs._quiesce(board.copy(stack=False), -MATE - 1, MATE + 1, 4)
        return float(max(-MATE_CP, min(MATE_CP, v)))


def _init(phi: str, nodes: int):
    torch.set_num_threads(1)
    _W["eval"] = Evaluator(phi, nodes)
    _W["models"] = OrderedDict()


def _model(path: str):
    cache = _W["models"]
    if path not in cache:
        cache[path] = load_model(path, device="cpu")
        while len(cache) > 6:
            cache.popitem(last=False)
    cache.move_to_end(path)
    return cache[path]


@torch.inference_mode()
def _sample_move(model, board: chess.Board, legal_ids: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    ids = torch.tensor([TOK.encode([m.uci() for m in board.move_stack])])
    logits = model(ids)[0, -1].double().numpy()[legal_ids]
    if temperature <= 1e-3:
        return int(legal_ids[int(np.argmax(logits))])
    z = logits / temperature
    p = np.exp(z - z.max())
    return int(legal_ids[rng.choice(len(p), p=p / p.sum())])


def play_game(task: dict) -> dict:
    """task: policy, opponent ('1'..'4' engine level, or a model path), seed, temperature."""
    rng = random.Random(task["seed"])
    nrng = np.random.default_rng(rng.getrandbits(64))
    policy = _model(task["policy"])
    opp = task["opponent"]
    engine = Engine(int(opp)) if opp.isdigit() else None
    opp_player = None if engine else ModelPlayer(_model(opp), name="opp")
    ev = _W["eval"]

    board = chess.Board()
    for u in rng.choice(load_openings()):
        board.push_uci(u)
    our_white = rng.random() < 0.5
    our_color = chess.WHITE if our_white else chess.BLACK

    legal_flat: List[int] = []
    legal_off = [0]
    boards = []
    our_plies, phi = [], []
    replay = chess.Board()
    for mv in board.move_stack:  # opening positions: legality and board targets only
        legal_flat.extend(TOK.token_to_id[replay.uci(m)] for m in replay.legal_moves)
        legal_off.append(len(legal_flat))
        boards.append(board_codes(replay))
        replay.push(mv)

    opp_fallbacks = 0
    while board.outcome(claim_draw=True) is None and board.ply() < MAX_PLIES:
        legal_ids = np.array([TOK.token_to_id[board.uci(m)] for m in board.legal_moves], dtype=np.int64)
        legal_flat.extend(legal_ids.tolist())
        legal_off.append(len(legal_flat))
        boards.append(board_codes(board))
        if board.turn == our_color:
            our_plies.append(board.ply())
            phi.append(phi_from_cp(ev.cp(board)))
            mv = board.parse_uci(TOK.id_to_token[_sample_move(policy, board, legal_ids, task["temperature"], nrng)])
        elif engine is not None:
            mv = engine.best_move(board)
        else:
            mv = opp_player.choose(board).move
            if mv is None:
                opp_fallbacks += 1
                mv = rng.choice(sorted(board.legal_moves, key=lambda m: m.uci()))
        board.push(mv)
    boards.append(board_codes(board))

    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        result, termination = "1/2-1/2", "max_plies"
    else:
        result, termination = outcome.result(), outcome.termination.name.lower()
    score = 0.5 if result == "1/2-1/2" else float((result == "1-0") == our_white)
    final_cp = ev.cp(board)
    final_phi = phi_from_cp(final_cp if board.turn == our_color else -final_cp)

    return {
        "ids": np.array(TOK.encode([m.uci() for m in board.move_stack]), dtype=np.int16),
        "legal_flat": np.array(legal_flat, dtype=np.int16),
        "legal_off": np.array(legal_off, dtype=np.int32),
        "boards": np.stack(boards).astype(np.int8),
        "our_plies": np.array(our_plies, dtype=np.int16),
        "phi": np.array(phi, dtype=np.float32),
        "final_phi": float(final_phi),
        "our_white": our_white,
        "score": score,
        "termination": termination,
        "opponent": opp,
        "opp_fallbacks": opp_fallbacks,
    }


class RolloutPool:
    """Persistent process pool (one Stockfish per worker). Use as a context manager."""

    def __init__(self, workers: int, phi: str = "sf", nodes: int = 2000):
        self.pool = get_context("spawn").Pool(workers, initializer=_init, initargs=(phi, nodes))

    def collect(self, tasks: Sequence[dict], log_every: int = 0) -> List[dict]:
        t0 = time.time()
        out = []
        for i, g in enumerate(self.pool.imap_unordered(play_game, tasks, chunksize=1), 1):
            out.append(g)
            if log_every and i % log_every == 0:
                print(f"    rollout {i}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
        return out

    def close(self):
        self.pool.terminate()  # graceful close() can hang on Stockfish shutdown (see docs/EXPERIMENTS.md)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_tasks(policy: str, opponents: Dict[str, float], n_games: int, iteration: int, temperature: float,
               snapshots: Optional[List[str]] = None, base: str = "base_model") -> List[dict]:
    """opponents: weights over '1'..'4', 'base', 'snap'. 'snap' falls back to base if there is no snapshot yet."""
    rng = random.Random(f"tasks-{iteration}")
    names, weights = zip(*opponents.items())
    tasks = []
    for g in range(n_games):
        o = rng.choices(names, weights)[0]
        if o == "base" or (o == "snap" and not snapshots):
            o = base
        elif o == "snap":
            o = rng.choice(snapshots)
        tasks.append({"policy": policy, "opponent": o, "seed": f"game-{iteration}-{g}", "temperature": temperature})
    return tasks
