"""Anti-repetition data: official greedy games, replayed with a "do not revisit while ahead" rule.

For every (opponent, opening, colour) the policy plays the exact tournament game (chess_hw.play rules,
same fallback RNG as chess_hw.match.play_game). python-chess claims the draw one move before the third
occurrence, so any revisit starts a loop. If we did not win, the game is replayed from the opening with
`Improved`: whenever our greedy move would revisit a position while Stockfish rates the position at
Phi >= phi_min, the best-ranked non-revisiting move is played instead (at the first such point rank
0, 1, ... topk-1 in successive replays). If a replay wins, all its deviations become labels: they are what
the policy itself would need to play to win that tournament game.
"""

from __future__ import annotations

import random
from collections import Counter
from multiprocessing import get_context
from typing import Dict, List, Optional, Set

import chess
import chess.polyglot
import torch

from chess_hw import load_model
from chess_hw.match import MAX_PLIES, EnginePlayer, load_openings, score_for
from chess_hw.play import ModelPlayer, MoveChoice
from chess_hw.tokenizer import ChessTokenizer

from .board import phi_from_cp
from .rollout import Evaluator

TOK = ChessTokenizer()
_W: Dict = {}


def _init(nodes: int):
    torch.set_num_threads(1)
    _W["eval"] = Evaluator("sf", nodes)
    _W["players"] = {}


def _player(spec: str):
    ps = _W["players"]
    if spec not in ps:
        ps[spec] = EnginePlayer(int(spec)) if spec.isdigit() else ModelPlayer(load_model(spec, device="cpu"))
    return ps[spec]


def play_out(board: chess.Board, white, black, oid: int) -> str:
    """Continue an official game from `board` (mutated) to its end; returns the result string."""
    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            return outcome.result()
        if board.ply() >= MAX_PLIES:
            return "1/2-1/2"
        player = white if board.turn == chess.WHITE else black
        mv = player.choose(board).move
        if mv is None:
            mv = random.Random(f"fallback-{oid}-{board.ply()}").choice(sorted(board.legal_moves, key=lambda m: m.uci()))
        board.push(mv)


@torch.inference_mode()
def ranked_legal(model, board: chess.Board) -> List[chess.Move]:
    logits = model(torch.tensor([TOK.encode([m.uci() for m in board.move_stack])]))[0, -1]
    legal = {TOK.token_to_id[board.uci(m)]: m for m in board.legal_moves}
    return [legal[i] for i in torch.sort(logits, descending=True, stable=True).indices.tolist() if i in legal]


def _key(board: chess.Board) -> int:
    return chess.polyglot.zobrist_hash(board)


class Improved:
    """The policy with one rule added, active while Stockfish rates our position at Phi >= phi_min.

    danger(m): 2 if m revisits a position, stalemates, leaves insufficient material or lets the opponent reply into a position seen twice (an
    immediate draw claim), 1 if some reply revisits a position, else 0. A greedy move with danger > 0 is
    replaced by the best-ranked move of minimal danger, if that is lower (rank `first_rank` among those
    at the first deviation, 0 afterwards)."""

    def __init__(self, pol: ModelPlayer, board: chess.Board, phi_min: float, first_rank: int):
        self.pol, self.phi_min, self.first_rank = pol, phi_min, first_rank
        b = chess.Board()
        self.seen: Counter = Counter([_key(b)])
        for mv in board.move_stack:
            b.push(mv)
            self.seen[_key(b)] += 1
        self.devs: List[dict] = []
        self.points = 0

    def danger(self, board: chess.Board, mv: chess.Move) -> int:
        board.push(mv)
        try:
            if self.seen[_key(board)] or board.is_stalemate() or board.is_insufficient_material():
                return 2
            worst = 0
            for r in board.legal_moves:
                board.push(r)
                c = self.seen[_key(board)]
                board.pop()
                if c >= 2:
                    return 2
                worst = max(worst, int(c > 0))
            return worst
        finally:
            board.pop()

    def choose(self, board: chess.Board) -> MoveChoice:
        choice = self.pol.choose(board)
        mv = choice.move
        if mv is None:
            return choice
        d0 = self.danger(board, mv)
        if d0 == 0:
            return choice
        phi = phi_from_cp(_W["eval"].cp(board))
        if phi < self.phi_min:
            return choice
        self.points += 1
        scored = [(self.danger(board, m), m) for m in ranked_legal(self.pol.model, board) if m != mv]
        best = min((d for d, _ in scored), default=d0)
        if best >= d0:
            return choice
        alts = [m for d, m in scored if d == best]
        rank = min(self.first_rank if not self.devs else 0, len(alts) - 1)
        self.devs.append({"ply": board.ply(), "move": alts[rank].uci(), "rank": rank, "phi": phi})
        return MoveChoice(alts[rank], 1)


def tracked_out(board: chess.Board, white, black, oid: int, imp: "Improved") -> str:
    """play_out that keeps imp.seen up to date with every position reached."""
    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            return outcome.result()
        if board.ply() >= MAX_PLIES:
            return "1/2-1/2"
        player = white if board.turn == chess.WHITE else black
        mv = player.choose(board).move
        if mv is None:
            mv = random.Random(f"fallback-{oid}-{board.ply()}").choice(sorted(board.legal_moves, key=lambda m: m.uci()))
        board.push(mv)
        imp.seen[_key(board)] += 1


def gen_task(task: dict) -> dict:
    """task: policy, opponent ('1'..'3' or model path), oid, our_white, phi_min, topk.
    Plays the official game; if not won, replays it with Improved(first_rank = 0..topk-1) until one wins."""
    pol, opp = _player(task["policy"]), _player(task["opponent"])
    our_color = chess.WHITE if task["our_white"] else chess.BLACK
    oid = task["oid"]
    start = chess.Board()
    for u in load_openings()[oid]:
        start.push_uci(u)
    board = start.copy()
    white, black = (pol, opp) if task["our_white"] else (opp, pol)
    result = play_out(board, white, black, oid)
    out = {"opponent": task["opponent"], "oid": oid, "our_white": task["our_white"],
           "moves": [m.uci() for m in board.move_stack], "score": score_for(result, our_color),
           "points": 0, "branches": 0, "branch_scores": [], "branch_terms": [], "labels": []}
    if out["score"] == 1.0:
        return out
    for r in range(task["topk"]):
        b = start.copy()
        imp = Improved(pol, b, task["phi_min"], r)
        w, bl = (imp, opp) if task["our_white"] else (opp, imp)
        s = score_for(tracked_out(b, w, bl, oid, imp), our_color)
        out["points"] = max(out["points"], imp.points)
        if not imp.devs:
            break
        out["branches"] += 1
        out["branch_scores"].append(s)
        oc = b.outcome(claim_draw=True)
        out["branch_terms"].append(oc.termination.name.lower() if oc else "max_plies")
        if s == 1.0:
            replay = chess.Board()
            plies = {d["ply"]: d for d in imp.devs}
            for mv in b.move_stack:
                if replay.ply() in plies:
                    plies[replay.ply()]["legal"] = [TOK.token_to_id[replay.uci(m)] for m in replay.legal_moves]
                replay.push(mv)
            out["labels"] = imp.devs
            out["moves_won"] = [m.uci() for m in b.move_stack]
            break
    return out


def run(tasks: List[dict], workers: int, nodes: int = 2000, on_result=None) -> List[dict]:
    out: List[Optional[dict]] = [None] * len(tasks)
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(nodes,)) as pool:
        for i, rec in pool.imap_unordered(_indexed, list(enumerate(tasks)), chunksize=1):
            out[i] = rec
            if on_result is not None:
                on_result(i, rec)
        pool.terminate()
    return out


def _indexed(args):
    i, t = args
    return i, gen_task(t)
