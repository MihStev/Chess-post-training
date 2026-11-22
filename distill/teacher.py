"""Stockfish teacher: turns a position into a soft target distribution over moves.

For a board we ask Stockfish for its top-K moves (MultiPV) with a node budget, convert
their scores to centipawns (mate scores are mapped to large values) and define
    p_T(a) ∝ exp(cp(a) / tau)    over the K moves, 0 elsewhere.
Illegal moves therefore always get probability 0.

The engine binary path comes from $STOCKFISH or the default locations below.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import chess
import chess.engine

ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_PATHS = [  # tools/stockfish/ is filled by `python -m distill.get_stockfish`
    ROOT / "tools" / "stockfish" / "stockfish.exe",
    ROOT / "tools" / "stockfish" / "stockfish",
    ROOT / "tools" / "stockfish_dl" / "stockfish" / "stockfish-windows-x86-64-universal.exe",
    Path("/usr/games/stockfish"),
    Path("/usr/bin/stockfish"),
]
MATE_CP = 3000  # centipawn value used for a mate score (minus the distance to mate)


def find_stockfish() -> str:
    env = os.environ.get("STOCKFISH")
    if env:
        return env
    for p in _DEFAULT_PATHS:
        if p.exists():
            return str(p)
    w = shutil.which("stockfish")
    if w:
        return w
    raise FileNotFoundError("Stockfish not found: set $STOCKFISH")


def score_to_cp(score: chess.engine.PovScore, turn: chess.Color) -> int:
    s = score.pov(turn)
    m = s.mate()
    if m is not None:
        return MATE_CP - 10 * abs(m) if m > 0 else -MATE_CP + 10 * abs(m)
    return int(s.score())


class Teacher:
    """One Stockfish process (Threads=1). Use one per worker process."""

    def __init__(self, nodes: int = 15000, multipv: int = 5, hash_mb: int = 16, path: Optional[str] = None):
        self.nodes = nodes
        self.multipv = multipv
        self.engine = chess.engine.SimpleEngine.popen_uci(path or find_stockfish())
        self.engine.configure({"Threads": 1, "Hash": hash_mb})

    def analyse(self, board: chess.Board) -> List[Tuple[str, int]]:
        """[(uci, cp from side to move)], best first. Empty if the game is over."""
        if board.is_game_over():
            return []
        infos = self.engine.analyse(board, chess.engine.Limit(nodes=self.nodes), multipv=self.multipv)
        out = []
        for info in infos:
            pv = info.get("pv")
            if not pv:
                continue
            out.append((board.uci(pv[0]), score_to_cp(info["score"], board.turn)))
        return out

    def close(self):
        try:
            self.engine.quit()
        except Exception:  # noqa: BLE001
            pass
