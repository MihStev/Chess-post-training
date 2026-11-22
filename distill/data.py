"""Labelled-game records, Lichess parsing, storage and batching.

A record is one game, labelled at every ply:
    ids        int16 (n+1,)   [BOS] m1 ... mn   (token ids)
    legal_flat int16 (L,)     legal move ids of every position, concatenated
    legal_off  int32 (n+1,)   position t has legal_flat[legal_off[t]:legal_off[t+1]]
    t_ids      int16 (n, K)   teacher's top-K moves at position t (-1 = padding)
    t_cp       int16 (n, K)   their centipawn scores (side to move)
Position t is the board after the first t moves; the model sees ids[:t+1] and must
predict ids[t+1]. The teacher distribution is built at training time from t_cp and tau.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import chess
import numpy as np
import torch

from chess_hw import ChessTokenizer

TOK = ChessTokenizer()
V = TOK.vocab_size
K = 5
MAX_MOVES = 250  # same cap as the evaluation (fits n_ctx = 256 with BOS)

_LICHESS_RE = re.compile(r"^[WB]([PNBRQK])([a-h][1-8])([a-h][1-8])(?:\((.*)\))?$")


def lichess_to_uci(text: str) -> Optional[List[str]]:
    """Parse 'WPe2e4 BPe7e5 ... WPe7e8(Q)' into UCI moves, checking legality. None if invalid."""
    board = chess.Board()
    out = []
    for tok in text.split():
        m = _LICHESS_RE.match(tok)
        if not m:
            return None
        piece, fr, to, suf = m.groups()
        uci = fr + to
        if piece == "P" and to[1] in "18":
            promo = next((c for c in (suf or "") if c in "QRBN"), "Q")
            uci += promo.lower()
        try:
            mv = board.parse_uci(uci)
        except ValueError:
            return None
        out.append(board.uci(mv))
        board.push(mv)
        if len(out) >= MAX_MOVES:
            break
    return out


def make_record(moves: List[str], labels: List[List[tuple]], meta: Optional[dict] = None) -> Dict:
    """moves: UCI list; labels[t]: [(uci, cp), ...] of the teacher at position t."""
    n = len(moves)
    board = chess.Board()
    legal_flat, legal_off = [], [0]
    t_ids = np.full((n, K), -1, dtype=np.int16)
    t_cp = np.zeros((n, K), dtype=np.int16)
    for t, u in enumerate(moves):
        leg = [TOK.token_to_id[board.uci(m)] for m in board.legal_moves]
        legal_flat.extend(leg)
        legal_off.append(len(legal_flat))
        for k, (mu, cp) in enumerate(labels[t][:K]):
            t_ids[t, k] = TOK.token_to_id[mu]
            t_cp[t, k] = max(-30000, min(30000, cp))
        board.push_uci(u)
    return {
        "ids": np.array(TOK.encode(moves), dtype=np.int16),
        "legal_flat": np.array(legal_flat, dtype=np.int16),
        "legal_off": np.array(legal_off, dtype=np.int32),
        "t_ids": t_ids,
        "t_cp": t_cp,
        "meta": meta or {},
    }


# ---------------------------------------------------------------------------
# Storage: a dataset is a directory of part_XXXXX.pkl files (lists of records)
# ---------------------------------------------------------------------------

def save_part(out_dir: Path, idx: int, recs: List[Dict]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"part_{idx:05d}.pkl"
    tmp = p.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(recs, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(p)
    return p


def load_dir(d: str | Path) -> List[Dict]:
    recs = []
    for p in sorted(Path(d).glob("part_*.pkl")):
        with open(p, "rb") as f:
            recs.extend(pickle.load(f))
    return recs


def n_positions(recs: Iterable[Dict]) -> int:
    return sum(len(r["ids"]) - 1 for r in recs)


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------

def make_batch(recs: List[Dict], device: str):
    B = len(recs)
    T = max(len(r["ids"]) - 1 for r in recs)
    x = np.zeros((B, T), dtype=np.int64)
    valid = np.zeros((B, T), dtype=bool)
    legal = np.zeros((B, T, V), dtype=bool)
    t_ids = np.zeros((B, T, K), dtype=np.int64)
    t_cp = np.zeros((B, T, K), dtype=np.float32)
    t_ok = np.zeros((B, T, K), dtype=bool)
    for i, r in enumerate(recs):
        n = len(r["ids"]) - 1
        x[i, :n] = r["ids"][:n]
        valid[i, :n] = True
        rows = np.repeat(np.arange(n), np.diff(r["legal_off"]))
        legal[i, rows, r["legal_flat"].astype(np.int64)] = True
        ok = r["t_ids"] >= 0
        t_ok[i, :n] = ok
        t_ids[i, :n] = np.where(ok, r["t_ids"], 0)
        t_cp[i, :n] = r["t_cp"]
    f = lambda a: torch.from_numpy(a).to(device, non_blocking=True)  # noqa: E731
    return f(x), f(valid), f(legal), f(t_ids), f(t_cp), f(t_ok)
