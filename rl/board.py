"""Board encoding and the Stockfish potential.

Board codes (absolute): 0 empty, 1..6 white P N B R Q K, 7..12 black P N B R Q K, square a1 = 0.
Used as the target of the policy's board-map head and, after `to_perspective`, as critic input.

Potential: Phi(s) = 2 * p_win(s) - 1 with p_win = 1 / (1 + 10^(-cp / 400)), i.e. tanh(cp * ln10 / 800).
"""

from __future__ import annotations

import math

import chess
import numpy as np
import torch

N_CLASSES = 13
CP_SCALE = math.log(10) / 800.0
PHI_CLIP = 0.999


def board_codes(board: chess.Board) -> np.ndarray:
    out = np.zeros(64, dtype=np.int8)
    for color, off in ((chess.WHITE, 0), (chess.BLACK, 6)):
        for pt in range(1, 7):
            bb = board.pieces_mask(pt, color)
            while bb:
                sq = (bb & -bb).bit_length() - 1
                out[sq] = pt + off
                bb &= bb - 1
    return out


def phi_from_cp(cp: float) -> float:
    return math.tanh(cp * CP_SCALE)


_MIRROR = torch.tensor([sq ^ 56 for sq in range(64)])
_SWAP = torch.tensor([0] + list(range(7, 13)) + list(range(1, 7)))


def to_perspective(codes: torch.Tensor, white: torch.Tensor) -> torch.Tensor:
    """codes (N, 64) absolute, white (N,) bool -> codes where 'own' pieces are 1..6 and our home rank is rank 1."""
    flipped = _SWAP.to(codes.device)[codes[:, _MIRROR.to(codes.device)]]
    return torch.where(white[:, None], codes, flipped)
