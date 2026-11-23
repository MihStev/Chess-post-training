"""Training-only modules (never saved into the submitted model.safetensors).

BoardHead: reads the policy's hidden state at ply t and predicts the 64-square board after t moves.
           Its gradient flows into the policy trunk: it forces an internal board map.
Critic:    asymmetric value function U(s) = tanh(g(opponent, Phi, ply, material)), U = 0 at start.
           Diagnosis (2048 games, iter_0075): the opponent explains ~43% of the outcome variance, Phi almost
           nothing within an opponent, and a full 64-square board input overfits (held-out EV < 0). Hence a
           compact, opponent-aware input: held-out EV 0.46 vs ~0 for the old board + Phi critic.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .board import N_CLASSES, to_perspective

OPPONENTS = ("0", "1", "2", "3", "4", "base", "snap")
MAX_PLY = 250.0


def opponent_class(name: str) -> int:
    """Engine level digit, the base model, or any other model (our snapshots)."""
    if name.isdigit():
        return OPPONENTS.index(name)
    return OPPONENTS.index("base" if name.rstrip("/\\").endswith("base_model") else "snap")


class BoardHead(nn.Module):
    def __init__(self, n_embd: int = 128):
        super().__init__()
        self.proj = nn.Linear(n_embd, 64 * N_CLASSES)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h).view(*h.shape[:-1], 64, N_CLASSES)


class Critic(nn.Module):
    def __init__(self, emb: int = 16, hidden: int = 256):
        super().__init__()
        self.opp = nn.Embedding(len(OPPONENTS), emb)
        self.mlp = nn.Sequential(
            nn.Linear(emb + 2 + 12, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, codes: torch.Tensor, white: torch.Tensor, phi: torch.Tensor,
                opp: torch.Tensor, ply: torch.Tensor) -> torch.Tensor:
        """codes (N, 64) absolute board codes, white (N,) bool = we are White, phi (N,), opp (N,) class, ply (N,)."""
        own = to_perspective(codes.long(), white)
        material = torch.stack([(own == c).sum(1) for c in range(1, N_CLASSES)], 1).float() / 8.0
        x = torch.cat([self.opp(opp.long()), phi[:, None], (ply.float() / MAX_PLY)[:, None], material], dim=1)
        return torch.tanh(self.mlp(x).squeeze(-1))
