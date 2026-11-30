# Phase B design: PPO with an opponent-aware critic

## Why RL where distillation failed

- Distillation teaches "what Stockfish would play" in positions the model would never reach. RL optimises what
  is actually scored: the game result against the opponents that will be met.
- The engine is deterministic and shallow (depth 1-3 plus quiescence), so it has repeatable weaknesses that RL
  can find.
- The known risk is that P rises while Elo falls. Most of the design below exists to prevent that: a mixed
  opponent pool, a KL anchor to the base model, Lichess replay, and model selection by league Elo.

## Architecture

```
                         ┌──────────────── CPU: 14 rollout workers ─────────────────┐
 policy snapshot θ_k ───►│ opening from the book, random colour, opponent from pool  │
 opponent pool ─────────►│ our move: sample from softmax(logits / T) over legal moves │
                         │ opponent: engine L1-L3 / base model / older snapshot      │
                         │ Stockfish 19 (2000 nodes) gives Φ at each of our plies    │
                         └────────────────────────────┬─────────────────────────────┘
                                                      │ 1024 games per iteration
                                                      ▼
                         ┌──────────────── GPU: learner ────────────────────────────┐
                         │ one causal forward pass per game gives logits for all plies│
                         │ GAE (γ = 1, λ = 0.95) over our plies, terminal reward      │
                         │ 3 PPO epochs on minibatches of 64 games                    │
                         └────────────────────────────┬─────────────────────────────┘
                                                      ▼
            θ_{k+1} → workers; every 5 iterations a quick engine eval + games vs the base model
```

- **Policy:** `ChessGPT`, the only part that is submitted.
- **Critic** (training only, asymmetric actor-critic): a small MLP that sees things the policy does not:
  `V = tanh(MLP(opponent embedding, Φ, ply, piece counts per type and colour))`, starting from V = 0.
  Earlier versions anchored on Φ or fed all 64 squares; both were useless (see
  [EXPERIMENTS.md](EXPERIMENTS.md#phase-b-ppo), "Critic diagnosis").
- **Board-map head** (training only): `Linear(128 → 64·13)` on the policy's hidden states predicts the content
  of every square after each move, so the model keeps an internal map of the board although it only sees moves.

## Loss

```
L = L_PPO-clip(π_legal)                      ε = 0.2, π_legal = softmax(logits / T) restricted to legal moves
  + β_KL  · KL(π_θ ‖ π_ref)                   full distribution; π_ref = base model (anchor for Elo)
  + λ_leg · (−log Σ_legal π_θ)                all plies of both sides: the top-1 move must be legal
  + λ_brd · CE(board_head(h_t), board_t)      all plies: 64 squares × 13 classes
  + λ_rep · CE on Lichess games               replay against forgetting
critic: (V(s_k) − R̂_k)²                       separate optimiser, R̂ = GAE return
```

Sampling is restricted to legal moves, so no samples are wasted. Evaluation is greedy over the full
distribution, and an illegal top-1 move is penalised through `λ_leg`.

## Reward

Stockfish potential from our side, when we are to move:

```
Φ(s) = 2 · p_win(s) − 1 = tanh(cp · ln10 / 800),   p_win = 1 / (1 + 10^(−cp/400))
```

| end of game | reward R |
|---|---|
| win | +1 |
| loss | −1 |
| draw (repetition, stalemate, 50 moves, max plies) | `−c_draw · Φ(s_end)` |

A draw while Stockfish says we are ahead is bad, a draw from a lost position is a save. `c_draw = 0.3`.

Intermediate rewards in the form of potential-based shaping (Ng et al., 1999), `r_k = α (Φ(s_{k+1}) − Φ(s_k))`,
telescope to `R − α Φ(s_0)` with γ = 1 and give the same advantages as a critic initialised at Φ. In practice
Φ turned out to predict our model's results poorly, so the final runs use only the terminal reward and let the
critic learn from outcomes.

## Opponent pool

| opponent | share | purpose |
|---|---|---|
| engine L1 | 0.25 | part A |
| engine L2 | 0.20 | part A |
| engine L3 | 0.15 | part A (slowest) |
| base model, greedy | 0.25 | part B: the tournament is full of base-model variants |
| our snapshots (every 10 iterations), greedy | 0.15 | part B: against our own exploits |

## Final hyperparameters (submitted run)

| | value | | value |
|---|---|---|---|
| games / iteration | 1024 | policy lr | 1e-5 (AdamW, grad clip 1.0) |
| PPO epochs | 3 | critic lr | 1e-3 |
| minibatch | 64 games | ε (clip) | 0.2 |
| γ, λ (GAE) | 1.0, 0.95 | β_KL | 0.3 |
| T (sampling) | 0.5 | λ_leg, λ_rep | 0.5, 0.25 |
| λ_brd | 0.1 | c_draw | 0.3 |
| Stockfish nodes | 2000 | early stop | approx. KL > 1.5 × 0.03 |
| critic warm-up | 2 iterations | | |

## Glossary: PPO concept → code

| concept | meaning here | code |
|---|---|---|
| policy π_θ | ChessGPT: probability of each move given the history | `chess_hw.ChessGPT`, `rl/ppo.py: masked_logp` |
| rollout | games the current policy plays by sampling | `rl/rollout.py: play_game, RolloutPool` |
| state s_k | the k-th position where we are to move | `game["our_plies"]` |
| action a_k | the move we played in s_k | the next move id in the game |
| potential Φ | Stockfish evaluation in [−1, 1] | `rl/board.py: phi_from_cp`, `rl/rollout.py` |
| critic V(s) | expected result from s_k | `rl/heads.py: Critic` |
| TD error δ_k | r_k + V(s_{k+1}) − V(s_k): was the move better than expected | `rl/ppo.py: gae` |
| terminal reward R | win / loss / draw penalty | `rl/ppo.py: terminal_reward` |
| advantage A_k (GAE) | λ-weighted sum of future δ | `rl/ppo.py: gae` |
| ratio π_θ / π_old | how much a move's probability changed since the rollout | `rl/ppo.py: Learner` |
| clip ε | the ratio is clipped to [1−ε, 1+ε] | `rl/ppo.py: Learner` |
| KL to π_ref | penalty for drifting from the base model (protects Elo) | `rl/ppo.py: Learner` |
| board map | auxiliary head predicting each square's content | `rl/heads.py: BoardHead` |
