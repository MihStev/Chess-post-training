# Experiment log

All numbers are greedy games played with the official rules (`chess_hw/play.py`, `chess_hw/match.py`).

## Task and grading

The model is a 946,816-parameter GPT (4 layers, 128 dims) that reads `[BOS] m1 ... mk` in UCI and plays its
top-1 move (falling back to the 2nd and 3rd candidates, then to a random legal move). Only the weights are
submitted.

The grade formula, reconstructed from the published preliminary table:

- **Part A (0.5):** `P = (S1 + S2 + S3) / 3`, the mean score against engine levels 1-3 (level 0 does not count).
  `A = 0.5 * clip((P - 0.088) / (0.8 * (0.184 - 0.088)), 0, 1)`, so full marks need P >= ~0.165.
- **Part B (0.5):** Elo in a round-robin tournament of all submissions (base model = 1000).
  `B = 0.5 * clip((Elo - 900) / 140, 0, 1)`, so full marks need Elo >= ~1040.

As a rule of thumb, +0.01 P is worth about 0.065 grade points and +10 Elo about 0.036.

## Evaluation protocol

- **P:** `scripts/eval_multi.py`, 50 openings x 2 colours x 3 seeds = 300 games per level, with standard error.
- **Elo:** `scripts/league.py`, a round-robin league (base model included, 100 openings x 2 colours per pair),
  Bradley-Terry fit with the base model fixed at 1000. Pair results are cached.
- **Selection bias.** Most checkpoints were selected on seeds 100-102. The final comparisons below re-measure
  on unseen seeds (200-202, 300-302) and unseen league openings, which matters: the submitted model scores
  P 0.134 on its selection seeds but 0.112 / 0.128 on fresh ones. Part of the gap is seed difficulty (the base
  model drops from 0.094 to 0.074 on seeds 200-202) and part is winner's-curse selection.

## Phase A: Stockfish distillation (did not work)

**Method.** Stockfish 19 (10k nodes, MultiPV 5) as teacher. Soft targets `p_T(a) ∝ exp((cp(a) - cp_best) / tau)`
over the top-5 moves. Loss: `KL(p_T || p_theta) + 0.5 * (-log P(legal moves))` at every ply.

1. **A0 (offline):** 19,777 Lichess games the base model never saw (rows 940k-960k), 1.33M positions,
   3 epochs (lr 3e-4, tau 75).
2. **A1 (DAgger):** rounds of 3000 games of the model against the engine; Stockfish labels every position and the
   model is trained on the aggregated data plus Lichess replay.
3. **Overnight run (`distill/night.py`):** a 4-config sweep, then DAgger rounds 2-4 with the best config
   (lr 3e-4, tau 25) and a final evaluation.

| model | L0 | L1 | L2 | L3 | P | Elo vs base |
|---|---|---|---|---|---|---|
| base | 0.682 | 0.143 | 0.075 | 0.020 | 0.079 | 1000 |
| sweep lr3e-4 tau25 | 0.713 | 0.145 | 0.055 | 0.027 | 0.075 | 986 |
| dagger_round2 | 0.707 | 0.140 | 0.070 | 0.018 | 0.076 | 990 |
| dagger_round3 | 0.702 | 0.133 | 0.082 | 0.037 | 0.084 | 985 |
| dagger_round4 | 0.753 | 0.125 | 0.063 | 0.023 | 0.070 | 980 |

(Seeds 0, 2, 3; Elo from 500 games against the base model, about ±15.)

**Conclusions.**
- Distillation did not move P. The only gain is at level 0, which is not graded.
- Top-1 agreement with Stockfish stays at ~30% regardless of lr, tau, epochs or DAgger. A model that only sees the
  move history cannot imitate Stockfish; the bottleneck is representation, not hyperparameters.
- All distilled models lose slightly to the base model. About 80% of model-vs-model games are draws, mostly by
  threefold repetition, since both players are deterministic.

**Engineering notes.** `multiprocessing.Pool.join()` hung while Stockfish workers shut down, so results are
collected first and the pool is terminated. Inside containers PyTorch sees all host cores, so the thread count is
limited to the cgroup quota (`pipeline.limit_threads`).

## Phase B: PPO

Design: [PPO_DESIGN.md](PPO_DESIGN.md). Code: `rl/` (`python -m rl.selftest` checks the core pieces).
Hardware: one RTX 3060 for learning, 14 CPU workers for games and Stockfish, ~2.2 min per iteration of
1024 games.

Measured on seeds 100-102 and a league with n = 100 games per pair:

| run | method / key hyperparameters | P ± SE | L1/L2/L3 | Elo | grade est. |
|---|---|---|---|---|---|
| base | - | 0.094 ± 0.007 | 0.167/0.078/0.037 | 1000 | 0.40 |
| warm iter_0004 | legality + board map + Lichess replay, lr 2e-4, 4 rounds x 3000 games | 0.104 ± 0.007 | 0.175/0.093/0.043 | 961 | 0.32 |
| ppo_base_kl05 iter_0065 | PPO from base, β_KL 0.05, lr 2e-5, T 1.0, 512 games/iter | 0.102 ± 0.006 | 0.182/0.090/0.035 | 979 | 0.37 |
| ppo_base_kl30_T05 iter_0060 | PPO from base, β_KL 0.3, lr 1e-5, T 0.5, 1024 games/iter | 0.117 ± 0.007 | 0.222/0.082/0.048 | 995 | 0.53 |
| ppo_base_kl30_T05 iter_0075 | same, continued | 0.120 ± 0.007 | 0.220/0.098/0.042 | 997 | 0.55 |
| ppo_base_kl30_T05 iter_0100 | same, continued | 0.109 ± 0.007 | 0.183/0.090/0.055 | 995 | 0.48 |
| ppo_critic2_from75 iter_0035 | run 3: opponent-aware critic, from run 2 iter_0075, KL to base | 0.134 ± 0.007 | 0.260/0.082/0.062 | 989 | 0.62 |
| **ppo_critic2_from75 iter_0055** | same (**submitted**) | **0.134 ± 0.007** | 0.250/0.088/0.063 | **993** | **0.63** |
| ppo_critic2_from75 iter_0060 | same | 0.117 ± 0.007 | 0.217/0.097/0.037 | 995 | 0.53 |
| elo_cdraw10_from55 iter_0055 | Elo run: draw penalty 1.0, more model opponents | 0.124 ± 0.007 | 0.223/0.103/0.047 | 986 | 0.55 |
| antirep m1 | anti-repetition v1 (see below) | 0.116 ± 0.007 | 0.198/0.098/0.052 | 978 | 0.46 |

The grade estimates in this table use the selection seeds and are optimistic; see the fair comparison at the end.

**Warm start (no RL).** On-policy legality training plus the board-map head lowered random fallback moves from
3.1% to 2.0% (board-map accuracy 0.83 per square), but Elo fell to 961. Lichess cross-entropy did not get worse,
so the model did not forget chess; it changed its decisions in model-vs-model games. PPO therefore starts from
the base model with a 10x lower learning rate.

**Run 1 (`ppo_base_kl05`, 100 iterations).** Critic explained variance (EV) stayed at ~0 for the whole run, so
the advantages were mostly noise. P ~0.10 (within noise of the base), Elo ~977 (significantly below the base).
The policy drifted (KL to base ~0.15) without learning.

**Run 2 (`ppo_base_kl30_T05`, 100 iterations).** A stronger KL anchor (0.3), lower lr, T = 0.5 and 1024 games
per iteration keep Elo at the base level, and P rises to 0.117-0.120 by iterations 60-75, then plateaus. The
critic still has EV ~0, so the policy-gradient signal is mostly noise.

**Critic diagnosis** (2048 games of run 2 iter_0075, held out by game):
- The outcome depends mostly on the opponent: we lose 70% / 86% / 96% of games against L1 / L2 / L3, and draw
  80-89% against the base model and our snapshots. The per-opponent mean explains 43% of the outcome variance.
- Within one opponent, the Stockfish evaluation Φ barely predicts the outcome (correlation -0.14 to +0.05),
  because the model often cannot convert an advantage. A critic equal to Φ has EV -1.28.
- The old critic (64 squares + Φ, anchored at Φ) did not know the opponent and memorised games: train EV 0.62,
  held-out EV -0.12.
- A compact critic `tanh(MLP(opponent, Φ, ply, piece counts))`, starting from 0, reaches held-out EV 0.46 offline
  and 0.66-0.74 during training. Feeding it all 64 squares still overfits.

**Run 3 (`ppo_critic2_from75`, 60 iterations).** With the new critic, P rises to 0.122-0.134 while Elo stays at
989-999. iter_0055 was submitted.

**Draws.** In 600 greedy games of the submitted model against the base model: W 7.5%, D 86%, L 6.5%, and 84% of
the draws are repetitions. 21% of all games are drawn from a position where we are more than +200 cp ahead.
That makes repetition avoidance the obvious lever for Elo.

**Elo run (`elo_cdraw10_from55`, 60 iterations).** A higher penalty for drawing from a winning position and more
model opponents. It did not work: the repetition rate in training games did not drop (0.50 -> 0.52), Elo stayed
at 983-992 and P fell to 0.124. The draw penalty depends on Φ at the end, which predicts poorly what our model
can convert, and training samples at T = 0.5, so it rarely sees the greedy repetition loops.

## Anti-repetition v1: targeted fine-tune on won replays (did not work)

Code: `rl/branch.py`, `rl/antirep.py`.

- **Data.** 7200 official (greedy) games of the submitted model against 9 models and engine levels 1-3, on 300
  openings not used by any evaluation. A game that is not won is replayed with one rule: while Φ >= 0.35, a move
  that revisits a position, stalemates, or lets the opponent claim a repetition is replaced by the best-ranked
  safe move. python-chess declares the draw as soon as the side to move *can* make the third occurrence, so the
  opponent's replies have to be checked as well; without that, only 1 of 171 branches was won.
- The rule turns 1126 of 3179 "loopy" games into wins (90 new wins out of 600 games against the base model, with
  few new losses). Every deviation in a won replay becomes a label: 10,676 labels, ~10 per game.
- **Training.** Cross-entropy on the labels plus KL to the submitted model on all other positions and on Lichess
  games. Label accuracy is 0.54 on training games but 0.22 on games with new openings, and top-1 agreement with
  the submitted model elsewhere falls to 0.82-0.85.
- **Result.** League Elo 978 (submitted: 981), P 0.134 -> 0.116.
- **Why it failed.** A win needs about 10 consecutive correct deviations, and the model gets ~22% right on new
  positions (0.22^10 ≈ 0). Recognising a repeated position from a move list does not generalise for this
  small model; it learns specific games and changes other moves, so P drops.

## Anti-repetition v2: masked self-distillation (Elo up, P down)

Code: `rl/norep.py`.

- **Diagnosis of v1** on held-out positions: the v1 model still plays a dangerous move 63% of the time, the label
  move 25% and another safe move 11%. The bottleneck is detecting repetitions, not choosing the replacement.
- **Method.** For each of our positions, every legal move gets a danger level (2: revisits a position,
  stalemates, or lets the opponent claim a draw; 1: some reply revisits a position; 0: otherwise). The target
  is the submitted model's distribution; when Φ >= 0.35, moves more dangerous than the safest one are removed and
  the rest renormalised. Loss: KL(target || π) + Lichess KL + unlikelihood -log(1 - π(dangerous)) + a
  training-only repetition head. A second DAgger round used 7200 games of an intermediate model on 300 new
  openings.
- **Safe-move rate** on held-out positions where the move should change: 0.63 (submitted) -> 0.74-0.84.
- **The repetition head did not work:** 8% precision at 45% recall (only 2% of legal moves are dangerous).
  Without it (m7) results are slightly better.
- **Drift comes from the avoidance itself.** A control run with the KL terms only (m8) keeps top-1 agreement at
  0.99, while the avoidance runs fall to 0.84-0.91. The model generalises the rule into a broader habit (roughly
  "don't move a piece back"), which hurts against the engine, where retreats are often correct. Adding a third
  of engine games to each batch did not prevent this.

**Fair comparison** (fresh seeds and fresh league openings):

| model | setting | P seeds 200-202 | P seeds 300-302 | Elo league 8 | Elo league 9 | A+B (300-302, league 9) |
|---|---|---|---|---|---|---|
| **submitted** | run 3 iter_0055 | **0.112** | **0.128** | 982 | 980 | **0.55** |
| norep m1/step_03000 | lr 2e-5, weight 5, head | 0.108 | 0.108 | 986 | 994 | 0.47 |
| norep m3/step_08000 | lr 1e-5, weight 2, head + unlikelihood | 0.098 | - | 997 | - | - |
| norep m4/step_06000 | both rounds, lr 1e-5, 1/3 engine games | 0.094 | - | 998 | - | - |
| norep m5/step_03000 | both rounds, lr 2e-5, 1/3 engine games | 0.092 | - | 989 | - | - |
| norep m7/step_03000 | like m5, no head | - | 0.098 | - | 999 | 0.42 |

**Conclusion.** Elo rises consistently by +5 to +19 in every league (e.g. m3 wins 45% more greedy model-vs-model
games), but P drops by 0.01-0.03, which costs more than the Elo gains. No candidate beats the submitted model on
a fair measurement, so the submission stays run 3 iter_0055.
