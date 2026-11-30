# Chess post-training: PPO for a 1M-parameter chess language model

Post-training a small GPT-style chess model (946,816 parameters, 4 layers) so that it plays stronger chess,
for the LLM course 2026 homework ([original assignment](https://huggingface.co/spaces/nathanael-fijalkow/chess-post-training)).

The model reads the game as a list of UCI moves (`[BOS] e2e4 e7e5 g1f3 ...`), never sees the board, and plays its
top-scoring legal move greedily. Only the weights may change; architecture, tokenizer and inference are fixed.
The grade combines the score against a small alpha-beta engine (levels 1-3) and Elo in a tournament between
all submitted models.

## Results

| model | P (engine L1-L3) | Elo (base = 1000) |
|---|---|---|
| base model | 0.07-0.09 | 1000 |
| Phase A: Stockfish distillation + DAgger | 0.07-0.08 | 980-986 |
| **Phase B: PPO with opponent-aware critic (submitted)** | **0.11-0.13** | **980-993** |

Ranges cover several evaluation seeds (300-600 games per engine level each) and several league runs.
The submitted weights are in [`work/submission/rl_critic2_iter0055/`](work/submission/rl_critic2_iter0055/).

## Approach

```
Phase A  Lichess games ──Stockfish soft labels (top-5)──► distillation + DAgger           ✗ P flat, Elo down
Phase B  PPO
   rollout: 14 CPU workers play 1024 games per iteration
            opponents: engine L1-L3, base model, own snapshots
            Stockfish 19 (2000 nodes) evaluates positions for the critic and the draw penalty
   learner (RTX 3060):
      policy ChessGPT ── PPO-clip + KL to base (β 0.3) + legality loss + Lichess replay
        └─ board-map head (training only): predicts all 64 squares → internal board state
      critic (training only): opponent, Φ, move number, piece counts → V(s)
   reward: +1 win, −1 loss, draw −c·Φ(end)
```

1. **Stockfish distillation (did not work).** Top-1 agreement with Stockfish stays at ~30% and P does not move:
   a model that only sees moves cannot imitate a search engine.
2. **PPO with a weak KL anchor.** The policy drifts away from the base model and loses Elo.
3. **Strong KL anchor (β 0.3), lower lr, T 0.5.** Elo is preserved, P improves, then plateaus.
4. **Critic diagnosis.** The critic did not know who it was playing, yet the opponent explains 43% of the outcome
   variance, and the Stockfish evaluation barely predicts results within an opponent. A compact,
   opponent-aware critic raised explained variance from ~0 to ~0.7 and gave the submitted model.
5. **Elo experiments (did not beat the submission).** Most model-vs-model games end in threefold repetition, often
   from winning positions. A higher draw penalty, fine-tuning on replays that avoid repetitions, and masked
   self-distillation that removes repeating moves all raised Elo by up to +19, but lowered P by more than that
   was worth.

Details: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) (every run with numbers and conclusions) and
[docs/PPO_DESIGN.md](docs/PPO_DESIGN.md) (architecture, loss, reward, hyperparameters).
The submitted write-up is [WRITEUP.md](WRITEUP.md).

## Repository layout

| path | contents |
|---|---|
| `chess_hw/`, `evaluate.py`, `submit.py`, `base_model/`, `examples/` | course-provided package, evaluation, submission and base weights (unchanged) |
| `rl/` | Phase B: `rollout.py` (parallel games + Stockfish Φ), `ppo.py` (GAE, PPO learner, losses), `heads.py` (critic, board map), `cli.py` (resumable training), `selftest.py`; `branch.py`, `antirep.py`, `norep.py` (anti-repetition experiments) |
| `distill/` | Phase A: Stockfish labelling, distillation, DAgger, head-to-head matches |
| `scripts/` | `eval_multi.py` (engine score over several seeds), `league.py` (round-robin Elo, Bradley-Terry), `grade.py` / `grading.py` (grade estimate) |
| `work/submission/` | submitted weights |

## Reproduction

Setup (uv, CUDA PyTorch, Stockfish, Lichess data): [SETUP.md](SETUP.md).

```bash
python -m rl.selftest
python -m distill.pipeline label --n_games 20000 --workers 14        # Lichess replay data -> work/a0/lichess
python -m rl.cli --run ppo_base_kl30_T05 --init base_model --iters 75 --games 1024 \
    --beta_kl 0.3 --lr 1e-5 --temperature 0.5 --critic_lr 1e-4 --workers 14
python -m rl.cli --run ppo_critic2_from75 --init work/rl/ppo_base_kl30_T05/iter_0075 --ref base_model \
    --iters 60 --games 1024 --beta_kl 0.3 --lr 1e-5 --temperature 0.5 --workers 14
python scripts/eval_multi.py --models work/rl/ppo_critic2_from75/iter_0055 --seeds 300 301 302 --n_openings 50
python scripts/league.py --models work/rl/ppo_critic2_from75/iter_0055 --n 100
```

The first PPO run used an earlier critic (64 squares, anchored at Φ) that has since been replaced, so the first
command does not reproduce it exactly.

## Acknowledgements

The task, the base model, the `chess_hw` package, the evaluation and submission scripts are from the course
homework by Nathanaël Fijalkow. Pre-training and replay data: [Lichess](https://lichess.org) games via
[`dlouapre/lichess_2025-01_1M`](https://huggingface.co/datasets/dlouapre/lichess_2025-01_1M).
Teacher and evaluator: [Stockfish](https://stockfishchess.org).

## License

MIT, see [LICENSE](LICENSE).
