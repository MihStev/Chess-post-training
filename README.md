# Chess Post-Training with PPO

**Teaching a 1M-parameter chess language model to win more games against a search engine without getting
weaker against other models.**

A small GPT (946,816 parameters, 4 layers) was pre-trained on Lichess games to predict the next move. It only sees the
list of moves played so far (`e2e4 e7e5 g1f3 ...`) and never sees the board. At inference it plays its highest-scoring
legal move, with no search. This project post-trains its weights with reinforcement learning so that it beats a
small alpha-beta engine more often while keeping its strength against other models of the same kind.

This was a homework project for the LLM course 2026
([assignment](https://huggingface.co/spaces/nathanael-fijalkow/chess-post-training)). Only the weights could
change. The architecture, tokenizer and inference procedure were fixed.

## Results

| model | engine score P (levels 1-3) | Elo vs. models (base = 1000) |
|---|---|---|
| base model | 0.07 - 0.09 | 1000 |
| Stockfish distillation + DAgger | 0.07 - 0.08 | 980 - 986 |
| **PPO with opponent-aware critic (final)** | **0.11 - 0.13** | **980 - 993** |

PPO raised the engine score by 40-50% on the same seeds while keeping Elo at the base model's level. The ranges come from
independent evaluation seeds (300-600 games per engine level each) and several round-robin leagues.
The final weights are in [`work/submission/rl_critic2_iter0055/`](work/submission/rl_critic2_iter0055/).
The model is also on the Hugging Face Hub as
[Mihajlo-Stevanovic/chess-gpt-ppo](https://huggingface.co/Mihajlo-Stevanovic/chess-gpt-ppo), with a
self-contained loader (`ChessBot.from_pretrained()`).

## How it works

```
 ┌────────────── 14 CPU rollout workers ───────────────┐      ┌──────────── GPU learner ─────────────┐
 │ random book opening, random colour                   │      │ PPO-clip on the policy               │
 │ opponents: engine L1-L3, base model, own snapshots  │ ───► │ + KL to the base model  (keeps Elo)  │
 │ policy samples legal moves at temperature 0.5       │      │ + legality loss + Lichess replay     │
 │ Stockfish 19 evaluates every position (Φ)           │      │ + board-map head  (training only)    │
 └──────────────────────────────────────────────────────┘      │ critic: opponent, Φ, ply, material   │
                       1024 games / iteration                  └──────────────────────────────────────┘
```

- **Reward:** +1 for a win, −1 for a loss, and a penalty for a draw from a winning position (`−0.3 · Φ`).
- **KL anchor to the base model (β = 0.3).** This is what keeps tournament Elo from dropping. Weaker anchors
  improved the engine score but cost 20+ Elo.
- **Opponent-aware critic.** The value function is a small MLP over the opponent's identity, the Stockfish
  evaluation, the move number and the piece counts. The critic only exists during training, so it may see
  information the policy cannot.
- **Board-map head.** An auxiliary head, used only in training, predicts the content of all 64 squares from the
  hidden states. This pushes the model to keep an internal picture of the board.

## Key findings

1. **Distilling Stockfish does not work for this model.** Top-1 agreement with Stockfish stayed at ~30% across
   learning rates, temperatures and DAgger rounds, and the engine score did not move. A model that only sees moves
   cannot imitate a search engine.
2. **The critic was the bottleneck, and the reason was the missing opponent.** The opponent explains 43% of the
   variance in game outcomes. Within a single opponent, the Stockfish evaluation barely predicts the result,
   because the model often cannot convert an advantage. A critic with no information about the opponent had an
   explained variance of ~0. Adding the opponent raised it to ~0.7 and gave the best model.
3. **Most model-vs-model games are draws by repetition.** 86% of games against the base model are draws, and
   about a fifth of all games are drawn from a clearly winning position. Three attempts to fix this (a higher
   draw penalty, fine-tuning on replays that avoid repetition, masked self-distillation) raised Elo by up to
   +19, but always lowered the engine score by more than that gain was worth. The model learns a general
   "don't move back" habit instead of recognising repetitions.
4. **Selection bias is real.** The final checkpoint scored P = 0.134 on the seeds it was selected on, but
   0.112-0.128 on fresh seeds. All final comparisons use unseen seeds and unseen league openings.

The full experiment log with every run is in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). The design,
loss and hyperparameters are in [docs/PPO_DESIGN.md](docs/PPO_DESIGN.md), and the short write-up is in
[WRITEUP.md](WRITEUP.md).

## Repository layout

```
rl/                 PPO: rollout workers, learner, critic and board-map heads, training CLI, self-test,
                    anti-repetition experiments (branch.py, antirep.py, norep.py)
distill/            Stockfish labelling, distillation and DAgger, head-to-head matches
scripts/            multi-seed engine evaluation, round-robin Elo league, grade estimate
docs/               experiment log and PPO design
work/submission/    final weights
chess_hw/, base_model/, evaluate.py, submit.py, examples/
                    provided by the course (model, tokenizer, inference, engine, evaluation), unchanged
```

## Quick start

```bash
git lfs install
git clone https://github.com/MihStev/Chess-post-training.git && cd Chess-post-training
uv sync
uv run evaluate.py --model work/submission/rl_critic2_iter0055 --levels 1 2 3 --n_openings 20 --workers 8
```

To train, you need a CUDA build of PyTorch, Stockfish and the labelled Lichess replay data. All three are
covered in [SETUP.md](SETUP.md). The two PPO runs behind the final model:

```bash
python -m rl.selftest
python -m rl.cli --run ppo_base_kl30_T05 --init base_model --iters 75 --games 1024 \
    --beta_kl 0.3 --lr 1e-5 --temperature 0.5 --critic_lr 1e-4 --workers 14
python -m rl.cli --run ppo_critic2_from75 --init work/rl/ppo_base_kl30_T05/iter_0075 --ref base_model \
    --iters 60 --games 1024 --beta_kl 0.3 --lr 1e-5 --temperature 0.5 --workers 14
python scripts/eval_multi.py --models work/rl/ppo_critic2_from75/iter_0055 --seeds 300 301 302
python scripts/league.py --models work/rl/ppo_critic2_from75/iter_0055 --n 100
```

Training took about 5 hours on one RTX 3060 and a 16-core CPU. The first run used an earlier critic design,
so it is not reproduced exactly.

## Acknowledgements

The task, base model, `chess_hw` package and evaluation scripts are from the course homework by
Nathanaël Fijalkow. Data: [Lichess](https://lichess.org) games via
[`dlouapre/lichess_2025-01_1M`](https://huggingface.co/datasets/dlouapre/lichess_2025-01_1M).
Evaluation and labels: [Stockfish](https://stockfishchess.org).

## License

MIT, see [LICENSE](LICENSE).
