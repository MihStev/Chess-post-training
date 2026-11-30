# Write-up

## Summary
I first tried supervised distillation from Stockfish, which gave a worse model than the base. I then switched
to reinforcement learning with PPO, keeping the model close to the base model with a KL penalty so that Elo
would not drop, while training it to win more games against engine levels 1-3.

## Method
- Distillation (did not work): Stockfish labelled positions from about 20k Lichess games (soft targets over
  its top-5 moves), then DAgger rounds on games the model played against the engine. I fine-tuned on these
  move targets, but the model did not improve on levels 1-3 and lost slightly against the base model.
- PPO: the state is the move history (the policy only sees moves), the action is the next legal move, and the
  reward comes at the end of the game (+1 win, -1 loss, about 0 for a draw). Opponents are engine levels 1-3,
  the base model and older snapshots of my model. A KL penalty to the base model is part of the loss so the
  weights do not change too much and Elo stays the same.
- Critic: at first the critic could not predict the outcome. It did not know which opponent it was playing,
  and the Stockfish evaluation alone did not help, because my model often cannot convert an advantage into a
  win. I changed the critic to start from zero and learn from game outcomes. Its inputs are now the opponent,
  the Stockfish evaluation, the move number and the number of pieces of each type.
- Board map: an auxiliary head, used only during training, learns to predict what is on each of the 64
  squares. This way the model keeps a small internal map of the board even though it only sees the list of
  moves. There is also a loss that pushes probability away from illegal moves.
- Compute: one RTX 3060 for learning and 14 CPU workers for playing games, about 5 hours of PPO.

## Results (my own evaluation)
P (levels 1-3) went from about 0.07-0.09 for the base model to about 0.11-0.13, depending on the evaluation
seeds; Elo against the base model stayed about the same (980-993 vs 1000).

## What did not work
Stockfish distillation; PPO with a weak KL penalty (Elo dropped); a critic that saw the full board but not
the opponent (it memorised games instead of predicting outcomes).
