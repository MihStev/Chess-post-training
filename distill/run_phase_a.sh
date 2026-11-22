#!/usr/bin/env bash
# Whole phase A (A0 label + train, A1 DAgger rounds, final eval), detached from the browser:
#     cd ~/work/chess-post-training
#     nohup bash distill/run_phase_a.sh 30 > work/logs/phase_a.log 2>&1 &
#     tail -f work/logs/phase_a.log           # watch (Ctrl+C only stops watching)
# Argument: number of workers (= CPU cores of the service). Every step is resumable:
# re-running the script skips the data that is already there.
set -euo pipefail
W="${1:-16}"
cd "$(dirname "$0")/.."
mkdir -p work/logs

echo "=== A0: label Lichess ($(date))"
python -u -m distill.pipeline label --workers "$W" --n_games 20000 --nodes 10000

echo "=== A0: train ($(date))"
if [ ! -f work/a0/model/model.safetensors ]; then
  python -u -m distill.pipeline train --workers "$W" --epochs 3 --eval_openings 20
fi

echo "=== A1: DAgger ($(date))"
python -u -m distill.pipeline dagger --workers "$W" --rounds 4 --games 3000 --eval_openings 20

echo "=== final eval ($(date))"
for s in 0 1 2; do
  python -u evaluate.py --model work/a1/round3 --levels 0 1 2 3 --n_openings 50 --workers "$W" \
    --seed "$s" --out "work/results/a1_round3_seed$s.json" | tail -9
done
echo "=== done ($(date))"
