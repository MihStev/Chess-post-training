#!/usr/bin/env bash
# One-time setup on an Onyxia service (jupyter-pytorch-gpu / vscode-pytorch-gpu, Linux).
# Usage, from the folder where distill_bundle.zip was uploaded:
#     bash onyxia_setup.sh            # clones the repo, unpacks our code, installs deps + Stockfish
# Then:
#     cd ~/work/chess-post-training
#     python -m distill.pipeline label --workers <cores printed at the end> --n_games 20000
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${DEST:-$HOME/work/chess-post-training}"

# 1. homework repository (code + base weights, via git-lfs or the HF CLI)
if [ ! -d "$DEST" ]; then
  if command -v git-lfs >/dev/null 2>&1 || git lfs version >/dev/null 2>&1; then
    git lfs install
    git clone https://huggingface.co/spaces/nathanael-fijalkow/chess-post-training "$DEST"
  else
    pip install -q "huggingface_hub[cli]"
    hf download nathanael-fijalkow/chess-post-training --repo-type space --local-dir "$DEST"
  fi
fi

# 2. our distillation code (+ optional already-labelled data)
python -m zipfile -e "$HERE/distill_bundle.zip" "$DEST"   # (unzip may be missing in the image)

# 3. python deps (torch is already in the pytorch image)
pip install -q "chess==1.11.2" safetensors pyarrow tqdm

# 4. Lichess shard with games 500k..1M (the base model saw games < 940k)
mkdir -p "$DEST/work/data"
if [ ! -f "$DEST/work/data/train-00001.parquet" ]; then
  curl -sL -o "$DEST/work/data/train-00001.parquet" \
    "https://huggingface.co/datasets/dlouapre/lichess_2025-01_1M/resolve/main/data/train-00001-of-00002.parquet"
fi

# 5. Stockfish 19 (official release, Linux x86-64)
mkdir -p "$DEST/tools/stockfish"
if [ ! -x "$DEST/tools/stockfish/stockfish" ]; then
  curl -sL -o /tmp/sf.tar.gz \
    "https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz"
  tar -xzf /tmp/sf.tar.gz -C /tmp
  cp "$(find /tmp/stockfish -type f -name 'stockfish-*' | head -1)" "$DEST/tools/stockfish/stockfish"
  chmod +x "$DEST/tools/stockfish/stockfish"
fi

cd "$DEST"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
# nproc shows the host's cores; the real limit of the container is in the cgroup
if [ -f /sys/fs/cgroup/cpu.max ]; then
  read -r q p < /sys/fs/cgroup/cpu.max
  [ "$q" != "max" ] && echo "container CPU limit: $((q / p)) cores  -> use --workers $((q / p))"
fi
echo "nproc (host): $(nproc)"
echo "setup done in $DEST"
