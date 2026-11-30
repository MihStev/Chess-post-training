# Setup (Windows or Linux, NVIDIA GPU)

## 1. Prerequisites

- **Git + Git LFS** (weights `*.safetensors` and data `*.pkl` are stored in LFS): https://git-lfs.com
- **uv**:
  - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
  - Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- **NVIDIA driver** (check with `nvidia-smi`). The CUDA toolkit is not needed; PyTorch ships its own runtime.

## 2. Clone

```bash
git lfs install
git clone https://github.com/MihStev/Chess-post-training.git
cd Chess-post-training
git lfs pull
```

Check that LFS worked: `base_model/model.safetensors` must be ~3.7 MB, not ~130 bytes.

## 3. Python environment

```bash
uv sync                           # creates .venv from uv.lock (Python >= 3.10)
```

`uv sync` installs the CPU build of PyTorch on Windows; replace it with a CUDA build:

```bash
uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu126
uv pip install pyarrow            # reads the Lichess parquet file
```

Check:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"      # Linux
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"  # Windows
```

After replacing torch, do not use plain `uv run ...`: it re-syncs the environment with `uv.lock` and restores the
CPU build. Call the venv Python directly or use `uv run --no-sync ...`. Below, `python` means the venv Python.

## 4. Stockfish

```bash
python -m distill.get_stockfish   # downloads the official Stockfish 19 into tools/stockfish/
```

`distill/teacher.py` finds it automatically, or set the `STOCKFISH` environment variable to the binary.

## 5. Lichess data

The PPO runs replay Stockfish-labelled Lichess games from `work/a0/lichess` (rows 940k-960k of the dataset,
which the base model never saw):

```bash
curl -L -o work/data/train-00001.parquet https://huggingface.co/datasets/dlouapre/lichess_2025-01_1M/resolve/main/data/train-00001-of-00002.parquet
python -m distill.pipeline label --n_games 20000 --workers 14
```

## 6. Smoke test (~5 min)

```bash
python -m rl.selftest
python evaluate.py --model work/submission/rl_critic2_iter0055 --levels 0 1 2 3 --n_openings 10 --workers 8
python -m distill.h2h --models work/submission/rl_critic2_iter0055 --n 20 --workers 8   # match vs the base model
```

Set `--workers` to (CPU cores − 2). Games and Stockfish run on the CPU; only training uses the GPU.

## 7. Main commands

| task | command |
|---|---|
| engine evaluation (official protocol) | `python evaluate.py --model <dir> --levels 0 1 2 3 --n_openings 50 --seed 1 --workers N` |
| engine score over several seeds, with SE | `python scripts/eval_multi.py --models <dir> ... --seeds 300 301 302 --n_openings 50` |
| round-robin league Elo | `python scripts/league.py --models <dir> ... --n 100` |
| grade estimate | `python scripts/grade.py` |
| PPO training (resumable) | `python -m rl.cli --run <name> --init <dir> --iters N --games 1024 --workers N` |
| Stockfish labelling of Lichess games | `python -m distill.pipeline label --n_games 20000 --workers N` |
| distillation training | `python -m distill.pipeline train --data work/a0/lichess ... --out <dir>` |
| DAgger rounds | `python -m distill.pipeline dagger --init <dir> --rounds 4 --games 3000 --workers N` |
| anti-repetition data and training | `python -m rl.antirep gen ...`, `python -m rl.norep annotate ...`, `python -m rl.norep train ...` |

Training runs write to `work/` (ignored by git): `work/rl/<run>/progress.txt` (log), `state.json` (metric
history) and `iter_XXXX/` checkpoints.
