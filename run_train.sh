#!/bin/zsh
# 碧蹄馆 · AlphaZero 训练入口（OpenSpiel MCTS + PyTorch Hex-ResNet）
# 用法:
#   ./run_train.sh                          # 默认写入 runs_az/main，有 checkpoint.pt 自动续训
#   ./run_train.sh runs_az/exp1 --iters 500 # 指定目录和额外参数
set -e
cd "$(dirname "$0")"

RUNDIR="${1:-runs_az/v2}"
if [ $# -ge 1 ]; then shift 1; fi
mkdir -p "$RUNDIR"

ARGS=(
  --iters 1000
  --games-per-iter 128
  --sims 128
  --fast-sims 48
  --fast-prob 0.65
  --eval-sims 128
  --steps-per-iter 128
  --batch 128
  --lr 1e-4
  --train-device auto
  --batched-mps
  --batch-games 32
  --opp-prob 0.35
  --pfsp
  --buffer 60000
  --min-buffer 8000
  --eval-every 15
  --eval-games 20
  --checkpoint-every 3
  --snapshot-every 3
  --workers 4
  --out "$RUNDIR"
  "$@"
)

if [ -f "$RUNDIR/checkpoint.pt" ]; then
  ARGS+=(--resume "$RUNDIR/checkpoint.pt")
fi

echo "[az_train] start $(date) dir=$RUNDIR args=${ARGS[*]}" >> "$RUNDIR/train.log"
PYTHONPATH= caffeinate -is .venv/bin/python -u rl/az_train.py "${ARGS[@]}" >> "$RUNDIR/train.log" 2>&1
echo "[az_train] end $(date)" >> "$RUNDIR/train.log"
