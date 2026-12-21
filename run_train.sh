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
  --games-per-iter 8
  --sims 128
  --eval-sims 128
  --steps-per-iter 32
  --batch 128
  --lr 5e-4
  --opp-prob 0.35
  --buffer 60000
  --eval-every 20
  --eval-games 20
  --checkpoint-every 10
  --workers 8
  --out "$RUNDIR"
  "$@"
)

if [ -f "$RUNDIR/checkpoint.pt" ]; then
  ARGS+=(--resume "$RUNDIR/checkpoint.pt")
fi

echo "[az_train] start $(date) dir=$RUNDIR args=${ARGS[*]}" >> "$RUNDIR/train.log"
PYTHONPATH= caffeinate -is .venv/bin/python -u rl/az_train.py "${ARGS[@]}" >> "$RUNDIR/train.log" 2>&1
echo "[az_train] end $(date)" >> "$RUNDIR/train.log"
