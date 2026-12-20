#!/bin/zsh
# 训练入口：caffeinate 防系统睡眠，日志落 <runs目录>/train.log
# 用法: ./run_train.sh [小时数] [runs目录名] [额外参数...]
#   ./run_train.sh 2 runs/run6 --hidden 512   # 加宽实验，独立目录从零训
#   ./run_train.sh 8                          # 默认 runs/，有 ckpt_latest 则续训
cd "$(dirname "$0")"
HOURS="${1:-8}"
RUNDIR="${2:-runs}"
if [ $# -ge 2 ]; then shift 2; else shift $#; fi
mkdir -p "$RUNDIR"
ARGS=(--hours "$HOURS" --workers 4 --games-per-iter 16 --eval-every 10 --runs-dir "$RUNDIR" "$@")
if [ -f "$RUNDIR/ckpt_latest.pt" ]; then ARGS+=(--resume "$RUNDIR/ckpt_latest.pt"); fi
echo "[train] start $(date) hours=$HOURS args=${ARGS[*]}" >> "$RUNDIR/train.log"
PYTHONPATH= caffeinate -i .venv/bin/python -u rl/ppo.py "${ARGS[@]}" >> "$RUNDIR/train.log" 2>&1
echo "[train] end $(date)" >> "$RUNDIR/train.log"