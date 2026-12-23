#!/usr/bin/env bash
# One-click & hourly watch-mode deployer for publishing the highest-Elo NN model to GitHub Pages.
#
# Examples:
#   ./tools/deploy_season_champion.sh                 # 立即检查并发布当前 Elo #1 模型（增量更新）
#   ./tools/deploy_season_champion.sh --force         # 强制重新发布当前最强模型
#   ./tools/deploy_season_champion.sh --watch         # 后台常驻监听：每小时（默认 3600s）检查并发布当前最强权重
#   ./tools/deploy_season_champion.sh --full --force  # 全量重编 Godot + WASM + 模型并发布
#   ./tools/deploy_season_champion.sh --dry-run       # 演练检查，不推送
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHONPATH="$ROOT/core:$ROOT" exec "$ROOT/.venv/bin/python" "$ROOT/tools/deploy_season_champion.py" "$@"
