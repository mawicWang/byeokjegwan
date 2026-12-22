#!/usr/bin/env bash
# One-click & watch-mode deployer for publishing each Elo league season champion to GitHub Pages.
#
# Examples:
#   ./tools/deploy_season_champion.sh                 # 立即检查并发布最新赛季棋王（增量更新，约 15 秒）
#   ./tools/deploy_season_champion.sh --force         # 强制重新发布当前赛季棋王
#   ./tools/deploy_season_champion.sh --watch         # 后台常驻监听：每当新赛季开始自动发布上一季棋王
#   ./tools/deploy_season_champion.sh --full --force  # 全量重编 Godot + WASM + 模型并发布
#   ./tools/deploy_season_champion.sh --dry-run       # 演练检查，不推送
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHONPATH="$ROOT/core:$ROOT" exec "$ROOT/.venv/bin/python" "$ROOT/tools/deploy_season_champion.py" "$@"
