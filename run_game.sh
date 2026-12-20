#!/bin/zsh
# 碧蹄馆 · 一键启动（Godot UI 会自动拉起 Python 核心服务）
set -e
cd "$(dirname "$0")"

GODOT=""
for c in /usr/local/bin/godot /Applications/Godot.app/Contents/MacOS/Godot; do
  if [[ -x "$c" ]]; then GODOT="$c"; break; fi
done
if [[ -z "$GODOT" ]] && command -v godot >/dev/null; then GODOT="$(command -v godot)"; fi
if [[ -z "$GODOT" ]]; then
  echo "未找到 Godot 4.x，可执行文件请安装后重试" >&2
  exit 1
fi

exec "$GODOT" --path godot "$@"