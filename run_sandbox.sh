#!/bin/zsh
# 六角格移动路径调试沙盒启动脚本
set -e
cd "$(dirname "$0")"

GODOT=""
for c in /usr/local/bin/godot /Applications/Godot.app/Contents/MacOS/Godot; do
  if [[ -x "$c" ]]; then GODOT="$c"; break; fi
done
if [[ -z "$GODOT" ]] && command -v godot >/dev/null; then GODOT="$(command -v godot)"; fi
if [[ -z "$GODOT" ]]; then
  echo "未找到 Godot 4.x" >&2
  exit 1
fi

exec "$GODOT" --path godot res://hex_path_sandbox.tscn "$@"
