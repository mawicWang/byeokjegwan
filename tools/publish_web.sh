#!/usr/bin/env bash
# End-to-end build script for GitHub Pages (Godot 4 Web + WASM + Elo #1 ONNX model)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$ROOT/web/dist"
DATA="$ROOT/web/data"

echo "[1/4] Exporting Elo #1 neural network model to ONNX..."
PYTHONPATH="$ROOT/core:$ROOT" "$ROOT/.venv/bin/python" "$ROOT/tools/export_web_model.py" \
  --out "$DATA"

echo "[2/4] Building WebAssembly rule engine (single-threaded, no COOP/COEP needed)..."
bash "$ROOT/web/wasm/build_wasm.sh"

echo "[3/4] Exporting Godot 4 Web build..."
mkdir -p "$DIST"
godot --headless --path "$ROOT/godot" --export-release "Web" "$DIST/index.html"

echo "[4/4] Assembling static site bundle in $DIST..."
cp "$ROOT/web/bjg_bridge.js" "$DIST/bjg_bridge.js"
rm -rf "$DIST/data"
cp -R "$DATA" "$DIST/data"
touch "$DIST/.nojekyll"

echo "Done! Static bundle ready at: $DIST"
ls -lh "$DIST" "$DIST/data"
