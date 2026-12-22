#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP="$DIR/libbjg_mcts.dylib.tmp.$$"
trap 'rm -f "$TMP"' EXIT
/usr/bin/clang++ -O3 -std=c++17 -Wall -Wextra -shared -fPIC \
    "$DIR/mcts_fast.cpp" -o "$TMP"
mv -f "$TMP" "$DIR/libbjg_mcts.dylib"
echo "Built $DIR/libbjg_mcts.dylib"
