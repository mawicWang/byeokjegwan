#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
/usr/bin/clang++ -O3 -std=c++17 -Wall -Wextra -shared -fPIC \
    "$DIR/mcts_fast.cpp" -o "$DIR/libbjg_mcts.dylib"
echo "Built $DIR/libbjg_mcts.dylib"
