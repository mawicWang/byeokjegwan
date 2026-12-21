#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$(cd "$DIR/.." && pwd)/data"
mkdir -p "$OUT_DIR"

em++ -O3 -std=c++17 \
  "$DIR/bjg_wasm.cpp" \
  -o "$OUT_DIR/bjg_fast.js" \
  -sMODULARIZE=1 \
  -sEXPORT_NAME=createBJGFast \
  -sENVIRONMENT=web,worker \
  -sALLOW_MEMORY_GROWTH=1 \
  -sINITIAL_MEMORY=16777216 \
  -sEXPORTED_FUNCTIONS='["_malloc","_free","_bjg_state_size","_bjg_obs_len","_bjg_init","_bjg_reset","_bjg_clone","_bjg_is_terminal","_bjg_is_chance_node","_bjg_current_player","_bjg_returns","_bjg_legal_actions","_bjg_chance_outcomes","_bjg_apply_action","_bjg_observation_tensor","_bjg_get_state_summary","_bjg_get_raw_bytes","_bjg_set_raw_bytes","_bjg_get_unit_stats"]' \
  -sEXPORTED_RUNTIME_METHODS='["HEAP8","HEAPU8","HEAP32","HEAPF32","HEAPF64"]'

ls -lh "$OUT_DIR/bjg_fast.js" "$OUT_DIR/bjg_fast.wasm"
