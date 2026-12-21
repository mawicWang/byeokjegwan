#!/usr/bin/env python3
"""Offline Pure-Math Ridge Regression for 48-Cell Hex PST + Local Formation Pattern Table.

ZERO NEURAL NETWORKS:
- Collects labeled states from fast high-level pure-algorithm games (FortressStar, BlitzAssassin_v2, AsymKing_v1).
- Fits closed-form Ridge Regression (X^T X + lambda I)^(-1) X^T y for:
  - 48-cell JP Infantry PST (48 floats)
  - 48-cell MING Cavalry/Army PST (48 floats)
  - 6 explicit 2-3 unit local geometric formation patterns:
    1) Dual high-ground anchor (小丸山 + 望客岘 held simultaneously)
    2) Star-7 triangle control (>=2 units in Star-7)
    3) General escort screen (friendly unit adjacent to own general)
    4) Disrupted enemy general pincer (>=2 own units adjacent to disrupted enemy general)
    5) Mutual flank-pinning wall (own unit adjacent to both ally & enemy touching that ally)
    6) Creek-bridge choke control (holding (2,1) or (2,0) bridgehead)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

from bjg_core import hex as H  # noqa: E402
from bjg_core.state import DISRUPTED, JP, MING, ONBOARD, PH_ACT  # noqa: E402
from rl.bjg_spiel import load_game  # noqa: E402
from rl.bots._common import KEY_GENERALS, STAR  # noqa: E402
from rl.bots._search_core import CELL_TO_IDX, N_CELLS  # noqa: E402
from tools.bot_bench import load_bot_spec  # noqa: E402

XIAOWAN = frozenset({(1, 1), (1, 2)})
WANGKE = frozenset({(3, 1), (3, 2), (4, 1), (4, 2)})
BRIDGEHEAD = frozenset({(2, 0), (2, 1)})
N_PATTERNS = 6
N_DIM = N_CELLS * 2 + N_PATTERNS  # 48 JP PST + 48 MING PST + 6 formation patterns


def extract_pst_and_patterns(gm) -> np.ndarray:
    """Extract 102-dim pure-linear PST + formation-pattern vector (JP perspective)."""
    v = np.zeros(N_DIM, dtype=np.float64)
    jp_on = gm.onboard(JP)
    mg_on = gm.onboard(MING)

    jp_xw = jp_wk = mg_xw = mg_wk = 0
    jp_s7 = mg_s7 = jp_br = mg_br = 0

    for u in jp_on:
        ci = CELL_TO_IDX[u.cell]
        v[ci] += 1.0
        if u.cell in XIAOWAN:
            jp_xw += 1
        if u.cell in WANGKE:
            jp_wk += 1
        if H.distance(u.cell, STAR) <= 1:
            jp_s7 += 1
        if u.cell in BRIDGEHEAD:
            jp_br += 1

    for u in mg_on:
        ci = CELL_TO_IDX[u.cell]
        v[N_CELLS + ci] -= 1.0  # negative = MING occupying cell hurts JP
        if u.cell in XIAOWAN:
            mg_xw += 1
        if u.cell in WANGKE:
            mg_wk += 1
        if H.distance(u.cell, STAR) <= 1:
            mg_s7 += 1
        if u.cell in BRIDGEHEAD:
            mg_br += 1

    off = N_CELLS * 2
    # Pattern 0: Dual high-ground anchor (holding BOTH 小丸山 and 望客岘)
    v[off + 0] = (1.0 if (jp_xw > 0 and jp_wk > 0) else 0.0) - (1.0 if (mg_xw > 0 and mg_wk > 0) else 0.0)
    # Pattern 1: Star-7 multi-unit triangle control
    v[off + 1] = (1.0 if jp_s7 >= 2 else 0.0) - (1.0 if mg_s7 >= 2 else 0.0)
    # Pattern 2: General escort screen
    jp_esc = sum(1 for u in jp_on if u.uid in KEY_GENERALS for f in jp_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1)
    mg_esc = sum(1 for u in mg_on if u.uid in KEY_GENERALS for f in mg_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1)
    v[off + 2] = (jp_esc - mg_esc) / 2.0
    # Pattern 3: Disrupted general pincer (>=2 enemies adjacent to disrupted general)
    jp_pin_g = sum(1 for g in jp_on if g.uid in KEY_GENERALS and g.face == DISRUPTED and sum(1 for e in mg_on if H.distance(e.cell, g.cell) == 1) >= 2)
    mg_pin_g = sum(1 for g in mg_on if g.uid in KEY_GENERALS and g.face == DISRUPTED and sum(1 for e in jp_on if H.distance(e.cell, g.cell) == 1) >= 2)
    v[off + 3] = float(mg_pin_g - jp_pin_g)
    # Pattern 4: Mutual flank-pinning wall
    jp_wall = sum(1 for u in jp_on for f in jp_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1 and any(H.distance(e.cell, u.cell) == 1 and H.distance(e.cell, f.cell) == 1 for e in mg_on))
    mg_wall = sum(1 for u in mg_on for f in mg_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1 and any(H.distance(e.cell, u.cell) == 1 and H.distance(e.cell, f.cell) == 1 for e in jp_on))
    v[off + 4] = (jp_wall - mg_wall) / 4.0
    # Pattern 5: Stone bridgehead control
    v[off + 5] = float(jp_br - mg_br)
    return v


def main():
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    game = load_game()
    pool = [
        load_bot_spec("rl/bots/fortress_star.py"),
        load_bot_spec("rl/bots/blitz_assassin.py"),
    ]
    rng_m = np.random.RandomState(2026)
    X_list, y_list = [], []
    t0 = time.perf_counter()

    for g_idx in range(n_games):
        i, j = rng_m.choice(len(pool), size=2, replace=True)
        _, fa = pool[i]
        _, fb = pool[j]
        rng = np.random.RandomState(2026 + g_idx * 19)
        b0 = fa(0, 2026 + g_idx * 37 + 1)
        b1 = fb(1, 2026 + g_idx * 37 + 2)
        st = game.new_initial_state()
        b0.restart_at(st); b1.restart_at(st)
        traj = []
        step = 0
        while not st.is_terminal():
            if st.is_chance_node():
                outs, ps = zip(*st.chance_outcomes())
                a = int(rng.choice(outs, p=ps))
            else:
                if st.engine.state.phase == PH_ACT and (step % 2 == 0):
                    traj.append(extract_pst_and_patterns(st.engine))
                a = int((b0 if st.current_player() == 0 else b1).step(st))
                step += 1
            st.apply_action(a)
        z = 1.0 if st.engine.state.winner == JP else -1.0
        for feat in traj:
            X_list.append(feat)
            y_list.append(z)

    X = np.asarray(X_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.float64)
    # Closed-form L2 Ridge Regression: w = (X^T X + lam * I)^-1 X^T y
    lam = 80.0
    w = np.linalg.solve(X.T @ X + lam * np.eye(N_DIM), X.T @ y)
    pred = X @ w
    corr = float(np.corrcoef(pred, y)[0, 1])
    print(f"HexPST Ridge fit done: N={len(y)} states ({n_games} games in {time.perf_counter()-t0:.1f}s), corr={corr:.3f}", flush=True)
    out = {
        "jp_pst": [round(float(x), 4) for x in w[:N_CELLS]],
        "ming_pst": [round(float(x), 4) for x in w[N_CELLS:N_CELLS * 2]],
        "patterns": [round(float(x), 4) for x in w[N_CELLS * 2:]],
    }
    print("PST_JSON_START")
    print(json.dumps(out))
    print("PST_JSON_END")


if __name__ == "__main__":
    main()
