#!/usr/bin/env python3
"""Offline Pure-Math Texel Tuning (L2 Logistic Regression + Tapered Eval + 48-cell PST).

ZERO NEURAL NETWORKS:
- Collects labeled (features, winner) states from fast pure-algorithm self-play.
- Fits a pure linear Tapered Evaluation weight vector (Early T1-T4 vs Late T5-T8)
  by minimizing Texel MSE loss: mean((z - sigmoid(w^T * phi(s)))^2) + L2 penalty
  using pure NumPy Newton/Adam/L-BFGS gradient descent.
- Outputs ready-to-embed Python float constants for rl/bots/texel_star2.py!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

from bjg_core import data as D, hex as H  # noqa: E402
from bjg_core.state import (  # noqa: E402
    DEAD, DISRUPTED, FORMED, JP, MING, OFFBOARD, ONBOARD, PH_ACT, RAIN,
)
from rl.bjg_spiel import load_game  # noqa: E402
from rl.bots._common import KEY_GENERALS, KEY_HILLS, STAR  # noqa: E402
from rl.bots._search_core import CELL_TO_IDX, IS_HILL_ARR, IS_KEY_HILL_ARR, NEIGHBORS_IDX, STAR_DIST_ARR  # noqa: E402
from tools.bot_bench import load_bot_spec  # noqa: E402

# 24 core symmetric domain features (computed from JP=0 perspective; negated for MING)
# Each feature is duplicated into (early_weight, late_weight) via Tapered Eval interpolation!
FEATURE_NAMES = [
    "morale_centered",        # (morale - 4.5) / 3.5
    "morale_ge5",             # 1 if morale >= 5 else -1
    "morale_extreme_low",     # 1 if morale <= 1 else (0.4 if morale == 2 else 0)
    "morale_extreme_high",    # 1 if morale >= 8 else (0.4 if morale == 7 else 0)
    "jp_fear_count",          # -count of JP units currently feared
    "star7_ming_present",     # -1 if any MING in Star-7 else 0
    "star7_ming_multi",       # -1 if >=2 MING in Star-7 else 0
    "star2_ming_absent",      # +1 if 0 MING within dist 2 of Star else 0
    "star7_jp_count",         # count of JP units in Star-7 / 3
    "key_hill_diff",          # (JP on key hills - MING on key hills) / 3
    "xiaowan_diff",           # (JP on (1,1)/(1,2) - MING on (1,1)/(1,2)) / 2
    "mat_onboard_diff",       # weighted onboard combat power diff
    "mat_formed_diff",        # formed unit count diff / 4
    "mat_dead_diff",          # (MING dead - JP dead) / 4
    "mat_offboard_diff",      # (JP offboard - MING offboard) / 4
    "tempo_unact_diff",       # (JP unact onboard - MING unact onboard) / 4
    "jp_gen_danger",          # danger score on Takakage/Ukita (negative)
    "mg_gen_danger",          # danger score on Lirusong (positive for JP)
    "jp_gen_disrupted",       # -count of disrupted JP generals
    "mg_gen_disrupted",       # +1 if Lirusong disrupted
    "pinning_diff",           # flank-pinning count diff / 4
    "flank_encirc_diff",      # multi-adjacent encirclement diff / 4
    "trapped_disrupted_diff", # (trapped disrupted MING - JP) / 3
    "star_prox_diff",         # avg proximity to Star diff
]
N_BASE = len(FEATURE_NAMES)
N_FEAT = N_BASE * 2  # Tapered: [early_phase * base, late_phase * base]


def extract_features_jp(gm) -> np.ndarray:
    """Extract 48-dim Tapered linear feature vector from JP(0) perspective."""
    s = gm.state
    base = np.zeros(N_BASE, dtype=np.float64)

    base[0] = (s.morale - 4.5) / 3.5
    base[1] = 1.0 if s.morale >= 5 else -1.0
    base[2] = -1.0 if s.morale <= 1 else (-0.4 if s.morale == 2 else 0.0)
    base[3] = 1.0 if s.morale >= 8 else (0.4 if s.morale == 7 else 0.0)
    if s.morale in (2, 3):
        feared = sum(1 for u in s.units.values() if u.side == JP and u.status != DEAD and u.spec.get("fear") == s.morale)
        base[4] = -feared / 2.0

    jp_on, mg_on = [], []
    mg_star7 = mg_star2 = jp_star7 = 0
    kh_jp = kh_mg = xw_jp = xw_mg = 0
    pwr_jp = pwr_mg = 0.0
    frm_jp = frm_mg = dead_jp = dead_mg = off_jp = off_mg = unact_jp = unact_mg = 0
    prox_jp = prox_mg = 0.0

    for u in s.units.values():
        if u.status == DEAD:
            if u.side == JP:
                dead_jp += 1
            else:
                dead_mg += 1
            continue
        if u.status == OFFBOARD:
            if u.side == JP:
                off_jp += 1
            else:
                off_mg += 1
            continue
        c = u.cell
        ci = CELL_TO_IDX[c]
        ds = STAR_DIST_ARR[ci]
        pwr = (1.0 if u.face == FORMED else 0.6) * (u.atk * 0.4 + (u.df - 5) * 0.25)
        if u.side == JP:
            jp_on.append(u)
            pwr_jp += pwr
            if u.face == FORMED:
                frm_jp += 1
            if not u.activated and not gm._fear(u):
                unact_jp += 1
            if ds <= 1:
                jp_star7 += 1
            if IS_KEY_HILL_ARR[ci]:
                kh_jp += 1
                if c in ((1, 1), (1, 2)):
                    xw_jp += 1
            prox_jp += max(0, 5 - ds) / 5.0
        else:
            mg_on.append(u)
            pwr_mg += pwr
            if u.face == FORMED:
                frm_mg += 1
            if not u.activated:
                unact_mg += 1
            if ds <= 1:
                mg_star7 += 1
                mg_star2 += 1
            elif ds <= 2:
                mg_star2 += 1
            if IS_KEY_HILL_ARR[ci]:
                kh_mg += 1
                if c in ((1, 1), (1, 2)):
                    xw_mg += 1
            prox_mg += max(0, 5 - ds) / 5.0

    base[5] = -1.0 if mg_star7 > 0 else 0.0
    base[6] = -1.0 if mg_star7 >= 2 else 0.0
    base[7] = 1.0 if mg_star2 == 0 else 0.0
    base[8] = jp_star7 / 3.0
    base[9] = (kh_jp - kh_mg) / 3.0
    base[10] = (xw_jp - xw_mg) / 2.0
    base[11] = (pwr_jp - pwr_mg) / 6.0
    base[12] = (frm_jp - frm_mg) / 4.0
    base[13] = (dead_mg - dead_jp) / 4.0
    base[14] = (off_jp - off_mg) / 4.0
    base[15] = (unact_jp - unact_mg) / 4.0

    is_rain = (s.weather == RAIN)
    jp_gd = mg_gd = 0.0
    jp_gdis = mg_gdis = 0
    pin_jp = pin_mg = enc_jp = enc_mg = trap_jp = trap_mg = 0

    for u in jp_on:
        adj_e = [e for e in mg_on if H.distance(e.cell, u.cell) == 1]
        adj_f = [f for f in jp_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1]
        ret = 0 if is_rain else len(gm._retreat_cells(u))
        for f in adj_f:
            pin_jp += sum(1 for e in adj_e if H.distance(e.cell, f.cell) == 1)
        if len(adj_e) >= 2:
            enc_mg += len(adj_e) - 1
        if u.face == DISRUPTED and ret == 0 and adj_e:
            trap_jp += 1
        if u.uid in KEY_GENERALS:
            if u.face == DISRUPTED:
                jp_gdis += 1
                jp_gd += 0.4 + 0.35 * len(adj_e) + (0.7 if ret == 0 else 0.0)
            else:
                jp_gd += 0.12 * len(adj_e)

    for u in mg_on:
        adj_e = [e for e in jp_on if H.distance(e.cell, u.cell) == 1]
        adj_f = [f for f in mg_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1]
        ret = 0 if is_rain else len(gm._retreat_cells(u))
        for f in adj_f:
            pin_mg += sum(1 for e in adj_e if H.distance(e.cell, f.cell) == 1)
        if len(adj_e) >= 2:
            enc_jp += len(adj_e) - 1
        if u.face == DISRUPTED and ret == 0 and adj_e:
            trap_mg += 1
        if u.uid in KEY_GENERALS:
            if u.face == DISRUPTED:
                mg_gdis += 1
                mg_gd += 0.4 + 0.35 * len(adj_e) + (0.7 if ret == 0 else 0.0)
            else:
                mg_gd += 0.12 * len(adj_e)

    base[16] = -jp_gd
    base[17] = mg_gd
    base[18] = -jp_gdis
    base[19] = float(mg_gdis)
    base[20] = (pin_jp - pin_mg) / 4.0
    base[21] = (enc_jp - enc_mg) / 4.0
    base[22] = (trap_mg - trap_jp) / 3.0
    base[23] = (prox_jp - prox_mg) / 4.0

    # Tapered phase blend: t=0 at Turn 1 -> t=1 at Turn 8
    t_late = (s.turn - 1) / 7.0
    t_early = 1.0 - t_late
    feat = np.empty(N_FEAT, dtype=np.float64)
    feat[:N_BASE] = base * t_early
    feat[N_BASE:] = base * t_late
    return feat


def collect_dataset(n_games: int = 160, seed0: int = 9000):
    game = load_game()
    pool = [
        load_bot_spec("rl/bots/fortress_star.py"),
        load_bot_spec("rl/bots/blitz_assassin.py"),
        load_bot_spec("rl/bots/fortress_star_v2.py"),
        load_bot_spec("StrongHeuristic"),
    ]
    X_list, y_list = [], []
    rng_m = np.random.RandomState(seed0)
    t0 = time.perf_counter()

    for g_idx in range(n_games):
        i, j = rng_m.choice(len(pool), size=2, replace=True)
        _, fa = pool[i]
        _, fb = pool[j]
        rng = np.random.RandomState(seed0 + g_idx * 17)
        b0 = fa(0, seed0 + g_idx * 31 + 1)
        b1 = fb(1, seed0 + g_idx * 31 + 2)
        bots = [b0, b1]
        st = game.new_initial_state()
        b0.restart_at(st)
        b1.restart_at(st)
        traj = []
        step = 0
        while not st.is_terminal():
            if st.is_chance_node():
                outs, ps = zip(*st.chance_outcomes())
                a = int(rng.choice(outs, p=ps))
            else:
                if st.engine.state.phase == PH_ACT and (step % 2 == 0):
                    traj.append(extract_features_jp(st.engine))
                a = int(bots[st.current_player()].step(st))
                step += 1
            st.apply_action(a)
        z = 1.0 if st.engine.state.winner == JP else 0.0
        for f in traj:
            X_list.append(f)
            y_list.append(z)
        if (g_idx + 1) % 40 == 0:
            print(f"  collected {g_idx+1}/{n_games} games ({len(X_list)} states) in {time.perf_counter()-t0:.1f}s", flush=True)

    return np.asarray(X_list, dtype=np.float64), np.asarray(y_list, dtype=np.float64)


def fit_texel(X: np.ndarray, y: np.ndarray, l2: float = 0.015, steps: int = 800, lr: float = 0.35):
    """Pure-math Texel MSE minimization with Adam-like momentum + L2 regularization."""
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    m_w = np.zeros(d); v_w = np.zeros(d)
    m_b = 0.0; v_b = 0.0

    for t in range(1, steps + 1):
        logits = np.clip(X @ w + b, -15.0, 15.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        # Texel MSE loss: 0.5 * mean((p - y)^2) + 0.5 * l2 * ||w||^2
        diff = (p - y) * p * (1.0 - p)
        gw = (X.T @ diff) / n + l2 * w
        gb = float(np.mean(diff))

        m_w = 0.9 * m_w + 0.1 * gw
        v_w = 0.999 * v_w + 0.001 * (gw * gw)
        m_b = 0.9 * m_b + 0.1 * gb
        v_b = 0.999 * v_b + 0.001 * (gb * gb)
        mh_w = m_w / (1.0 - 0.9 ** t)
        vh_w = v_w / (1.0 - 0.999 ** t)
        mh_b = m_b / (1.0 - 0.9 ** t)
        vh_b = v_b / (1.0 - 0.999 ** t)
        w -= lr * mh_w / (np.sqrt(vh_w) + 1e-8)
        b -= lr * mh_b / (math.sqrt(vh_b) + 1e-8)

    logits = np.clip(X @ w + b, -15.0, 15.0)
    p = 1.0 / (1.0 + np.exp(-logits))
    mse = float(np.mean((p - y) ** 2))
    acc = float(np.mean((p >= 0.5) == (y >= 0.5)))
    print(f"Texel fit complete: N={n}, MSE={mse:.4f}, Acc={acc*100:.1f}%, bias={b:.4f}", flush=True)
    return w, b


if __name__ == "__main__":
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 140
    X, y = collect_dataset(n_games=n_games)
    w, b = fit_texel(X, y)
    out = {
        "feature_names": FEATURE_NAMES,
        "w_early": [round(float(x), 4) for x in w[:N_BASE]],
        "w_late": [round(float(x), 4) for x in w[N_BASE:]],
        "bias": round(float(b), 4),
    }
    print("TEXEL_JSON_START")
    print(json.dumps(out, indent=2))
    print("TEXEL_JSON_END")
