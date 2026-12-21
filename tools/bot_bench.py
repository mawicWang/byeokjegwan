#!/usr/bin/env python3
"""Standalone local benchmark & round-robin Elo evaluator for rl/bots plugins.

Usage:
  # Head-to-head (paired JP/MING):
  PYTHONPATH= .venv/bin/python tools/bot_bench.py h2h rl/bots/_dev_star2.py rl/bots/fortress_star_v2.py --pairs 10

  # Single bot vs StrongHeuristic:
  PYTHONPATH= .venv/bin/python tools/bot_bench.py vs_heur rl/bots/_dev_star2.py --pairs 10

  # Round-robin across all specified bots + StrongHeuristic:
  PYTHONPATH= .venv/bin/python tools/bot_bench.py rr --pairs 6 rl/bots/*.py
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "core") not in sys.path:
    sys.path.insert(0, str(ROOT / "core"))

from rl.bjg_spiel import BjgHeuristicBot, load_game  # noqa: E402


def load_bot_spec(path_str: str):
    if path_str == "StrongHeuristic":
        return "StrongHeuristic", lambda pid, seed: BjgHeuristicBot(pid, seed=seed)
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    spec = importlib.util.spec_from_file_location(f"bench_{p.stem}_{abs(hash(str(p)))%99999}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.BOT_NAME, mod.make_bot


def play_one(game, f_jp, f_mg, seed: int, name_jp: str = "JP", name_mg: str = "MING"):
    rng = np.random.RandomState(seed)
    b0 = f_jp(0, seed * 31 + 7)
    b1 = f_mg(1, seed * 31 + 13)
    bots = [b0, b1]
    st = game.new_initial_state()
    b0.restart_at(st)
    b1.restart_at(st)
    times = [[], []]
    steps = 0
    while not st.is_terminal():
        if st.is_chance_node():
            outs, ps = zip(*st.chance_outcomes())
            a = int(rng.choice(outs, p=ps))
        else:
            p = st.current_player()
            legal = set(st.legal_actions(p))
            t0 = time.perf_counter()
            a = int(bots[p].step(st))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if a not in legal:
                who = name_jp if p == 0 else name_mg
                raise AssertionError(
                    f"Illegal action {a} by {who} (p={p}) phase={st.engine.state.phase}"
                )
            times[p].append(dt_ms)
            steps += 1
        st.apply_action(a)
    s = st.engine.state
    return {
        "winner": s.winner,
        "reason": s.win_reason,
        "turn": s.turn,
        "morale": s.morale,
        "steps": steps,
        "t0": times[0],
        "t1": times[1],
    }


def run_h2h(spec_a: str, spec_b: str, pairs: int = 10, seed0: int = 5000, verbose: bool = True):
    game = load_game()
    na, fa = load_bot_spec(spec_a)
    nb, fb = load_bot_spec(spec_b)
    aw_jp = aw_mg = 0
    ta, tb = [], []
    reasons_a = Counter()

    for i in range(pairs):
        r1 = play_one(game, fa, fb, seed0 + i * 2, na, nb)
        ta.extend(r1["t0"])
        tb.extend(r1["t1"])
        if r1["winner"] == "JP":
            aw_jp += 1
            reasons_a[f"W_JP:{r1['reason']}"] += 1
        else:
            reasons_a[f"L_JP:{r1['reason']}"] += 1

        r2 = play_one(game, fb, fa, seed0 + i * 2 + 1, nb, na)
        tb.extend(r2["t0"])
        ta.extend(r2["t1"])
        if r2["winner"] == "MING":
            aw_mg += 1
            reasons_a[f"W_MG:{r2['reason']}"] += 1
        else:
            reasons_a[f"L_MG:{r2['reason']}"] += 1

    tot = pairs * 2
    aw = aw_jp + aw_mg
    avg_a = float(np.mean(ta)) if ta else 0.0
    p95_a = float(np.percentile(ta, 95)) if ta else 0.0
    max_a = float(np.max(ta)) if ta else 0.0
    if verbose:
        print(
            f"[{na:18s}] vs [{nb:16s}] -> {aw:2d}/{tot} ({100*aw/tot:5.1f}%) | "
            f"JP={aw_jp}/{pairs} MING={aw_mg}/{pairs} | "
            f"avg={avg_a:5.1f}ms p95={p95_a:5.1f}ms max={max_a:5.1f}ms",
            flush=True,
        )
    return {
        "a": na, "b": nb, "wins": aw, "games": tot,
        "jp_w": aw_jp, "mg_w": aw_mg,
        "avg_ms": avg_a, "p95_ms": p95_a, "max_ms": max_a,
        "reasons": reasons_a,
    }


def fit_bt_elo(players: list[str], matches: list[tuple[str, str, str]], anchor: str = "StrongHeuristic"):
    idx = {p: i for i, p in enumerate(players)}
    n = len(players)
    wins = np.zeros((n, n), dtype=np.float64)
    totals = np.zeros((n, n), dtype=np.float64)
    for jp, mg, w in matches:
        if jp not in idx or mg not in idx or jp == mg:
            continue
        i, j = idx[jp], idx[mg]
        totals[i, j] += 1.0
        totals[j, i] += 1.0
        if w == "JP":
            wins[i, j] += 1.0
        else:
            wins[j, i] += 1.0

    s = np.zeros(n, dtype=np.float64)
    prior = 0.25
    for _ in range(100):
        grad = np.zeros(n, dtype=np.float64)
        hess = np.zeros(n, dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if totals[i, j] <= 0:
                    continue
                p_ij = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, s[j] - s[i]))))
                grad[i] += wins[i, j] - totals[i, j] * p_ij
                hess[i] += totals[i, j] * p_ij * (1.0 - p_ij)
            grad[i] -= prior * s[i]
            hess[i] += prior
        step = grad / np.maximum(hess, 1e-6)
        s += np.clip(step, -1.5, 1.5)
        s -= s.mean()
        if float(np.max(np.abs(step))) < 1e-6:
            break

    scale = 400.0 / math.log(10.0)
    elos_arr = s * scale
    if anchor in idx:
        elos_arr = elos_arr - elos_arr[idx[anchor]] + 1000.0
    else:
        elos_arr = elos_arr - elos_arr.mean() + 1000.0
    return {p: round(float(elos_arr[i]), 1) for i, p in enumerate(players)}


def run_rr(bot_paths: list[str], pairs: int = 5, seed0: int = 7000, include_heur: bool = True):
    game = load_game()
    specs = []
    if include_heur:
        specs.append(load_bot_spec("StrongHeuristic"))
    seen = {"StrongHeuristic"} if include_heur else set()
    for p in bot_paths:
        if Path(p).name.startswith("_"):
            continue
        name, fn = load_bot_spec(p)
        if name not in seen:
            specs.append((name, fn))
            seen.add(name)

    players = [n for n, _ in specs]
    matches = []
    stats = defaultdict(lambda: {"w": 0, "g": 0, "jp_w": 0, "jp_g": 0, "mg_w": 0, "mg_g": 0, "t": [], "l_rsn": Counter()})
    h2h_mat = defaultdict(lambda: [0, 0])

    total_pairs = len(specs) * (len(specs) - 1) // 2
    done = 0
    s_cur = seed0
    for i in range(len(specs)):
        for j in range(i + 1, len(specs)):
            na, fa = specs[i]
            nb, fb = specs[j]
            for k in range(pairs):
                for a_jp in (True, False):
                    s_cur += 1
                    if a_jp:
                        res = play_one(game, fa, fb, s_cur, na, nb)
                        jp_n, mg_n = na, nb
                    else:
                        res = play_one(game, fb, fa, s_cur, nb, na)
                        jp_n, mg_n = nb, na
                    w = res["winner"]
                    matches.append((jp_n, mg_n, w))
                    stats[jp_n]["g"] += 1; stats[jp_n]["jp_g"] += 1; stats[jp_n]["t"].extend(res["t0"])
                    stats[mg_n]["g"] += 1; stats[mg_n]["mg_g"] += 1; stats[mg_n]["t"].extend(res["t1"])
                    if w == "JP":
                        stats[jp_n]["w"] += 1; stats[jp_n]["jp_w"] += 1
                        stats[mg_n]["l_rsn"][f"MG:{res['reason']}"] += 1
                        h2h_mat[(jp_n, mg_n)][0] += 1; h2h_mat[(mg_n, jp_n)][1] += 1
                    else:
                        stats[mg_n]["w"] += 1; stats[mg_n]["mg_w"] += 1
                        stats[jp_n]["l_rsn"][f"JP:{res['reason']}"] += 1
                        h2h_mat[(mg_n, jp_n)][0] += 1; h2h_mat[(jp_n, mg_n)][1] += 1
            done += 1
            print(f"  [RR {done}/{total_pairs}] {na} vs {nb}: {h2h_mat[(na, nb)][0]}-{h2h_mat[(na, nb)][1]}", flush=True)

    elos = fit_bt_elo(players, matches)
    ranked = sorted(players, key=lambda p: elos[p], reverse=True)
    print("\n================ ROUND-ROBIN ELO TABLE ================")
    print(f"{'Rank':>4} {'Bot':18s} {'Elo':>7} {'Win%':>6} {'JP':>8} {'MING':>8} {'AvgMs':>7} {'P95Ms':>7} {'vsHeur':>8}")
    for rk, p in enumerate(ranked, 1):
        st = stats[p]
        wr = 100.0 * st["w"] / max(1, st["g"])
        avg_m = float(np.mean(st["t"])) if st["t"] else 0.0
        p95_m = float(np.percentile(st["t"], 95)) if st["t"] else 0.0
        vh_w, vh_l = h2h_mat[(p, "StrongHeuristic")]
        vh_s = f"{vh_w}-{vh_l}" if p != "StrongHeuristic" else "-"
        print(
            f"{rk:4d} {p:18s} {elos[p]:7.1f} {wr:5.1f}% "
            f"{st['jp_w']:2d}/{st['jp_g']:<2d}   {st['mg_w']:2d}/{st['mg_g']:<2d}   "
            f"{avg_m:6.1f}  {p95_m:6.1f}  {vh_s:>8}"
        )
    print("\n--- Top Loss Reasons ---")
    for p in ranked:
        print(f"  {p:18s}: {stats[p]['l_rsn'].most_common(4)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("h2h")
    p1.add_argument("bot_a")
    p1.add_argument("bot_b")
    p1.add_argument("--pairs", type=int, default=10)
    p1.add_argument("--seed", type=int, default=5000)

    p2 = sub.add_parser("vs_heur")
    p2.add_argument("bot")
    p2.add_argument("--pairs", type=int, default=10)
    p2.add_argument("--seed", type=int, default=5000)

    p3 = sub.add_parser("rr")
    p3.add_argument("bots", nargs="+")
    p3.add_argument("--pairs", type=int, default=5)
    p3.add_argument("--seed", type=int, default=7000)

    args = ap.parse_args()
    if args.cmd == "h2h":
        run_h2h(args.bot_a, args.bot_b, pairs=args.pairs, seed0=args.seed)
    elif args.cmd == "vs_heur":
        run_h2h(args.bot, "StrongHeuristic", pairs=args.pairs, seed0=args.seed)
    elif args.cmd == "rr":
        run_rr(args.bots, pairs=args.pairs, seed0=args.seed)


if __name__ == "__main__":
    main()
