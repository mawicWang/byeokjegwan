#!/usr/bin/env python3
"""Offline Pure-Math SPSA (Simultaneous Perturbation Stochastic Approximation) Weight Evolver.

ZERO NEURAL NETWORKS (Stockfish Fishtest style):
- Perturbs 9 evaluation weights simultaneously with Rademacher +-1 vectors `delta`.
- Evaluates `theta + c*delta` vs `theta - c*delta` in paired side-swapped matches
  using fast 1-ply exact expectation (~10ms/step, 10 games in ~1.5s!).
- Updates `theta <- theta + a * g_hat` over K iterations and outputs the evolved constants!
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

from rl.bjg_env import action_id  # noqa: E402
from rl.bjg_spiel import load_game  # noqa: E402
from rl.bots._common import BaseBjgBot, resolve_micro_and_chance, select_diverse_candidates  # noqa: E402
from rl.bots._search_core import dedup_actions  # noqa: E402
from rl.bots._v2_eval import eval_state_v2, score_actions_v2  # noqa: E402

KEYS = [
    "morale", "star_proj", "general_safety", "general_hunt",
    "material", "position", "pinning", "flank", "tempo",
]


class _FastParamBot(BaseBjgBot):
    def __init__(self, player_id: int, seed: int, eval_w: dict[str, float]):
        super().__init__(player_id, seed)
        self._w = eval_w

    def _eval_leaf(self, st) -> float:
        return eval_state_v2(st.engine, self._side, self._w)

    def choose_action(self, state):
        gm = state.engine
        legal = dedup_actions(gm, state.legal_action_objects())
        if len(legal) == 1:
            return legal[0]
        if gm.state.phase != "act":
            best_v, best_a = -1e18, legal[0]
            for a in legal:
                nxt = state.clone(); nxt.apply_action(action_id(a))
                v = resolve_micro_and_chance(nxt, self._player_id, self._eval_leaf, max_micro=5)
                if v > best_v:
                    best_v, best_a = v, a
            return best_a
        scored = score_actions_v2(gm, self._side, legal)
        cands = select_diverse_candidates(scored, 7, max_per_unit=2)
        best_v, best_a = -1e18, cands[0][1]
        for _, a in cands:
            nxt = state.clone(); nxt.apply_action(action_id(a))
            v = resolve_micro_and_chance(nxt, self._player_id, self._eval_leaf, max_micro=5)
            if v >= 9999.0:
                return a
            if v > best_v:
                best_v, best_a = v, a
        return best_a


def match_score(game, w_plus: dict[str, float], w_minus: dict[str, float], pairs: int, seed0: int) -> float:
    """Return win-rate difference in [-1, +1] of w_plus vs w_minus over `pairs` paired games."""
    wins_p = 0
    tot = pairs * 2
    for i in range(pairs):
        for p_is_jp in (True, False):
            rng = np.random.RandomState(seed0 + i * 2 + (0 if p_is_jp else 1))
            b0 = _FastParamBot(0, seed0 + i * 11 + 1, w_plus if p_is_jp else w_minus)
            b1 = _FastParamBot(1, seed0 + i * 11 + 2, w_minus if p_is_jp else w_plus)
            st = game.new_initial_state()
            while not st.is_terminal():
                if st.is_chance_node():
                    outs, ps = zip(*st.chance_outcomes())
                    a = int(rng.choice(outs, p=ps))
                else:
                    a = int((b0 if st.current_player() == 0 else b1).step(st))
                st.apply_action(a)
            w = st.engine.state.winner
            if (p_is_jp and w == "JP") or ((not p_is_jp) and w == "MING"):
                wins_p += 1
    return (2.0 * wins_p - tot) / tot


def main():
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 18
    pairs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    game = load_game()
    rng = np.random.RandomState(1593)

    # Start from proven Fortress/v2 center
    theta = np.array([1.50, 1.75, 1.65, 1.35, 1.05, 1.45, 1.55, 1.20, 1.08], dtype=np.float64)
    c0, a0 = 0.22, 0.14
    t0 = time.perf_counter()

    for k in range(1, iters + 1):
        ck = c0 / (k ** 0.101)
        ak = a0 / ((k + 3.0) ** 0.602)
        delta = rng.choice([-1.0, 1.0], size=len(KEYS))
        th_p = np.clip(theta + ck * delta, 0.4, 3.0)
        th_m = np.clip(theta - ck * delta, 0.4, 3.0)
        wp = {name: float(val) for name, val in zip(KEYS, th_p)}
        wm = {name: float(val) for name, val in zip(KEYS, th_m)}
        diff = match_score(game, wp, wm, pairs=pairs, seed0=10000 + k * 20)
        # SPSA gradient step
        theta = np.clip(theta + ak * diff * delta, 0.4, 3.0)
        if k % 6 == 0 or k == iters:
            print(f"  SPSA iter {k:2d}/{iters} ({time.perf_counter()-t0:.1f}s) diff={diff:+.2f} theta={[round(float(x),3) for x in theta]}", flush=True)

    out = {name: round(float(val), 4) for name, val in zip(KEYS, theta)}
    print("SPSA_JSON_START")
    print(json.dumps(out, indent=2))
    print("SPSA_JSON_END")


if __name__ == "__main__":
    main()
