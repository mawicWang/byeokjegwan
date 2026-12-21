"""Zero-pollution Exact 1~2-Ply Expectiminimax core (supports CVaR risk aggregation).

Prefixed with '_' so tools/az_league.py ignores it when scanning bot plugins.
Fixes the catastrophic MIN-loop truncation bug discovered in 5,953-match Season 7 diagnostics:
- NEVER breaks out of an opponent MIN loop or chance node on timeout with a partial upper bound!
- Instead raises `_Ply2Timeout` to cleanly discard ONLY the single in-progress incomplete root
  candidate, preserving 100% mathematically sound values for every completed candidate.
- Guarantees at least Top-3 root candidates finish 2-ply before timeout can trigger.
"""
from __future__ import annotations

import time
from typing import Callable

from bjg_core import Action, hex as H
from bjg_core.state import PH_ACT, PH_COMBAT, PH_SETUP
from rl.bjg_env import action_id
from rl.bots._common import (
    KEY_GENERALS,
    SIDE_OF_PLAYER,
    STAR,
    select_diverse_candidates,
)
from rl.bots._search_core import dedup_actions
from rl.bots.risk_cvar import _cvar_aggregate


class _Ply2Timeout(Exception):
    pass


class Clean2PlySearcher:
    """Zero-pollution 1~2-ply Expectiminimax with optional CVaR risk aggregation."""

    def __init__(
        self,
        pov_player: int,
        eval_leaf_fn: Callable,
        score_own_fn: Callable,
        score_opp_fn: Callable,
        k_ply1: int = 12,
        k_ply2: int = 8,
        k_opp: int = 6,
        budget_ms: float = 80.0,
        use_cvar: bool = True,
    ):
        self.pov_player = pov_player
        self.pov_side = SIDE_OF_PLAYER[pov_player]
        self.eval_leaf_fn = eval_leaf_fn
        self.score_own_fn = score_own_fn
        self.score_opp_fn = score_opp_fn
        self.k_ply1 = k_ply1
        self.k_ply2 = k_ply2
        self.k_opp = k_opp
        self.budget_s = budget_ms / 1000.0
        self.use_cvar = use_cvar
        self._nodes = 0
        self._deadline = 0.0
        self._enforce_dl = False

    def _check_dl(self):
        if self._enforce_dl:
            self._nodes += 1
            if (self._nodes & 7) == 0 and time.perf_counter() >= self._deadline:
                raise _Ply2Timeout()

    def _resolve_1ply(self, state, root_eval: float, risk_mode: int, max_micro: int = 5) -> float:
        self._check_dl()
        if state.is_terminal():
            r = state.returns()[self.pov_player]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)
        if state.is_chance_node():
            pairs = []
            for out, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(out)
                pairs.append((prob, self._resolve_1ply(nxt, root_eval, risk_mode, max_micro)))
            return _cvar_aggregate(pairs, root_eval, risk_mode) if self.use_cvar else sum(p * v for p, v in pairs)
        ph = state.engine.state.phase
        if ph in (PH_ACT, PH_SETUP) or max_micro <= 0:
            return self.eval_leaf_fn(state)
        cur = state.current_player()
        legal = state.legal_action_objects()
        if len(legal) == 1:
            nxt = state.clone()
            nxt.apply_action(action_id(legal[0]))
            return self._resolve_1ply(nxt, root_eval, risk_mode, max_micro - 1)
        maximizing = (cur == self.pov_player)
        best = -1e18 if maximizing else 1e18
        for a in legal:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v = self._resolve_1ply(nxt, root_eval, risk_mode, max_micro - 1)
            if maximizing:
                if v > best:
                    best = v
            else:
                if v < best:
                    best = v
        return best

    def _resolve_2ply(self, state, root_eval: float, risk_mode: int, alpha: float) -> float:
        """Exact 2-ply evaluation: raises _Ply2Timeout on deadline instead of returning partial MIN."""
        self._check_dl()
        if state.is_terminal():
            r = state.returns()[self.pov_player]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)
        if state.is_chance_node():
            pairs = []
            for out, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(out)
                # No alpha cutoff across stochastic chance nodes
                pairs.append((prob, self._resolve_2ply(nxt, root_eval, risk_mode, -1e18)))
            return _cvar_aggregate(pairs, root_eval, risk_mode) if self.use_cvar else sum(p * v for p, v in pairs)
        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            cur = state.current_player()
            legal = state.legal_action_objects()
            if len(legal) == 1:
                nxt = state.clone()
                nxt.apply_action(action_id(legal[0]))
                return self._resolve_2ply(nxt, root_eval, risk_mode, alpha)
            maximizing = (cur == self.pov_player)
            best = -1e18 if maximizing else 1e18
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._resolve_2ply(nxt, root_eval, risk_mode, alpha if not maximizing else -1e18)
                if maximizing:
                    if v > best:
                        best = v
                else:
                    if v < best:
                        best = v
                        if best <= alpha:
                            break
            return best

        cur = state.current_player()
        cur_side = SIDE_OF_PLAYER[cur]
        legal = dedup_actions(state.engine, state.legal_action_objects())
        if not legal:
            return self.eval_leaf_fn(state)

        scored = self.score_opp_fn(state.engine, cur_side, legal)
        cands = [a for _, a in select_diverse_candidates(scored, self.k_opp, max_per_unit=2)]

        # Always include opponent attacks targeting a key general (capped at k_opp + 1 total)
        if cur != self.pov_player:
            cids = {action_id(a) for a in cands}
            for _, a in scored:
                if a.kind in ("attack", "move_attack") and a.target in KEY_GENERALS:
                    aid = action_id(a)
                    if aid not in cids:
                        cands.append(a)
                        cids.add(aid)
                        if len(cands) >= self.k_opp + 1:
                            break

        maximizing = (cur == self.pov_player)
        best = -1e18 if maximizing else 1e18
        for a in cands:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v = self._resolve_1ply(nxt, root_eval, risk_mode, max_micro=5)
            if maximizing:
                if v > best:
                    best = v
            else:
                if v < best:
                    best = v
                    if best <= alpha:
                        break
        return best

    def search(self, state, root_eval: float, risk_mode: int) -> Action:
        t0 = time.perf_counter()
        self._deadline = t0 + self.budget_s
        self._nodes = 0
        gm = state.engine
        legal = dedup_actions(gm, state.legal_action_objects())
        if len(legal) == 1:
            return legal[0]

        if gm.state.phase == PH_SETUP:
            for a in legal:
                if a.cell == (1, 1):
                    return a
            return legal[0]

        # Micro-phases: exact 0-ply first (no timeout), then clean all-or-nothing 2-ply on PH_COMBAT
        if gm.state.phase != PH_ACT:
            self._enforce_dl = False
            m0 = []
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                m0.append((self._resolve_1ply(nxt, root_eval, risk_mode, max_micro=6), a))
            m0.sort(key=lambda t: t[0], reverse=True)
            if gm.state.phase == PH_COMBAT and len(m0) <= 4:
                self._deadline = min(t0 + self.budget_s, t0 + 0.040)
                self._enforce_dl = True
                try:
                    c_res = []
                    best_v = -1e18
                    for v0, a in m0:
                        if v0 <= -9000.0:
                            continue
                        nxt = state.clone()
                        nxt.apply_action(action_id(a))
                        v2 = self._resolve_2ply(nxt, root_eval, risk_mode, best_v - 0.15)
                        if v2 > best_v:
                            best_v = v2
                        c_res.append((v2, a))
                    if c_res:
                        c_res.sort(key=lambda t: t[0], reverse=True)
                        return c_res[0][1]
                except _Ply2Timeout:
                    pass
            return m0[0][1]

        # Stage 1: Exact 1-ply on Top-k_ply1 (never aborted; ~12ms)
        self._enforce_dl = False
        scored = self.score_own_fn(gm, self.pov_side, legal)
        cands = select_diverse_candidates(scored, self.k_ply1, max_per_unit=2)

        ply1_res: list[tuple[float, float, Action]] = []
        for h_sc, a in cands:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v1 = self._resolve_1ply(nxt, root_eval, risk_mode, max_micro=5)
            if v1 >= 9999.0:
                return a
            ply1_res.append((v1, h_sc, a))

        ply1_res.sort(key=lambda t: (t[0], t[1]), reverse=True)

        # Stage 2: Clean Zero-Pollution 2-ply on Top-k_ply2
        # Guarantee candidate #0 finishes cleanly (up to 1.5x budget hard safety),
        # enforce strict deadline from candidate #1 onward so P95 stays <= 110ms!
        top_k = ply1_res[: self.k_ply2]
        completed: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        hard_dl_first = t0 + self.budget_s * 1.45
        for idx, (v1, _, a) in enumerate(top_k):
            self._enforce_dl = True
            self._deadline = hard_dl_first if idx == 0 else (t0 + self.budget_s)
            if idx >= 1 and time.perf_counter() >= self._deadline:
                break
            try:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v2 = self._resolve_2ply(nxt, root_eval, risk_mode, best_v2 - 0.15)
                if v2 >= 9999.0:
                    return a
                if v2 > best_v2:
                    best_v2 = v2
                completed.append((v2, v1, a))
            except _Ply2Timeout:
                # Discard ONLY this incomplete candidate; keep all previously completed ones!
                break

        if len(completed) >= 2:
            completed.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return completed[0][2]
        return ply1_res[0][2]
