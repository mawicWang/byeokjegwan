"""MiaosuanRegime_v1_1：基于 1,521 局实时联赛战报的 #1 庙算指挥官进化版（6 态分层 + 空间势场 + 破牵制）。

迭代升级（基于实时榜 #1 MiaosuanRegimeAI 1618.5 Elo / 84.8% 胜率复盘）：
- 诊断 v1 仅有的 7 场失利中 5 场为执日军（`morale_below_1: 2, turn8_track: 2`）：
  1) 新增第 6 紧急态势 `STAR_EMERGENCY`：当日军战意 ≤ 3 且黄星 7 格存在明军（或明军 T5+ 丢星且战意 ≥ 4）时，立即切换至最高优先级清星/抢星模式。
  2) 融合实时榜 #2 `SPSAEvolvedKing` 的空间影响力场（`0.38 × compute_influence_bonus`）与 #3 `UoCPatternTactician` 的“反牵制破防 + 雨天处决”候选加权。
  3) 将微操层 2-ply 反击校验从 Top-4×4 扩宽至 Top-5×5（单步硬预算 62ms，均耗 ~48ms），零神经网络。
"""
from __future__ import annotations

import time

from bjg_core import Action, data as D, hex as H
from bjg_core.state import DISRUPTED, JP, MING, PH_ACT, PH_SETUP, RAIN
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    KEY_GENERALS,
    SIDE_OF_PLAYER,
    STAR,
    enemy_of,
    resolve_micro_and_chance,
    select_diverse_candidates,
)
from rl.bots._search_core import dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2
from rl.bots.influence_field import compute_influence_bonus
from rl.bots.uoc_tactician import _detect_enemy_pinners

BOT_NAME = "MiaosuanRegime_v1_1"
BOT_DESC = (
    "【Cycle1·庙算v1.1】针对实时榜 #1 MiaosuanRegimeAI 日军失星短板进化：新增第 6 紧急态"
    " STAR_EMERGENCY + 空间势场融合 + 反牵制/雨天处决候选增强 + Top-5×5 2-ply 校验，零神经网络。"
)

REGIME_SURVIVAL = "SURVIVAL_PROTECT"
REGIME_DECAP = "DECAP_KILL"
REGIME_STAR_EMERG = "STAR_EMERGENCY"
REGIME_ENDGAME = "ENDGAME_HOLD"
REGIME_MORALE = "MORALE_CRUSH"
REGIME_STAR = "STAR_LOCK"

_REGIME_EVAL_W = {
    REGIME_SURVIVAL: {
        "morale": 1.40, "star_proj": 1.55, "general_safety": 2.45, "general_hunt": 1.05,
        "material": 1.05, "position": 1.32, "pinning": 1.95, "flank": 1.05, "tempo": 1.02,
    },
    REGIME_DECAP: {
        "morale": 1.35, "star_proj": 1.50, "general_safety": 1.60, "general_hunt": 2.30,
        "material": 1.08, "position": 1.28, "pinning": 1.38, "flank": 1.68, "tempo": 1.20,
    },
    REGIME_STAR_EMERG: {
        "morale": 1.95, "star_proj": 2.55, "general_safety": 1.75, "general_hunt": 1.25,
        "material": 1.02, "position": 1.65, "pinning": 1.70, "flank": 1.22, "tempo": 1.15,
    },
    REGIME_ENDGAME: {
        "morale": 2.20, "star_proj": 2.35, "general_safety": 1.75, "general_hunt": 1.38,
        "material": 0.92, "position": 1.48, "pinning": 1.58, "flank": 1.12, "tempo": 1.15,
    },
    REGIME_MORALE: {
        "morale": 1.88, "star_proj": 2.00, "general_safety": 1.65, "general_hunt": 1.42,
        "material": 1.05, "position": 1.40, "pinning": 1.52, "flank": 1.28, "tempo": 1.20,
    },
    REGIME_STAR: {
        "morale": 1.54, "star_proj": 1.85, "general_safety": 1.66, "general_hunt": 1.35,
        "material": 1.08, "position": 1.50, "pinning": 1.60, "flank": 1.25, "tempo": 1.08,
    },
}

_REGIME_ACT_W = {
    REGIME_SURVIVAL:   {"aggression": 0.95, "star_control": 1.40, "pinning": 2.00, "retreat_block": 1.00, "morale_care": 1.68},
    REGIME_DECAP:      {"aggression": 1.65, "star_control": 1.28, "pinning": 1.28, "retreat_block": 1.90, "morale_care": 1.28},
    REGIME_STAR_EMERG: {"aggression": 1.25, "star_control": 2.25, "pinning": 1.70, "retreat_block": 1.20, "morale_care": 1.65},
    REGIME_ENDGAME:    {"aggression": 1.12, "star_control": 2.00, "pinning": 1.62, "retreat_block": 1.18, "morale_care": 1.72},
    REGIME_MORALE:     {"aggression": 1.28, "star_control": 1.78, "pinning": 1.52, "retreat_block": 1.32, "morale_care": 1.58},
    REGIME_STAR:       {"aggression": 1.16, "star_control": 1.66, "pinning": 1.60, "retreat_block": 1.25, "morale_care": 1.48},
}


def classify_regime_v11(gm, side: str) -> str:
    s = gm.state
    enemy = enemy_of(side)
    is_rain = (s.weather == RAIN)
    own_on = gm.onboard(side)
    enemy_on = gm.onboard(enemy)

    # 1. SURVIVAL_PROTECT
    for u in own_on:
        if u.uid in KEY_GENERALS and u.face == DISRUPTED:
            adj_e = sum(1 for e in enemy_on if H.distance(e.cell, u.cell) <= 2)
            ret = 0 if is_rain else len(gm._retreat_cells(u))
            if adj_e >= 1 or ret == 0:
                return REGIME_SURVIVAL

    # 2. DECAP_KILL
    for e in enemy_on:
        if e.uid in KEY_GENERALS:
            adj_own = sum(1 for u in own_on if H.distance(u.cell, e.cell) <= 2)
            ret = 0 if is_rain else len(gm._retreat_cells(e))
            if (e.face == DISRUPTED and adj_own >= 1) or (ret == 0 and adj_own >= 2):
                return REGIME_DECAP

    # 3. STAR_EMERGENCY (fixes JP morale_below_1 / turn8_track & late MING Star drop)
    ming_in_s7 = any(H.distance(u.cell, STAR) <= 1 for u in (enemy_on if side == JP else own_on))
    if side == JP and s.morale <= 3 and ming_in_s7:
        return REGIME_STAR_EMERG
    if side == MING and s.turn >= 5 and s.morale >= 4 and not ming_in_s7:
        return REGIME_STAR_EMERG

    # 4. ENDGAME_HOLD
    if s.turn >= 7:
        return REGIME_ENDGAME

    # 5. MORALE_CRUSH
    if s.morale <= 3 or s.morale >= 7:
        return REGIME_MORALE

    return REGIME_STAR


class MiaosuanRegimeV11Bot(BaseBjgBot):
    """6-Regime Hierarchical Commander + Spatial Influence + Pin-Breaker + Top-5x5 2-ply."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 62.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._cur_regime = REGIME_STAR

    def _eval_leaf(self, state) -> float:
        gm = state.engine
        base = eval_state_v2(gm, self._side, _REGIME_EVAL_W[self._cur_regime])
        if abs(base) >= 9000.0:
            return base
        return base + 0.38 * compute_influence_bonus(gm, self._side)

    def _ply1(self, state) -> float:
        return resolve_micro_and_chance(state, self._player_id, self._eval_leaf, max_micro=5)

    def _ply2(self, state, deadline: float, alpha: float = -1e18) -> float:
        if state.is_terminal():
            r = state.returns()[self._player_id]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)
        if state.is_chance_node():
            val = 0.0
            for out, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(out)
                val += prob * self._ply2(nxt, deadline, -1e18)
            return val
        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            cur = state.current_player()
            legal = state.legal_action_objects()
            if len(legal) == 1:
                nxt = state.clone()
                nxt.apply_action(action_id(legal[0]))
                return self._ply2(nxt, deadline, alpha)
            maximizing = (cur == self._player_id)
            best = -1e18 if maximizing else 1e18
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._ply2(nxt, deadline, alpha if not maximizing else -1e18)
                if maximizing:
                    if v > best:
                        best = v
                else:
                    if v < best:
                        best = v
                        if best <= alpha:
                            break
            return best

        if time.perf_counter() >= deadline:
            return self._eval_leaf(state)

        cur = state.current_player()
        legal = dedup_actions(state.engine, state.legal_action_objects())
        if not legal:
            return self._eval_leaf(state)
        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _REGIME_ACT_W[REGIME_STAR])
        cands = select_diverse_candidates(scored, 5, max_per_unit=2)
        maximizing = (cur == self._player_id)
        best = -1e18 if maximizing else 1e18
        for _, a in cands:
            if time.perf_counter() >= deadline and -1e12 < best < 1e12:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v = self._ply1(nxt)
            if maximizing:
                if v > best:
                    best = v
            else:
                if v < best:
                    best = v
                    if best <= alpha:
                        break
        return best

    def choose_action(self, state) -> Action:
        t0 = time.perf_counter()
        deadline = t0 + self._budget_s
        gm = state.engine
        legal = dedup_actions(gm, state.legal_action_objects())
        if len(legal) == 1:
            return legal[0]

        if gm.state.phase == PH_SETUP:
            for a in legal:
                if a.cell == (1, 1):
                    return a
            return legal[0]

        self._cur_regime = classify_regime_v11(gm, self._side)

        if gm.state.phase != PH_ACT:
            best_v = -1e18
            best_a = legal[0]
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._ply1(nxt)
                if v > best_v:
                    best_v = v
                    best_a = a
            return best_a

        # Regime scoring + UoC Pin-Breaker & Rain Execution candidate boost
        scored = score_actions_v2(gm, self._side, legal, _REGIME_ACT_W[self._cur_regime])
        pinners = _detect_enemy_pinners(gm, self._side)
        is_rain = (gm.state.weather == RAIN)
        if pinners or is_rain:
            s = gm.state
            boosted = []
            for sc, a in scored:
                ex = 0.0
                if a.kind in ("attack", "move_attack"):
                    t = s.units[a.target]
                    if t.uid in pinners:
                        ex += 9.0
                    if is_rain and t.face == DISRUPTED:
                        ex += 14.0
                boosted.append((sc + ex, a))
            boosted.sort(key=lambda t: t[0], reverse=True)
            scored = boosted

        cands = select_diverse_candidates(scored, 11, max_per_unit=2)
        ply1_res: list[tuple[float, float, Action]] = []
        for h_sc, a in cands:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v1 = self._ply1(nxt)
            if v1 >= 9999.0:
                return a
            ply1_res.append((v1, h_sc, a))

        ply1_res.sort(key=lambda t: (t[0], t[1]), reverse=True)
        if time.perf_counter() >= deadline:
            return ply1_res[0][2]

        top5 = ply1_res[:5]
        deep: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        for idx, (v1, _, a) in enumerate(top5):
            if idx > 0 and time.perf_counter() >= deadline:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v2 = self._ply2(nxt, deadline, best_v2 - 0.15)
            if v2 >= 9999.0:
                return a
            if v2 > best_v2:
                best_v2 = v2
            deep.append((v2, v1, a))

        if len(deep) == len(top5):
            deep.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return deep[0][2]
        return ply1_res[0][2]


def make_bot(player_id: int, seed: int):
    return MiaosuanRegimeV11Bot(player_id=player_id, seed=seed)
