"""MiaosuanRegimeAI：“庙算”兵棋 5 战略态势分层决策指挥官（战略层→战术层→微操层）。

核心架构（流派 C · 分层战略状态机，零神经网络）：
- 战略层（Turn-level Regime Classifier）：每步实时判断当前处于 5 种兵棋战略态势之一：
  1) SURVIVAL_PROTECT（己方主将散乱或遭围攻，全军优先护驾/牵制/重整）
  2) DECAP_KILL（敌方主将散乱或退路≤1，全军切入斩首围杀链）
  3) ENDGAME_HOLD（T7~T8 终局战意轨保线/反超特化模式）
  4) MORALE_CRUSH（明军逼迫日军入 2/3 畏战区或压垮士气 / 日军强压战意冲 8）
  5) STAR_LOCK（常规阵地拉锯，死守/强夺黄星 7 格与小丸山/望客岘制高点）
- 战术层：按当前态势动态切换评估权重与动作过滤器。
- 微操层：精确 1-ply 机会期望 + Top-4 的 2-ply 反击校验（单步均耗 ~30-45ms）。
"""
from __future__ import annotations

import time

from bjg_core import Action, hex as H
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

BOT_NAME = "MiaosuanRegimeAI"
BOT_DESC = (
    "【流派C·庙算5态分层指挥官】显式 5 战略态势状态机（护主/斩首/终局保线/士气压制/黄星锁控），"
    "战略层动态切换战术权重 + 2-ply 精确微操校验，零神经网络。"
)

REGIME_SURVIVAL = "SURVIVAL_PROTECT"
REGIME_DECAP = "DECAP_KILL"
REGIME_ENDGAME = "ENDGAME_HOLD"
REGIME_MORALE = "MORALE_CRUSH"
REGIME_STAR = "STAR_LOCK"

_REGIME_EVAL_W = {
    REGIME_SURVIVAL: {
        "morale": 1.35, "star_proj": 1.45, "general_safety": 2.40, "general_hunt": 1.00,
        "material": 1.05, "position": 1.30, "pinning": 1.95, "flank": 1.05, "tempo": 1.00,
    },
    REGIME_DECAP: {
        "morale": 1.30, "star_proj": 1.45, "general_safety": 1.55, "general_hunt": 2.25,
        "material": 1.08, "position": 1.25, "pinning": 1.35, "flank": 1.65, "tempo": 1.20,
    },
    REGIME_ENDGAME: {
        "morale": 2.15, "star_proj": 2.25, "general_safety": 1.75, "general_hunt": 1.35,
        "material": 0.90, "position": 1.45, "pinning": 1.55, "flank": 1.10, "tempo": 1.15,
    },
    REGIME_MORALE: {
        "morale": 1.85, "star_proj": 1.95, "general_safety": 1.60, "general_hunt": 1.40,
        "material": 1.05, "position": 1.38, "pinning": 1.50, "flank": 1.25, "tempo": 1.20,
    },
    REGIME_STAR: {
        "morale": 1.50, "star_proj": 1.80, "general_safety": 1.62, "general_hunt": 1.30,
        "material": 1.05, "position": 1.55, "pinning": 1.60, "flank": 1.18, "tempo": 1.05,
    },
}

_REGIME_ACT_W = {
    REGIME_SURVIVAL: {"aggression": 0.95, "star_control": 1.35, "pinning": 2.00, "retreat_block": 1.00, "morale_care": 1.65},
    REGIME_DECAP:    {"aggression": 1.65, "star_control": 1.25, "pinning": 1.25, "retreat_block": 1.90, "morale_care": 1.25},
    REGIME_ENDGAME:  {"aggression": 1.10, "star_control": 1.95, "pinning": 1.60, "retreat_block": 1.15, "morale_care": 1.70},
    REGIME_MORALE:   {"aggression": 1.25, "star_control": 1.75, "pinning": 1.50, "retreat_block": 1.30, "morale_care": 1.55},
    REGIME_STAR:     {"aggression": 1.12, "star_control": 1.62, "pinning": 1.60, "retreat_block": 1.20, "morale_care": 1.45},
}


def classify_regime(gm, side: str) -> str:
    """Strategic-layer classifier: maps board state to 1 of 5 explicit operational regimes."""
    s = gm.state
    enemy = enemy_of(side)
    is_rain = (s.weather == RAIN)
    own_on = gm.onboard(side)
    enemy_on = gm.onboard(enemy)

    # 1. SURVIVAL_PROTECT: own key general disrupted and threatened by enemy
    for u in own_on:
        if u.uid in KEY_GENERALS and u.face == DISRUPTED:
            adj_e = sum(1 for e in enemy_on if H.distance(e.cell, u.cell) <= 2)
            ret = 0 if is_rain else len(gm._retreat_cells(u))
            if adj_e >= 1 or ret == 0:
                return REGIME_SURVIVAL

    # 2. DECAP_KILL: enemy key general disrupted or trapped with <=1 retreat
    for e in enemy_on:
        if e.uid in KEY_GENERALS:
            adj_own = sum(1 for u in own_on if H.distance(u.cell, e.cell) <= 2)
            ret = 0 if is_rain else len(gm._retreat_cells(e))
            if (e.face == DISRUPTED and adj_own >= 1) or (ret == 0 and adj_own >= 2):
                return REGIME_DECAP

    # 3. ENDGAME_HOLD: Turn 7-8 decisive morale-track endgame
    if s.turn >= 7:
        return REGIME_ENDGAME

    # 4. MORALE_CRUSH: morale near extreme or JP fear window (2/3)
    if s.morale <= 3 or s.morale >= 7:
        return REGIME_MORALE

    # 5. Default: STAR_LOCK positional fortress & Star-7 battle
    return REGIME_STAR


class MiaosuanRegimeAIBot(BaseBjgBot):
    """5-Regime Hierarchical Strategic-Tactical-Micro Commander."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 52.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._cur_regime = REGIME_STAR

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _REGIME_EVAL_W[self._cur_regime])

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
        cands = select_diverse_candidates(scored, 4, max_per_unit=2)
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

        # Strategic Layer: classify current regime
        self._cur_regime = classify_regime(gm, self._side)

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

        # Tactical Layer: regime-specific scoring
        scored = score_actions_v2(gm, self._side, legal, _REGIME_ACT_W[self._cur_regime])
        cands = select_diverse_candidates(scored, 10, max_per_unit=2)

        # Micro Layer: exact 1-ply + selective Top-4 2-ply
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

        top4 = ply1_res[:4]
        deep: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        for idx, (v1, _, a) in enumerate(top4):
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

        if len(deep) == len(top4):
            deep.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return deep[0][2]
        return ply1_res[0][2]


def make_bot(player_id: int, seed: int):
    return MiaosuanRegimeAIBot(player_id=player_id, seed=seed)
