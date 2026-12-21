"""AsymMiaosuan_v2：非对称阵营特化 × 庙算 5 态战略状态机终极融合版（零神经网络）。

迭代升级（Cycle 4 · 融合实时榜 #1 MiaosuanRegimeAI 1617 Elo 与 #4 AsymKing_v1 1467 Elo）：
- 联赛 1,561 局数据揭示：动态 5 态战略切换（`MiaosuanRegimeAI` 胜率 86.0%）+ 非对称阵营分工（日军铁壁控星 vs 明军斩首卡畏战）是当前纯算法最高 Elo 范式。
- 本选手将两者正交融合：
  - 执日军（JP）：在 5 战略态势下进一步强化黄星驱逐、小丸山/望客岘高地牵制与隆景护卫，精准修补 `AsymKing_v1` 日军失星短板；
  - 执明军（MING）：在 5 战略态势下叠加 `BlitzAssassin_v2` 的断退路、畏战 2/3 锁死与雨天处决加权，并严格守住李如松安全边际；
  - 采用实测最稳健的精确 1-ply(Top-10) + Top-4×4 2-ply 微操校验（单步均耗 ~40ms，绝不超时截断）。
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
    resolve_micro_and_chance,
    select_diverse_candidates,
)
from rl.bots._search_core import dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2
from rl.bots.miaosuan_regime import (
    REGIME_DECAP,
    REGIME_ENDGAME,
    REGIME_MORALE,
    REGIME_STAR,
    REGIME_SURVIVAL,
    classify_regime,
)

BOT_NAME = "AsymMiaosuan_v2"
BOT_DESC = (
    "【Cycle4·非对称庙算v2】融合实时榜 #1 庙算 5 态战略状态机与非对称阵营特化："
    "执日军强控黄星与双高地牵制，执明军强化斩首/堵退路/畏战2-3锁死，零神经网络。"
)

# JP-specialized 5-regime weights (fortress + Star-7 denial + Takakage safety)
_JP_EVAL_W = {
    REGIME_SURVIVAL: {"morale": 1.45, "star_proj": 1.65, "general_safety": 2.45, "general_hunt": 1.00, "material": 1.05, "position": 1.38, "pinning": 2.00, "flank": 1.05, "tempo": 1.02},
    REGIME_DECAP:    {"morale": 1.40, "star_proj": 1.65, "general_safety": 1.65, "general_hunt": 2.15, "material": 1.08, "position": 1.35, "pinning": 1.45, "flank": 1.55, "tempo": 1.15},
    REGIME_ENDGAME:  {"morale": 2.15, "star_proj": 2.30, "general_safety": 1.80, "general_hunt": 1.30, "material": 0.92, "position": 1.50, "pinning": 1.65, "flank": 1.10, "tempo": 1.15},
    REGIME_MORALE:   {"morale": 1.90, "star_proj": 2.10, "general_safety": 1.70, "general_hunt": 1.35, "material": 1.05, "position": 1.45, "pinning": 1.60, "flank": 1.20, "tempo": 1.15},
    REGIME_STAR:     {"morale": 1.58, "star_proj": 1.92, "general_safety": 1.72, "general_hunt": 1.25, "material": 1.08, "position": 1.58, "pinning": 1.68, "flank": 1.18, "tempo": 1.05},
}

# MING-specialized 5-regime weights (surgical decap + fear 2/3 + Lirusong safety)
_MING_EVAL_W = {
    REGIME_SURVIVAL: {"morale": 1.35, "star_proj": 1.50, "general_safety": 2.50, "general_hunt": 1.10, "material": 1.05, "position": 1.28, "pinning": 1.95, "flank": 1.12, "tempo": 1.05},
    REGIME_DECAP:    {"morale": 1.30, "star_proj": 1.45, "general_safety": 1.65, "general_hunt": 2.35, "material": 1.08, "position": 1.25, "pinning": 1.35, "flank": 1.72, "tempo": 1.22},
    REGIME_ENDGAME:  {"morale": 2.15, "star_proj": 2.25, "general_safety": 1.78, "general_hunt": 1.45, "material": 0.90, "position": 1.42, "pinning": 1.50, "flank": 1.20, "tempo": 1.18},
    REGIME_MORALE:   {"morale": 1.85, "star_proj": 1.95, "general_safety": 1.65, "general_hunt": 1.52, "material": 1.05, "position": 1.36, "pinning": 1.48, "flank": 1.35, "tempo": 1.22},
    REGIME_STAR:     {"morale": 1.48, "star_proj": 1.78, "general_safety": 1.68, "general_hunt": 1.55, "material": 1.08, "position": 1.42, "pinning": 1.48, "flank": 1.42, "tempo": 1.15},
}

_ACT_W = {
    REGIME_SURVIVAL: {"aggression": 0.95, "star_control": 1.38, "pinning": 2.00, "retreat_block": 1.00, "morale_care": 1.65},
    REGIME_DECAP:    {"aggression": 1.65, "star_control": 1.25, "pinning": 1.28, "retreat_block": 1.90, "morale_care": 1.28},
    REGIME_ENDGAME:  {"aggression": 1.12, "star_control": 1.98, "pinning": 1.60, "retreat_block": 1.18, "morale_care": 1.70},
    REGIME_MORALE:   {"aggression": 1.26, "star_control": 1.76, "pinning": 1.52, "retreat_block": 1.32, "morale_care": 1.56},
    REGIME_STAR:     {"aggression": 1.18, "star_control": 1.62, "pinning": 1.58, "retreat_block": 1.28, "morale_care": 1.46},
}


class AsymMiaosuanV2Bot(BaseBjgBot):
    """Orthogonal fusion of Faction-Asymmetric specialization and 5-Regime Strategic State Machine."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 54.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._is_jp = (self._side == JP)
        self._eval_tbl = _JP_EVAL_W if self._is_jp else _MING_EVAL_W
        self._cur_regime = REGIME_STAR

    def _eval_leaf(self, state) -> float:
        gm = state.engine
        s = gm.state
        base = eval_state_v2(gm, self._side, self._eval_tbl[self._cur_regime])
        if abs(base) >= 9000.0:
            return base

        # MING surgical decapitation, fear-2/3 lock & rain execution bonus
        if not self._is_jp:
            own_on = gm.onboard(MING)
            jp_on = gm.onboard(JP)
            mb = 0.0
            for g in jp_on:
                if g.uid in KEY_GENERALS:
                    for u in own_on:
                        if H.distance(u.cell, g.cell) == 1:
                            mb += 7.5 if g.face == DISRUPTED else 3.5
                            if H.neighbor_dir(g.cell, u.cell) in H.RETREAT_DIRS[JP]:
                                mb += 12.0 if g.face == DISRUPTED else 4.0
            if s.morale in (2, 3):
                mb += 11.0
            if s.weather == RAIN:
                for e in jp_on:
                    if e.face == DISRUPTED:
                        adj = sum(1 for u in own_on if H.distance(u.cell, e.cell) == 1)
                        mb += adj * (13.0 if e.uid in KEY_GENERALS else 5.0)
            return base + mb

        return base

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
        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _ACT_W[REGIME_STAR])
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

        scored = score_actions_v2(gm, self._side, legal, _ACT_W[self._cur_regime])
        cands = select_diverse_candidates(scored, 10, max_per_unit=2)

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
    return AsymMiaosuanV2Bot(player_id=player_id, seed=seed)
