"""HexPSTPatternAI：闭式岭回归拟合的 48 格逐格六角格位置表（PST）+ 局部阵型查表选手。

核心架构（流派 F · 纯数学逐格 PST 与阵型查表，零神经网络）：
- 离线通过 `tools/fit_hex_pst.py` 在 80 局（2,733 个高分段局面）上用闭式 L2 岭回归
  `(X^T X + λI)^-1 X^T y` 直接拟合出：
  - 日军 48 格独立位置价值表（自动发现小丸山 (1,2) +0.226、黄星东 (2,3) +0.139、望客岘 (3,1) +0.128、石桥头 (2,0) +0.095 等核心格）
  - 明军 48 格独立位置价值表（自动发现黄星 (2,2)、望客岘 (3,2)、东翼突击走廊 (2,3)/(1,3)/(3,3) 等骑兵黄金格）
  - 局部 2~3 单位几何阵型查表（双高地联防、主将护卫链、散乱主将双面夹击、石桥头控场）
- 纯标量查表融合基础战意/黄星评估 + Top-10 精确 1-ply 期望 + Top-4 2-ply 校验（单步均耗 ~35-50ms）。
"""
from __future__ import annotations

import time

from bjg_core import Action, hex as H
from bjg_core.state import DISRUPTED, JP, MING, ONBOARD, PH_ACT, PH_SETUP
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    KEY_GENERALS,
    SIDE_OF_PLAYER,
    STAR,
    resolve_micro_and_chance,
    select_diverse_candidates,
)
from rl.bots._search_core import CELL_TO_IDX, dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "HexPSTPatternAI"
BOT_DESC = (
    "【流派F·48格岭回归PST】闭式 L2 岭回归从 2,733 个高分段局面直接拟合的日/明 48 格逐格"
    "位置价值表（Hex PST）+ 局部几何阵型查表 + 2-ply 精确校验，绝对零神经网络。"
)

# Closed-form Ridge-fitted 48-cell JP PST (corr=0.453 on 2,733 high-Elo states)
_JP_PST = (
    0.0, -0.1213, -0.0471, -0.3263, 0.0, 0.0, 0.0, 0.0,
    0.0196, 0.1226, 0.2257, -0.0176, -0.0539, 0.0, 0.0, 0.0,
    0.0951, -0.0284, 0.0174, 0.1390, 0.1649, 0.0114, 0.0, 0.0,
    -0.0820, 0.1284, 0.0896, -0.0496, 0.0301, 0.0, 0.0, 0.0,
    0.0060, 0.1050, 0.0998, -0.1029, 0.0885, 0.0049, 0.0, 0.0,
    -0.2011, -0.0638, -0.1682, 0.0770, 0.0, 0.0, 0.0, 0.0,
)

# Closed-form Ridge-fitted 48-cell MING PST (positive = favorable for MING)
_MING_PST = (
    0.0, 0.0656, 0.1643, 0.2981, 0.0749, 0.0, 0.0, 0.0,
    0.0, 0.0640, 0.1422, 0.2154, 0.2373, -0.1380, 0.0, 0.0,
    0.0, 0.0, 0.1772, 0.2343, 0.0618, -0.0266, 0.0007, -0.0122,
    -0.0796, 0.0211, 0.2694, 0.2705, 0.0187, 0.3495, -0.0222, -0.0925,
    0.0, 0.0316, 0.1723, 0.0611, -0.2387, -0.0571, 0.0, 0.0,
    0.0, 0.0715, 0.0098, 0.0671, -0.0054, 0.0, 0.0, 0.0,
)

_XIAOWAN = frozenset({(1, 1), (1, 2)})
_WANGKE = frozenset({(3, 1), (3, 2), (4, 1), (4, 2)})
_BRIDGEHEAD = frozenset({(2, 0), (2, 1)})

_BASE_W = {
    "morale": 1.50,
    "star_proj": 1.78,
    "general_safety": 1.65,
    "general_hunt": 1.35,
    "material": 1.05,
    "position": 1.35,  # blended with Ridge-fitted 48-cell PST & formation table
    "pinning": 1.50,
    "flank": 1.20,
    "tempo": 1.08,
}

_ACT_W = {
    "aggression": 1.15,
    "star_control": 1.55,
    "pinning": 1.55,
    "retreat_block": 1.25,
    "morale_care": 1.45,
}


def eval_pst_pattern(gm, pov_side: str) -> float:
    base = eval_state_v2(gm, pov_side, _BASE_W)
    if abs(base) >= 9000.0:
        return base

    jp_on = gm.onboard(JP)
    mg_on = gm.onboard(MING)

    pst_jp = 0.0
    jp_xw = jp_wk = jp_br = 0
    for u in jp_on:
        pst_jp += _JP_PST[CELL_TO_IDX[u.cell]]
        if u.cell in _XIAOWAN:
            jp_xw += 1
        if u.cell in _WANGKE:
            jp_wk += 1
        if u.cell in _BRIDGEHEAD:
            jp_br += 1

    mg_xw = mg_wk = mg_br = 0
    for u in mg_on:
        pst_jp -= _MING_PST[CELL_TO_IDX[u.cell]]
        if u.cell in _XIAOWAN:
            mg_xw += 1
        if u.cell in _WANGKE:
            mg_wk += 1
        if u.cell in _BRIDGEHEAD:
            mg_br += 1

    # Local 2-3 unit geometric formation pattern lookup
    pat_jp = 0.0
    # 1. Dual high-ground anchor (holding BOTH 小丸山 and 望客岘 simultaneously)
    if jp_xw > 0 and jp_wk > 0:
        pat_jp += 0.08
    if mg_xw > 0 and mg_wk > 0:
        pat_jp -= 0.08
    # 2. General escort screen (+0.0946 from Ridge)
    jp_esc = sum(1 for u in jp_on if u.uid in KEY_GENERALS for f in jp_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1)
    mg_esc = sum(1 for u in mg_on if u.uid in KEY_GENERALS for f in mg_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1)
    pat_jp += 0.095 * (jp_esc - mg_esc) * 0.5
    # 3. Disrupted general pincer (+0.0574 from Ridge)
    jp_pinc = sum(1 for g in jp_on if g.uid in KEY_GENERALS and g.face == DISRUPTED and sum(1 for e in mg_on if H.distance(e.cell, g.cell) == 1) >= 2)
    mg_pinc = sum(1 for g in mg_on if g.uid in KEY_GENERALS and g.face == DISRUPTED and sum(1 for e in jp_on if H.distance(e.cell, g.cell) == 1) >= 2)
    pat_jp += 0.14 * (mg_pinc - jp_pinc)
    # 4. Stone bridgehead control (+0.0667 from Ridge)
    pat_jp += 0.067 * (jp_br - mg_br)

    delta_jp = (pst_jp * 18.0) + (pat_jp * 40.0)
    return base + (delta_jp if pov_side == JP else -delta_jp)


class HexPSTPatternAIBot(BaseBjgBot):
    """Ridge-fitted 48-cell Hex PST + Local Formation Pattern Table AI."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 52.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0

    def _eval_leaf(self, state) -> float:
        return eval_pst_pattern(state.engine, self._side)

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
        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _ACT_W)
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

        scored = score_actions_v2(gm, self._side, legal, _ACT_W)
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
    return HexPSTPatternAIBot(player_id=player_id, seed=seed)
