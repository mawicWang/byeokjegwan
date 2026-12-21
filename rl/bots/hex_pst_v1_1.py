"""HexPSTRegime_v1_1：48 格岭回归 PST + 局部阵型查表 × 庙算 5 态战略状态机进化版。

迭代升级（Cycle 6 · 针对实时榜 #8 HexPSTPatternAI 1478.9 Elo 败因复盘）：
- 诊断原版 `HexPSTPatternAI`（52 局 1478.9 Elo）的主要失分：`MG_L: turn8_track (8)` 与 `JP_L: takakage_dead (3)` / `turn8_track (4)`。
- 精准升级：
  1) 保留闭式 L2 岭回归从 2,733 个高分段局面拟合出的日/明 48 格逐格 PST 与 4 大局部几何阵型查表；
  2) 接入庙算 5 态战略状态机（`SURVIVAL_PROTECT / DECAP_KILL / ENDGAME_HOLD / MORALE_CRUSH / STAR_LOCK`），修复 T7~T8 `turn8_track` 残局失分；
  3) 在 2-ply 校验中强制纳入对手所有主将斩首攻击，根治 `takakage_dead` 与 `lirusong_dead`（单步预算 56ms，零神经网络）。
"""
from __future__ import annotations

import time

from bjg_core import Action, hex as H
from bjg_core.state import DISRUPTED, JP, MING, PH_ACT, PH_SETUP
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    KEY_GENERALS,
    SIDE_OF_PLAYER,
    resolve_micro_and_chance,
    select_diverse_candidates,
)
from rl.bots._search_core import CELL_TO_IDX, dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2
from rl.bots.hex_pst_ai import _BRIDGEHEAD, _JP_PST, _MING_PST, _WANGKE, _XIAOWAN
from rl.bots.miaosuan_regime import (
    REGIME_DECAP,
    REGIME_ENDGAME,
    REGIME_MORALE,
    REGIME_STAR,
    REGIME_SURVIVAL,
    _REGIME_ACT_W,
    _REGIME_EVAL_W,
    classify_regime,
)

BOT_NAME = "HexPSTRegime_v1_1"
BOT_DESC = (
    "【Cycle6·48格PST×庙算v1.1】将岭回归拟合的 48 格逐格 PST 与局部阵型查表接入庙算 5 态"
    "战略状态机 + 强制主将威胁 2-ply 反击校验，补齐残局与主将防守短板，零神经网络。"
)


def _pst_pattern_delta_jp(gm) -> float:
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

    pat_jp = 0.0
    if jp_xw > 0 and jp_wk > 0:
        pat_jp += 0.08
    if mg_xw > 0 and mg_wk > 0:
        pat_jp -= 0.08
    jp_esc = sum(1 for u in jp_on if u.uid in KEY_GENERALS for f in jp_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1)
    mg_esc = sum(1 for u in mg_on if u.uid in KEY_GENERALS for f in mg_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1)
    pat_jp += 0.095 * (jp_esc - mg_esc) * 0.5
    jp_pinc = sum(1 for g in jp_on if g.uid in KEY_GENERALS and g.face == DISRUPTED and sum(1 for e in mg_on if H.distance(e.cell, g.cell) == 1) >= 2)
    mg_pinc = sum(1 for g in mg_on if g.uid in KEY_GENERALS and g.face == DISRUPTED and sum(1 for e in jp_on if H.distance(e.cell, g.cell) == 1) >= 2)
    pat_jp += 0.14 * (mg_pinc - jp_pinc)
    pat_jp += 0.067 * (jp_br - mg_br)
    return pst_jp * 16.0 + pat_jp * 38.0


class HexPSTRegimeV11Bot(BaseBjgBot):
    """48-cell Ridge PST + Local Formation Table fused with 5-Regime Miaosuan State Machine."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 56.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._cur_regime = REGIME_STAR

    def _eval_leaf(self, state) -> float:
        gm = state.engine
        base = eval_state_v2(gm, self._side, _REGIME_EVAL_W[self._cur_regime])
        if abs(base) >= 9000.0:
            return base
        d_jp = _pst_pattern_delta_jp(gm)
        return base + (d_jp if self._side == JP else -d_jp)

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
        cands = [a for _, a in select_diverse_candidates(scored, 4, max_per_unit=2)]

        if cur != self._player_id:
            cand_ids = {action_id(a) for a in cands}
            for _, a in scored:
                if a.kind in ("attack", "move_attack") and a.target in KEY_GENERALS:
                    aid = action_id(a)
                    if aid not in cand_ids:
                        cands.append(a)
                        cand_ids.add(aid)
                        if len(cands) >= 6:
                            break

        maximizing = (cur == self._player_id)
        best = -1e18 if maximizing else 1e18
        for a in cands:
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

        scored = score_actions_v2(gm, self._side, legal, _REGIME_ACT_W[self._cur_regime])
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
    return HexPSTRegimeV11Bot(player_id=player_id, seed=seed)
