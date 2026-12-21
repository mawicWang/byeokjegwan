"""RiskExpectimax_v2：#1 RiskMiaosuan (CVaR+5态) × #4 Expectimax2Ply_v2 (宽幅 Top-8×6 2-ply，全联盟日军第一 68%)。

迭代升级（Cycle 14 · 基于第 5 赛季 4,585 局大样本高置信战报）：
- 4,585 局（每选手 200+ 局，±52 Elo 置信区间）揭示两大核心规律：
  1) 动态 CVaR 尾部风险测度是高分段最强提分器：`RiskMiaosuan_v1_1` 以 **1413.2 Elo (68.0%)** 登顶全联盟第一，领先纯均值版 `MiaosuanRegimeAI` (1339.4) 高达 **+74 Elo**！
  2) 宽幅 2-ply（`Expectimax2Ply_v2` Top-8×6）拿下全联盟最高日军胜率 **68%**（76/112），显著优于窄分支 3-ply。
- 本版本将两者直接结合：
  - 保留 #1 的 5 态战略状态机与非对称 CVaR 机会节点风险聚合（大优 1.45× 防尾部暴毙，中后期劣势 1.38× 搏高方差翻盘）；
  - 将 2-ply 搜索扩宽至 **Top-8 × (Top-6 对手应对 + 强制主将斩首反击)**，配合 Anytime 不丢结果与 `PH_COMBAT` 败方深检（单步硬预算 92ms，均耗 ~65ms，零神经网络）。
"""
from __future__ import annotations

import time

from bjg_core import Action
from bjg_core.state import PH_ACT, PH_COMBAT, PH_SETUP
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    KEY_GENERALS,
    SIDE_OF_PLAYER,
    select_diverse_candidates,
)
from rl.bots._search_core import dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2
from rl.bots.miaosuan_regime import (
    REGIME_STAR,
    _REGIME_ACT_W,
    _REGIME_EVAL_W,
    classify_regime,
)
from rl.bots.risk_cvar import _cvar_aggregate

BOT_NAME = "RiskExpectimax_v2"
BOT_DESC = (
    "【Cycle14·宽幅CVaR期望树v2】基于 4,585 局大样本洞察：融合 #1 RiskMiaosuan 的动态 CVaR 风险测度"
    "与 5 态战略状态机 + #1 日军 Expectimax2Ply_v2 的宽幅 Top-8×6 2-ply 广度，零神经网络。"
)


class RiskExpectimaxV2Bot(BaseBjgBot):
    """#1 CVaR + 5-Regime fused with #1-JP Wide Top-8x6 2-ply Expectimax."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 92.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._cur_regime = REGIME_STAR

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _REGIME_EVAL_W[self._cur_regime])

    def _resolve_risk(self, state, root_eval: float, risk_mode: int, max_micro: int = 5) -> float:
        if state.is_terminal():
            r = state.returns()[self._player_id]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)
        if state.is_chance_node():
            pairs = []
            for out, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(out)
                pairs.append((prob, self._resolve_risk(nxt, root_eval, risk_mode, max_micro)))
            return _cvar_aggregate(pairs, root_eval, risk_mode)
        ph = state.engine.state.phase
        if ph in (PH_ACT, PH_SETUP) or max_micro <= 0:
            return self._eval_leaf(state)
        cur = state.current_player()
        legal = state.legal_action_objects()
        if len(legal) == 1:
            nxt = state.clone()
            nxt.apply_action(action_id(legal[0]))
            return self._resolve_risk(nxt, root_eval, risk_mode, max_micro - 1)
        maximizing = (cur == self._player_id)
        best = -1e18 if maximizing else 1e18
        for a in legal:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v = self._resolve_risk(nxt, root_eval, risk_mode, max_micro - 1)
            if maximizing:
                if v > best:
                    best = v
            else:
                if v < best:
                    best = v
        return best

    def _ply2_wide(self, state, root_eval: float, risk_mode: int, deadline: float, alpha: float = -1e18) -> float:
        if state.is_terminal():
            r = state.returns()[self._player_id]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)
        if state.is_chance_node():
            pairs = []
            for out, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(out)
                pairs.append((prob, self._ply2_wide(nxt, root_eval, risk_mode, deadline, -1e18)))
            return _cvar_aggregate(pairs, root_eval, risk_mode)
        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            cur = state.current_player()
            legal = state.legal_action_objects()
            if len(legal) == 1:
                nxt = state.clone()
                nxt.apply_action(action_id(legal[0]))
                return self._ply2_wide(nxt, root_eval, risk_mode, deadline, alpha)
            maximizing = (cur == self._player_id)
            best = -1e18 if maximizing else 1e18
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._ply2_wide(nxt, root_eval, risk_mode, deadline, alpha if not maximizing else -1e18)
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
        cands = [a for _, a in select_diverse_candidates(scored, 6, max_per_unit=2)]

        if cur != self._player_id:
            cids = {action_id(a) for a in cands}
            for _, a in scored:
                if a.kind in ("attack", "move_attack") and a.target in KEY_GENERALS:
                    aid = action_id(a)
                    if aid not in cids:
                        cands.append(a)
                        cids.add(aid)
                        if len(cands) >= 8:
                            break

        maximizing = (cur == self._player_id)
        best = -1e18 if maximizing else 1e18
        for a in cands:
            if time.perf_counter() >= deadline and -1e12 < best < 1e12:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v = self._resolve_risk(nxt, root_eval, risk_mode, max_micro=5)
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
        root_eval = eval_state_v2(gm, self._side, _REGIME_EVAL_W[self._cur_regime])
        turn = gm.state.turn
        if root_eval < -70.0 and turn >= 4:
            risk_mode = -1
        elif root_eval > 105.0:
            risk_mode = +1
        else:
            risk_mode = 0

        if gm.state.phase != PH_ACT:
            m0 = []
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                m0.append((self._resolve_risk(nxt, root_eval, risk_mode, max_micro=6), a))
            m0.sort(key=lambda t: t[0], reverse=True)
            if gm.state.phase == PH_COMBAT and len(m0) <= 4 and time.perf_counter() < deadline:
                c_dl = min(deadline, t0 + 0.045)
                best_v, best_a = -1e18, m0[0][1]
                for v0, a in m0:
                    if v0 <= -9000.0 or time.perf_counter() >= c_dl:
                        continue
                    nxt = state.clone()
                    nxt.apply_action(action_id(a))
                    v2 = self._ply2_wide(nxt, root_eval, risk_mode, c_dl, best_v - 0.15)
                    if v2 > best_v:
                        best_v, best_a = v2, a
                return best_a
            return m0[0][1]

        scored = score_actions_v2(gm, self._side, legal, _REGIME_ACT_W[self._cur_regime])
        cands = select_diverse_candidates(scored, 14, max_per_unit=3)

        ply1_res: list[tuple[float, float, Action]] = []
        for h_sc, a in cands:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v1 = self._resolve_risk(nxt, root_eval, risk_mode, max_micro=5)
            if v1 >= 9999.0:
                return a
            ply1_res.append((v1, h_sc, a))

        ply1_res.sort(key=lambda t: (t[0], t[1]), reverse=True)
        if time.perf_counter() >= deadline:
            return ply1_res[0][2]

        top8 = ply1_res[:8]
        deep: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        for idx, (v1, _, a) in enumerate(top8):
            if idx > 0 and time.perf_counter() >= deadline:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v2 = self._ply2_wide(nxt, root_eval, risk_mode, deadline, best_v2 - 0.15)
            if v2 >= 9999.0:
                return a
            if v2 > best_v2:
                best_v2 = v2
            deep.append((v2, v1, a))

        if len(deep) >= 4:
            deep.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return deep[0][2]
        return ply1_res[0][2]


def make_bot(player_id: int, seed: int):
    return RiskExpectimaxV2Bot(player_id=player_id, seed=seed)
