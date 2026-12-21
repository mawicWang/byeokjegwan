"""RiskMiaosuan_v1_1：动态 CVaR 零主将暴毙保护 × 庙算 5 态战略状态机 + Anytime 2-ply 进化版。

迭代升级（Cycle 9 · 基于第 3 赛季 1,694 局战报）：
- 联赛深度复盘发现隐藏神技：`RiskCVaRCommander` 48 局实现 **0 次隆景阵亡、0 次李如松阵亡**，但其 14 场失利中有 10 场为 `turn8_track`（静态权重残局保线不足）。
- 本版本将 `RiskCVaRCommander` 的非对称 CVaR 尾部风险测度（大优 1.45× 下行惩罚防爆冷、劣势 1.38× 上行加权搏翻盘）与实时榜 #1 `MiaosuanRegimeAI` 的 5 态战略状态机深度融合，并接入 Anytime 完整 Top-5×5 2-ply 与强制主将攻击校验（单步预算 68ms，零神经网络）。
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

BOT_NAME = "RiskMiaosuan_v1_1"
BOT_DESC = (
    "【Cycle9·CVaR×庙算v1.1】融合 RiskCVaRCommander（48 局零主将阵亡）的动态尾部风险测度与 "
    "#1 庙算 5 态战略状态机 + Anytime Top-5×5 2-ply + 战斗败方深检，零神经网络。"
)


class RiskMiaosuanV11Bot(BaseBjgBot):
    """Dynamic CVaR Risk-Sensitive 5-Regime Commander with Anytime Top-5x5 2-ply."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 68.0):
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

    def _ply2_risk(self, state, root_eval: float, risk_mode: int, deadline: float, alpha: float = -1e18) -> float:
        if state.is_terminal():
            r = state.returns()[self._player_id]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)
        if state.is_chance_node():
            pairs = []
            for out, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(out)
                pairs.append((prob, self._ply2_risk(nxt, root_eval, risk_mode, deadline, -1e18)))
            return _cvar_aggregate(pairs, root_eval, risk_mode)
        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            cur = state.current_player()
            legal = state.legal_action_objects()
            if len(legal) == 1:
                nxt = state.clone()
                nxt.apply_action(action_id(legal[0]))
                return self._ply2_risk(nxt, root_eval, risk_mode, deadline, alpha)
            maximizing = (cur == self._player_id)
            best = -1e18 if maximizing else 1e18
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._ply2_risk(nxt, root_eval, risk_mode, deadline, alpha if not maximizing else -1e18)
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
        cands = [a for _, a in select_diverse_candidates(scored, 5, max_per_unit=2)]

        if cur != self._player_id:
            cids = {action_id(a) for a in cands}
            for _, a in scored:
                if a.kind in ("attack", "move_attack") and a.target in KEY_GENERALS:
                    aid = action_id(a)
                    if aid not in cids:
                        cands.append(a)
                        cids.add(aid)
                        if len(cands) >= 7:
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
        if root_eval < -75.0 and turn >= 4:
            risk_mode = -1  # Comeback risk-seeking
        elif root_eval > 110.0:
            risk_mode = +1  # Leading CVaR protection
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
                c_dl = min(deadline, t0 + 0.040)
                best_v, best_a = -1e18, m0[0][1]
                for v0, a in m0:
                    if v0 <= -9000.0 or time.perf_counter() >= c_dl:
                        continue
                    nxt = state.clone()
                    nxt.apply_action(action_id(a))
                    v2 = self._ply2_risk(nxt, root_eval, risk_mode, c_dl, best_v - 0.15)
                    if v2 > best_v:
                        best_v, best_a = v2, a
                return best_a
            return m0[0][1]

        scored = score_actions_v2(gm, self._side, legal, _REGIME_ACT_W[self._cur_regime])
        cands = select_diverse_candidates(scored, 11, max_per_unit=2)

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

        top5 = ply1_res[:5]
        deep: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        for idx, (v1, _, a) in enumerate(top5):
            if idx > 0 and time.perf_counter() >= deadline:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v2 = self._ply2_risk(nxt, root_eval, risk_mode, deadline, best_v2 - 0.15)
            if v2 >= 9999.0:
                return a
            if v2 > best_v2:
                best_v2 = v2
            deep.append((v2, v1, a))

        if len(deep) >= 3:
            deep.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return deep[0][2]
        return ply1_res[0][2]


def make_bot(player_id: int, seed: int):
    return RiskMiaosuanV11Bot(player_id=player_id, seed=seed)
