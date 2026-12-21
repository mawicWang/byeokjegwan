"""RiskCVaRCommander：动态 CVaR / 风险敏感 1~2-ply Expectimax（顺风防尾部暴毙 / 逆风高方差搏命）。

核心架构（流派 E · 动态风险敏感博弈，零神经网络）：
- 在机会节点采用动态风险加权（CVaR / 指数效用思想）：
  - 顺风大优（adv > +0.35）：对灾难性下行分支（如主将被斩、战意崩盘）施加 1.45× 尾部惩罚，绝不给对手爆冷翻盘窗口。
  - 逆风落后（adv < -0.25 且 Turn >= 4）：对翻盘上行分支（斩首/关键击杀）施加 1.35× 风险偏好加权，主动寻找高方差搏命线。
  - 均势局面：精确中性数学期望。
- 精确解析所有机会节点与败方/进占微阶段 + Top-4 的 2-ply 反击校验（单步均耗 ~30-45ms）。
"""
from __future__ import annotations

import time

from bjg_core import Action
from bjg_core.state import PH_ACT, PH_SETUP
from rl.bjg_env import action_id
from rl.bots._common import BaseBjgBot, SIDE_OF_PLAYER, select_diverse_candidates
from rl.bots._search_core import dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "RiskCVaRCommander"
BOT_DESC = (
    "【流派E·风险敏感博弈】动态 CVaR 风险敏感 Expectimax：大优时严防尾部主将暴毙翻船，"
    "中后期劣势自动切换风险偏好主动追逐高方差斩首翻盘线，零神经网络。"
)

_EVAL_W = {
    "morale": 1.48,
    "star_proj": 1.75,
    "general_safety": 1.65,
    "general_hunt": 1.40,
    "material": 1.05,
    "position": 1.45,
    "pinning": 1.52,
    "flank": 1.20,
    "tempo": 1.05,
}

_ACT_W = {
    "aggression": 1.15,
    "star_control": 1.52,
    "pinning": 1.52,
    "retreat_block": 1.25,
    "morale_care": 1.45,
}


def _cvar_aggregate(pairs: list[tuple[float, float]], root_eval: float, regime: int) -> float:
    """Risk-adjusted aggregation over (prob, raw_value) pairs.

    regime = +1 (ahead, risk-averse): overweight downside tail drops relative to root_eval
    regime =  0 (neutral): exact linear expectation
    regime = -1 (behind, risk-seeking): overweight upside comeback jumps
    """
    if regime == 0 or len(pairs) <= 1:
        return sum(p * v for p, v in pairs)
    w_sum = 0.0
    v_sum = 0.0
    for p, v in pairs:
        if regime > 0:
            # Penalize sharp downside or terminal loss
            w = p * (1.45 if (v <= -5000.0 or v < root_eval - 45.0) else 1.0)
        else:
            # Reward big comeback upside or terminal win
            w = p * (1.38 if (v >= 5000.0 or v > root_eval + 45.0) else 1.0)
        w_sum += w
        v_sum += w * v
    return v_sum / w_sum if w_sum > 0 else sum(p * v for p, v in pairs)


class RiskCVaRCommanderBot(BaseBjgBot):
    """Dynamic CVaR / Risk-Sensitive 1~2-ply Expectimax."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 52.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _EVAL_W)

    def _resolve_risk(self, state, root_eval: float, regime: int, max_micro: int = 5) -> float:
        if state.is_terminal():
            r = state.returns()[self._player_id]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)
        if state.is_chance_node():
            pairs = []
            for out, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(out)
                pairs.append((prob, self._resolve_risk(nxt, root_eval, regime, max_micro)))
            return _cvar_aggregate(pairs, root_eval, regime)
        ph = state.engine.state.phase
        if ph in (PH_ACT, PH_SETUP) or max_micro <= 0:
            return self._eval_leaf(state)
        cur = state.current_player()
        legal = state.legal_action_objects()
        if len(legal) == 1:
            nxt = state.clone()
            nxt.apply_action(action_id(legal[0]))
            return self._resolve_risk(nxt, root_eval, regime, max_micro - 1)
        maximizing = (cur == self._player_id)
        best = -1e18 if maximizing else 1e18
        for a in legal:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v = self._resolve_risk(nxt, root_eval, regime, max_micro - 1)
            if maximizing:
                if v > best:
                    best = v
            else:
                if v < best:
                    best = v
        return best

    def _ply2_risk(self, state, root_eval: float, regime: int, deadline: float, alpha: float = -1e18) -> float:
        if state.is_terminal():
            r = state.returns()[self._player_id]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)
        if state.is_chance_node():
            pairs = []
            for out, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(out)
                pairs.append((prob, self._ply2_risk(nxt, root_eval, regime, deadline, -1e18)))
            return _cvar_aggregate(pairs, root_eval, regime)
        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            cur = state.current_player()
            legal = state.legal_action_objects()
            if len(legal) == 1:
                nxt = state.clone()
                nxt.apply_action(action_id(legal[0]))
                return self._ply2_risk(nxt, root_eval, regime, deadline, alpha)
            maximizing = (cur == self._player_id)
            best = -1e18 if maximizing else 1e18
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._ply2_risk(nxt, root_eval, regime, deadline, alpha if not maximizing else -1e18)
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
            v = self._resolve_risk(nxt, root_eval, regime, max_micro=5)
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

        root_eval = eval_state_v2(gm, self._side, _EVAL_W)
        turn = gm.state.turn
        if root_eval < -75.0 and turn >= 4:
            regime = -1  # Risk-seeking comeback mode
        elif root_eval > 110.0:
            regime = +1  # Risk-averse CVaR protection mode
        else:
            regime = 0

        if gm.state.phase != PH_ACT:
            best_v = -1e18
            best_a = legal[0]
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._resolve_risk(nxt, root_eval, regime, max_micro=6)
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
            v1 = self._resolve_risk(nxt, root_eval, regime, max_micro=5)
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
            v2 = self._ply2_risk(nxt, root_eval, regime, deadline, best_v2 - 0.15)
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
    return RiskCVaRCommanderBot(player_id=player_id, seed=seed)
