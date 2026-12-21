"""RiskSPSA_v2：#1 动态 CVaR 风险测度 × #5 SPSAEvolvedKing（前六强交手不败之王）× 宽幅 Top-7×5 2-ply。

迭代升级（Cycle 16 · 基于第 5 赛季 4,585 局交手矩阵）：
- 4,585 局前六强 H2H 矩阵揭示：`SPSAEvolvedKing` 是全联盟唯一对所有前六强保持不败的均衡之王（vs #1 7-7、vs #2 6-6、vs #3 5-5、vs #4 3-1、vs #6 8-2）！
- 本版本 100% 保留其经 SPSA 进化的 9 维最优权重与 `0.45 × compute_influence_bonus` 空间势场，叠加两项 4,585 局验证过的最强增益：
  1) #1 `RiskMiaosuan` 的动态 CVaR 风险测度（大优 1.45× 防爆冷，劣势 1.38× 搏翻盘）；
  2) 宽幅 **Top-7 × (Top-5 对手应对 + 强制主将攻击)** Anytime 2-ply + `PH_COMBAT` 败方深检（单步硬预算 85ms，零神经网络）。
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
from rl.bots.influence_field import compute_influence_bonus
from rl.bots.risk_cvar import _cvar_aggregate
from rl.bots.spsa_king import _SPSA_ACT_W, _SPSA_EVAL_W

BOT_NAME = "RiskSPSA_v2"
BOT_DESC = (
    "【Cycle16·CVaR×SPSA进化v2】融合 4,585 局前六强交手不败之王 SPSAEvolvedKing 的 SPSA 权重+空间势场、"
    "#1 动态 CVaR 风险测度与宽幅 Top-7×5 2-ply 广度，零神经网络。"
)


class RiskSPSAV2Bot(BaseBjgBot):
    """#5 SPSAEvolvedKing (undefeated H2H vs Top 6) + #1 Dynamic CVaR + Wide Top-7x5 2-ply."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 85.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0

    def _eval_leaf(self, state) -> float:
        gm = state.engine
        base = eval_state_v2(gm, self._side, _SPSA_EVAL_W)
        if abs(base) >= 9000.0:
            return base
        return base + 0.45 * compute_influence_bonus(gm, self._side)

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
        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _SPSA_ACT_W)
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

        root_eval = eval_state_v2(gm, self._side, _SPSA_EVAL_W)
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
                c_dl = min(deadline, t0 + 0.042)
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

        scored = score_actions_v2(gm, self._side, legal, _SPSA_ACT_W)
        cands = select_diverse_candidates(scored, 12, max_per_unit=2)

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

        top7 = ply1_res[:7]
        deep: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        for idx, (v1, _, a) in enumerate(top7):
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

        if len(deep) >= 4:
            deep.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return deep[0][2]
        return ply1_res[0][2]


def make_bot(player_id: int, seed: int):
    return RiskSPSAV2Bot(player_id=player_id, seed=seed)
