"""SPSAEvolvedKing：离线纯数学 SPSA（同时扰动随机逼近）黑盒对战进化权重选手。

核心架构（流派 F · Stockfish Fishtest 式纯数学 SPSA 进化，零神经网络）：
- 通过 `tools/spsa_tune.py` 在双边扰动成对实战对局中执行 18 轮 SPSA 梯度进化，自动优化 9 维核心兵棋评估权重，并直接以纯标量常量固化进代码。
- 结合 6 层六角格空间势场轻量融合 + Top-10 精确 1-ply 期望 + Top-4 的 2-ply 极小极大反击校验（单步均耗 ~35-50ms），稳健扎实、零神经网络。
"""
from __future__ import annotations

import time

from bjg_core import Action
from bjg_core.state import PH_ACT, PH_SETUP
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    SIDE_OF_PLAYER,
    resolve_micro_and_chance,
    select_diverse_candidates,
)
from rl.bots._search_core import dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2
from rl.bots.influence_field import compute_influence_bonus

BOT_NAME = "SPSAEvolvedKing"
BOT_DESC = (
    "【流派F·SPSA进化调参】离线纯数学 SPSA（Simultaneous Perturbation Stochastic Approximation）"
    "实战双边扰动进化出的最优线性权重 + 空间势场融合 + 2-ply 精确校验，零神经网络。"
)

# Pure-math SPSA-evolved weights (from tools/spsa_tune.py, 18 iters x 6 paired games)
_SPSA_EVAL_W = {
    "morale": 1.5336,
    "star_proj": 1.8034,
    "general_safety": 1.6622,
    "general_hunt": 1.3834,
    "material": 1.1074,
    "position": 1.4089,
    "pinning": 1.5488,
    "flank": 1.2884,
    "tempo": 1.0971,
}

_SPSA_ACT_W = {
    "aggression": 1.20,
    "star_control": 1.62,
    "pinning": 1.58,
    "retreat_block": 1.32,
    "morale_care": 1.50,
}


class SPSAEvolvedKingBot(BaseBjgBot):
    """SPSA-evolved pure-math weights + spatial field blend + 2-ply exact verification."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 54.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0

    def _eval_leaf(self, state) -> float:
        gm = state.engine
        base = eval_state_v2(gm, self._side, _SPSA_EVAL_W)
        if abs(base) >= 9000.0:
            return base
        return base + 0.45 * compute_influence_bonus(gm, self._side)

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
        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _SPSA_ACT_W)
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

        scored = score_actions_v2(gm, self._side, legal, _SPSA_ACT_W)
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
    return SPSAEvolvedKingBot(player_id=player_id, seed=seed)
