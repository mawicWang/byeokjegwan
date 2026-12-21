"""Expectimax2Ply：精确概率 1~2-ply 期望搜索树选手。

策略风格：
- 利用状态克隆与显式机会节点，精确计算战斗骰、重整骰、天气骰与炮击的数学期望。
- 在败方翻面/撤退、进占队列与炮击等微阶段做完备极小极大展开，不浪费搜索深度。
- 采用迭代深化策略：先对 Top-14 多样化候选做全量 1-ply 精确期望，再在时间预算内对 Top-7 深化至 2-ply 推演对手最优应对（单步均耗 ~54ms）。
"""
from __future__ import annotations

import time

from bjg_core import Action
from bjg_core.state import PH_ACT, PH_SETUP
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    SIDE_OF_PLAYER,
    eval_state,
    resolve_micro_and_chance,
    score_actions_fast,
    select_diverse_candidates,
)

BOT_NAME = "Expectimax2Ply"
BOT_DESC = "【v1基准·期望搜索】1~2-ply 迭代深化精确机会节点期望搜索（含微阶段完备展开），零神经网络。"

_EVAL_WEIGHTS = {
    "morale": 1.15,
    "star_proj": 1.25,
    "general_safety": 1.20,
    "general_hunt": 1.15,
    "material": 1.0,
    "position": 1.0,
    "flank": 1.10,
    "tempo": 1.0,
}

_ACT_WEIGHTS = {
    "aggression": 1.05,
    "star_control": 1.10,
    "pinning": 1.05,
    "retreat_block": 1.10,
    "morale_care": 1.05,
}


class ExpectimaxBot(BaseBjgBot):
    """Exact probabilistic 2-ply Expectimax bot with anytime time budget."""

    def __init__(
        self,
        player_id: int,
        seed: int = 0,
        time_budget_ms: float = 75.0,
        k1_ply1: int = 14,
        k1_ply2: int = 7,
        k2_reply: int = 5,
    ):
        super().__init__(player_id, seed)
        self._budget_s = time_budget_ms / 1000.0
        self._k1_ply1 = k1_ply1
        self._k1_ply2 = k1_ply2
        self._k2_reply = k2_reply

    def _eval_leaf(self, state) -> float:
        return eval_state(state.engine, self._side, _EVAL_WEIGHTS)

    def _ply1_value(self, state) -> float:
        """Evaluate after our action: resolve chance + micro-phases, then static eval."""
        return resolve_micro_and_chance(state, self._player_id, self._eval_leaf, max_micro=6)

    def _ply2_after_root(self, state, deadline: float) -> float:
        """Exact expectation over chance/micro-phases, then 1-ply best response."""
        if state.is_terminal():
            r = state.returns()[self._player_id]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)

        if state.is_chance_node():
            val = 0.0
            for outcome, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(outcome)
                val += prob * self._ply2_after_root(nxt, deadline)
            return val

        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            # Resolve micro-phase (combat/advance/bombard) exactly
            cur = state.current_player()
            legal = state.legal_action_objects()
            if len(legal) == 1:
                nxt = state.clone()
                nxt.apply_action(action_id(legal[0]))
                return self._ply2_after_root(nxt, deadline)
            maximizing = (cur == self._player_id)
            best = -1e9 if maximizing else 1e9
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._ply2_after_root(nxt, deadline)
                if maximizing:
                    if v > best:
                        best = v
                else:
                    if v < best:
                        best = v
            return best

        # Reached next PH_ACT / PH_SETUP node
        if time.perf_counter() >= deadline:
            return self._eval_leaf(state)

        cur = state.current_player()
        cur_side = SIDE_OF_PLAYER[cur]
        legal = state.legal_action_objects()
        if not legal:
            return self._eval_leaf(state)

        scored = score_actions_fast(state.engine, cur_side, legal, _ACT_WEIGHTS)
        cands = select_diverse_candidates(scored, self._k2_reply, max_per_unit=2)

        maximizing = (cur == self._player_id)
        best = -1e9 if maximizing else 1e9
        for _, a in cands:
            if time.perf_counter() >= deadline and best > -1e8 and best < 1e8:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v = self._ply1_value(nxt)
            if maximizing:
                if v > best:
                    best = v
            else:
                if v < best:
                    best = v
        return best

    def choose_action(self, state) -> Action:
        t0 = time.perf_counter()
        deadline = t0 + self._budget_s
        gm = state.engine
        s = gm.state
        legal = state.legal_action_objects()

        # Micro-phases (setup / combat / advance / bombard): evaluate ALL legal actions
        if s.phase != PH_ACT:
            best_v = -1e18
            best_acts: list[Action] = []
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                # Use 2-ply if enough budget and small branching
                if len(legal) <= 4 and time.perf_counter() < deadline:
                    v = self._ply2_after_root(nxt, deadline)
                else:
                    v = self._ply1_value(nxt)
                if v > best_v + 1e-6:
                    best_v = v
                    best_acts = [a]
                elif abs(v - best_v) <= 1e-6:
                    best_acts.append(a)
            return self._rng.choice(best_acts)

        # PH_ACT: pre-score & prune to diverse candidates
        scored = score_actions_fast(gm, self._side, legal, _ACT_WEIGHTS)
        cands1 = select_diverse_candidates(scored, self._k1_ply1, max_per_unit=3)

        # Stage 1: Exact 1-ply Expectimax on all K1 candidates (fast, ~15ms)
        ply1_results: list[tuple[float, float, Action]] = []
        for h_sc, a in cands1:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v1 = self._ply1_value(nxt)
            # Immediate winning move shortcut
            if v1 >= 9999.0:
                return a
            ply1_results.append((v1, h_sc, a))

        ply1_results.sort(key=lambda t: (t[0], t[1]), reverse=True)
        best_action = ply1_results[0][2]

        # Stage 2: Refine top K1_ply2 candidates with exact 2-ply Expectimax
        if time.perf_counter() >= deadline:
            return best_action

        top_deep = ply1_results[: self._k1_ply2]
        deep_results: list[tuple[float, float, Action]] = []
        completed_all = True
        for idx, (v1, h_sc, a) in enumerate(top_deep):
            if idx > 0 and time.perf_counter() >= deadline:
                completed_all = False
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v2 = self._ply2_after_root(nxt, deadline)
            if v2 >= 9999.0:
                return a
            deep_results.append((v2, v1, a))

        if not deep_results:
            return best_action

        if completed_all:
            deep_results.sort(key=lambda t: (t[0], t[1]), reverse=True)
            top_v = deep_results[0][0]
            near = [a for v2, _, a in deep_results if v2 >= top_v - 0.15]
            return self._rng.choice(near)

        # If time expired mid-stage-2, still prefer a clearly better 2-ply result
        # among evaluated candidates if we evaluated at least 3
        if len(deep_results) >= 3:
            deep_results.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return deep_results[0][2]
        return best_action


def make_bot(player_id: int, seed: int):
    return ExpectimaxBot(player_id=player_id, seed=seed)
