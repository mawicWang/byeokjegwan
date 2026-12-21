"""Expectimax2Ply_v2：融合阵地牵制评估与精确 2-ply 期望搜索的迭代版选手。

迭代升级（基于首轮 295 局联赛日志）：
- 吸收 FortressStar 的侧翼牵制抵消、小丸山/望客岘制高点凝聚力与黄星 7 格/2 格投影评估，补足 v1 在阵地拉锯中的失分。
- 强化明军第 4~8 回合黄星强占与第 8 回合精确战意线投影，减少明军 `turn8_track` 与 `morale_above_8` 败局。
- 保持 Anytime 1-ply(Top-14) → 2-ply(Top-8 × 6 应对) 精确机会节点期望搜索，并引入对手威胁感知排序（单步均耗 ~60-85ms）。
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
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "Expectimax2Ply_v2"
BOT_DESC = "【v2升级·阵地期望树】融合侧翼牵制/制高点凝聚/T8 精确战意投影的 2-ply 期望搜索 + 确定性 Alpha 剪枝。"

_V2_EVAL_W = {
    "morale": 1.45,
    "star_proj": 1.70,
    "general_safety": 1.60,
    "general_hunt": 1.30,
    "material": 1.05,
    "position": 1.45,
    "pinning": 1.50,
    "flank": 1.15,
    "tempo": 1.05,
}

_V2_ACT_W = {
    "aggression": 1.10,
    "star_control": 1.50,
    "pinning": 1.50,
    "retreat_block": 1.15,
    "morale_care": 1.40,
}


class ExpectimaxV2Bot(BaseBjgBot):
    """Exact 2-ply Expectimax powered by league-calibrated Fortress/Star v2 evaluation."""

    def __init__(
        self,
        player_id: int,
        seed: int = 0,
        time_budget_ms: float = 85.0,
        k1_ply1: int = 14,
        k1_ply2: int = 8,
        k2_reply: int = 6,
    ):
        super().__init__(player_id, seed)
        self._budget_s = time_budget_ms / 1000.0
        self._k1_ply1 = k1_ply1
        self._k1_ply2 = k1_ply2
        self._k2_reply = k2_reply

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _V2_EVAL_W)

    def _ply1_value(self, state) -> float:
        return resolve_micro_and_chance(state, self._player_id, self._eval_leaf, max_micro=6)

    def _ply2_after_root(self, state, deadline: float, alpha: float = -1e18) -> float:
        if state.is_terminal():
            r = state.returns()[self._player_id]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)

        if state.is_chance_node():
            val = 0.0
            for outcome, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(outcome)
                # No alpha cutoff across stochastic chance nodes
                val += prob * self._ply2_after_root(nxt, deadline, -1e18)
            return val

        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            cur = state.current_player()
            legal = state.legal_action_objects()
            if len(legal) == 1:
                nxt = state.clone()
                nxt.apply_action(action_id(legal[0]))
                return self._ply2_after_root(nxt, deadline, alpha)
            maximizing = (cur == self._player_id)
            best = -1e9 if maximizing else 1e9
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._ply2_after_root(nxt, deadline, alpha if not maximizing else -1e18)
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
        cur_side = SIDE_OF_PLAYER[cur]
        legal = state.legal_action_objects()
        if not legal:
            return self._eval_leaf(state)

        scored = score_actions_v2(state.engine, cur_side, legal, _V2_ACT_W)
        cands = select_diverse_candidates(scored, self._k2_reply, max_per_unit=2)

        maximizing = (cur == self._player_id)
        best = -1e9 if maximizing else 1e9
        for _, a in cands:
            if time.perf_counter() >= deadline and -1e8 < best < 1e8:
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
                    if best <= alpha:
                        break
        return best

    def choose_action(self, state) -> Action:
        t0 = time.perf_counter()
        deadline = t0 + self._budget_s
        gm = state.engine
        legal = state.legal_action_objects()

        if gm.state.phase != PH_ACT:
            best_v = -1e18
            best_acts: list[Action] = []
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                if len(legal) <= 4 and time.perf_counter() < deadline:
                    v = self._ply2_after_root(nxt, deadline, best_v - 0.1)
                else:
                    v = self._ply1_value(nxt)
                if v > best_v + 1e-6:
                    best_v = v
                    best_acts = [a]
                elif abs(v - best_v) <= 1e-6:
                    best_acts.append(a)
            return self._rng.choice(best_acts)

        scored = score_actions_v2(gm, self._side, legal, _V2_ACT_W)
        cands1 = select_diverse_candidates(scored, self._k1_ply1, max_per_unit=3)

        # Stage 1: Exact 1-ply Expectimax on Top-14
        ply1_results: list[tuple[float, float, Action]] = []
        for h_sc, a in cands1:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v1 = self._ply1_value(nxt)
            if v1 >= 9999.0:
                return a
            ply1_results.append((v1, h_sc, a))

        ply1_results.sort(key=lambda t: (t[0], t[1]), reverse=True)
        best_action = ply1_results[0][2]

        if time.perf_counter() >= deadline:
            return best_action

        # Stage 2: Exact 2-ply Expectimax with alpha cutoff on deterministic branches
        top_deep = ply1_results[: self._k1_ply2]
        deep_results: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        completed_all = True
        for idx, (v1, h_sc, a) in enumerate(top_deep):
            if idx > 0 and time.perf_counter() >= deadline:
                completed_all = False
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v2 = self._ply2_after_root(nxt, deadline, best_v2 - 0.15)
            if v2 >= 9999.0:
                return a
            if v2 > best_v2:
                best_v2 = v2
            deep_results.append((v2, v1, a))

        if not deep_results:
            return best_action

        if completed_all or len(deep_results) >= 4:
            deep_results.sort(key=lambda t: (t[0], t[1]), reverse=True)
            top_v = deep_results[0][0]
            near = [a for v2, _, a in deep_results if v2 >= top_v - 0.15]
            return self._rng.choice(near)
        return best_action


def make_bot(player_id: int, seed: int):
    return ExpectimaxV2Bot(player_id=player_id, seed=seed)
