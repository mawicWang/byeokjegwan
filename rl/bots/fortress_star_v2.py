"""FortressStar_v2：阵地控场 + 明军黄星压迫 + 轻量 2-ply 反击校验版选手。

迭代升级（基于首轮 295 局联赛日志）：
- 保留 v1（首轮 Elo #1）极快的阵地控场、小丸山/望客岘制高点死守与侧翼牵制核心。
- 针对 v1 执明军全部 5 场失利均为 `turn8_track` 的短板：强化明军中后期黄星 7 格占领压迫、精确第 8 回合战意线投影及日军畏战区间（2/3）打压。
- 新增对 Top-4 候选的轻量 2-ply 对手最优反击校验，提前规避隆景/李如松被反手集火斩首与黄星被清空风险（单步均耗 ~25-40ms）。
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

BOT_NAME = "FortressStar_v2"
BOT_DESC = "【v2升级·黄星堡垒】强化明军 T4~8 黄星 7 格压迫与日军畏战打压 + Top-4 轻量 2-ply 反击校验。"

_V2_EVAL_W = {
    "morale": 1.55,
    "star_proj": 1.85,
    "general_safety": 1.65,
    "general_hunt": 1.05,
    "material": 1.05,
    "position": 1.55,
    "pinning": 1.65,
    "flank": 1.10,
    "tempo": 1.00,
}

_V2_ACT_W = {
    "aggression": 0.95,
    "star_control": 1.70,
    "pinning": 1.70,
    "retreat_block": 1.00,
    "morale_care": 1.55,
}


class FortressStarV2Bot(BaseBjgBot):
    """Upgraded FortressStar with asymmetric MING Star pressure & selective 2-ply safety check."""

    def __init__(
        self,
        player_id: int,
        seed: int = 0,
        k1_ply1: int = 10,
        k1_ply2: int = 4,
        k2_reply: int = 4,
        budget_ms: float = 48.0,
    ):
        super().__init__(player_id, seed)
        self._k1_ply1 = k1_ply1
        self._k1_ply2 = k1_ply2
        self._k2_reply = k2_reply
        self._budget_s = budget_ms / 1000.0

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _V2_EVAL_W)

    def _ply1_value(self, state) -> float:
        return resolve_micro_and_chance(state, self._player_id, self._eval_leaf, max_micro=6)

    def _ply2_check(self, state, deadline: float, alpha: float = -1e18) -> float:
        if state.is_terminal():
            r = state.returns()[self._player_id]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)

        if state.is_chance_node():
            val = 0.0
            for outcome, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(outcome)
                val += prob * self._ply2_check(nxt, deadline, -1e18)
            return val

        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            cur = state.current_player()
            legal = state.legal_action_objects()
            if len(legal) == 1:
                nxt = state.clone()
                nxt.apply_action(action_id(legal[0]))
                return self._ply2_check(nxt, deadline, alpha)
            maximizing = (cur == self._player_id)
            best = -1e9 if maximizing else 1e9
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._ply2_check(nxt, deadline, alpha if not maximizing else -1e18)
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
                v = self._ply1_value(nxt)
                if v > best_v + 1e-6:
                    best_v = v
                    best_acts = [a]
                elif abs(v - best_v) <= 1e-6:
                    best_acts.append(a)
            return self._rng.choice(best_acts)

        scored = score_actions_v2(gm, self._side, legal, _V2_ACT_W)
        cands1 = select_diverse_candidates(scored, self._k1_ply1, max_per_unit=2)

        ply1_res: list[tuple[float, float, Action]] = []
        for h_sc, a in cands1:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v1 = self._ply1_value(nxt)
            if v1 >= 9999.0:
                return a
            ply1_res.append((v1, h_sc, a))

        ply1_res.sort(key=lambda t: (t[0], t[1]), reverse=True)
        if time.perf_counter() >= deadline:
            return ply1_res[0][2]

        # Selective 2-ply counter-attack check on Top-4
        top4 = ply1_res[: self._k1_ply2]
        deep_res: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        for idx, (v1, h_sc, a) in enumerate(top4):
            if idx > 0 and time.perf_counter() >= deadline:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v2 = self._ply2_check(nxt, deadline, best_v2 - 0.15)
            if v2 >= 9999.0:
                return a
            if v2 > best_v2:
                best_v2 = v2
            deep_res.append((v2, v1, a))

        if len(deep_res) == len(top4):
            deep_res.sort(key=lambda t: (t[0], t[1]), reverse=True)
            top_v = deep_res[0][0]
            near = [a for v2, _, a in deep_res if v2 >= top_v - 0.15]
            return self._rng.choice(near)
        return ply1_res[0][2]


def make_bot(player_id: int, seed: int):
    return FortressStarV2Bot(player_id=player_id, seed=seed)
