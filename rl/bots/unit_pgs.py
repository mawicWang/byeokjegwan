"""UnitPGSCommander：逐单位分工的 Portfolio Greedy Search (PGS) 坐标下降协同规划器。

核心架构（流派 D · MicroRTS 逐单位 PGS，零神经网络）：
- 与全军共用同一套脚本的 Puppet Search 不同，本选手为场上**每支未激活部队独立分配专属战术脚本**：
  - `ASSASSIN`（斩首堵退路）、`STAR_HOLDER`（占领/死守黄星 7 格）、`FLANK_PINNER`（侧翼牵制护主）、`BALANCED`（综合推进）。
- 每步通过坐标下降（Coordinate Descent / Hill Climbing）轮流切换关键未激活单位的脚本，经 3 步多单位协同前瞻推演评估全军分工总收益，找到最优“单位-脚本分工矩阵”并执行最优首动（单步预算 65ms）。
"""
from __future__ import annotations

import time

from bjg_core import Action
from bjg_core.state import PH_ACT, PH_SETUP
from rl.bjg_env import action_id
from rl.bots._common import BaseBjgBot, SIDE_OF_PLAYER, resolve_micro_and_chance, select_diverse_candidates
from rl.bots._search_core import dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "UnitPGSCommander"
BOT_DESC = (
    "【流派D·逐单位PGS分工】MicroRTS 完整版 Portfolio Greedy Search：为每支部队独立分配"
    "斩首/守星/牵制/平衡脚本，通过坐标下降 + 多步前瞻优化全军协同分工，零神经网络。"
)

_SCRIPTS: tuple[dict[str, float], ...] = (
    {"aggression": 1.70, "star_control": 1.05, "pinning": 1.00, "retreat_block": 1.85, "morale_care": 1.05},  # 0: ASSASSIN
    {"aggression": 0.90, "star_control": 1.95, "pinning": 1.50, "retreat_block": 1.00, "morale_care": 1.55},  # 1: STAR_HOLDER
    {"aggression": 0.85, "star_control": 1.50, "pinning": 2.00, "retreat_block": 0.95, "morale_care": 1.75},  # 2: FLANK_PINNER
    {"aggression": 1.15, "star_control": 1.55, "pinning": 1.52, "retreat_block": 1.22, "morale_care": 1.45},  # 3: BALANCED
)

_EVAL_W = {
    "morale": 1.50,
    "star_proj": 1.78,
    "general_safety": 1.62,
    "general_hunt": 1.35,
    "material": 1.05,
    "position": 1.45,
    "pinning": 1.55,
    "flank": 1.20,
    "tempo": 1.08,
}


class UnitPGSCommanderBot(BaseBjgBot):
    """Per-unit Portfolio Greedy Search with Coordinate Descent over unit-script assignments."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 64.0, rollout_plies: int = 3):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._rollout_plies = rollout_plies

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _EVAL_W)

    def _pick_by_assignment(self, state, unit_scripts: dict[str, int]) -> Action:
        """Pick the highest-scoring legal action when each unit follows its assigned script."""
        gm = state.engine
        legal = dedup_actions(gm, state.legal_action_objects())
        if len(legal) == 1:
            return legal[0]
        cur_p = state.current_player()
        cur_side = SIDE_OF_PLAYER[cur_p]
        if cur_p != self._player_id:
            return score_actions_v2(gm, cur_side, legal, _SCRIPTS[3])[0][1]

        # Group legal actions by unit and score each unit's actions with ITS assigned script
        by_script: dict[int, list[Action]] = {}
        for a in legal:
            s_idx = unit_scripts.get(a.unit, 3)
            by_script.setdefault(s_idx, []).append(a)

        best_sc = -1e18
        best_a = legal[0]
        for s_idx, sub_legal in by_script.items():
            top_sc, top_a = score_actions_v2(gm, cur_side, sub_legal, _SCRIPTS[s_idx])[0]
            if top_sc > best_sc:
                best_sc = top_sc
                best_a = top_a
        return best_a

    def _advance_micro(self, state) -> object:
        cur = state.clone()
        guard = 0
        while not cur.is_terminal() and guard < 8:
            guard += 1
            if cur.is_chance_node():
                outs = cur.chance_outcomes()
                cur.apply_action(max(outs, key=lambda x: x[1])[0])
                continue
            if cur.engine.state.phase in (PH_ACT, PH_SETUP):
                break
            lg = cur.legal_action_objects()
            if not lg:
                break
            if len(lg) == 1:
                cur.apply_action(action_id(lg[0]))
            else:
                sc = score_actions_v2(cur.engine, SIDE_OF_PLAYER[cur.current_player()], lg, _SCRIPTS[3])
                cur.apply_action(action_id(sc[0][1]))
        return cur

    def _eval_assignment(self, root_state, first_a: Action, unit_scripts: dict[str, int], deadline: float) -> float:
        nxt = root_state.clone()
        nxt.apply_action(action_id(first_a))
        ev1 = resolve_micro_and_chance(nxt, self._player_id, self._eval_leaf, max_micro=5)
        if ev1 >= 9999.0 or ev1 <= -9999.0 or time.perf_counter() >= deadline:
            return ev1

        cur = self._advance_micro(nxt)
        for _ in range(self._rollout_plies - 1):
            if cur.is_terminal() or time.perf_counter() >= deadline:
                break
            a = self._pick_by_assignment(cur, unit_scripts)
            cur.apply_action(action_id(a))
            cur = self._advance_micro(cur)

        ev_end = resolve_micro_and_chance(cur, self._player_id, self._eval_leaf, max_micro=4)
        return 0.45 * ev1 + 0.55 * ev_end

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
                v = resolve_micro_and_chance(nxt, self._player_id, self._eval_leaf, max_micro=6)
                if v > best_v:
                    best_v = v
                    best_a = a
            return best_a

        # Identify active units that have legal non-wait actions
        act_units = sorted({a.unit for a in legal if a.unit is not None})
        # Initialize all units to BALANCED (script 3)
        assignment: dict[str, int] = {uid: 3 for uid in act_units}

        best_a = self._pick_by_assignment(state, assignment)
        best_v = self._eval_assignment(state, best_a, assignment, deadline)
        if best_v >= 9999.0:
            return best_a

        # Coordinate Descent (PGS): optimize each unit's script assignment one by one!
        tested_first_aids = {action_id(best_a)}
        for uid in act_units:
            if time.perf_counter() >= deadline:
                break
            cur_best_s = assignment[uid]
            for s_idx in range(len(_SCRIPTS)):
                if s_idx == cur_best_s or time.perf_counter() >= deadline:
                    continue
                assignment[uid] = s_idx
                cand_a = self._pick_by_assignment(state, assignment)
                v = self._eval_assignment(state, cand_a, assignment, deadline)
                tested_first_aids.add(action_id(cand_a))
                if v >= 9999.0:
                    return cand_a
                if v > best_v:
                    best_v = v
                    best_a = cand_a
                    cur_best_s = s_idx
            assignment[uid] = cur_best_s

        # Safety net: also check top-4 balanced candidates if not already evaluated
        if time.perf_counter() < deadline:
            scored_b = score_actions_v2(gm, self._side, legal, _SCRIPTS[3])
            for _, a in select_diverse_candidates(scored_b, 5, max_per_unit=2):
                if time.perf_counter() >= deadline:
                    break
                if action_id(a) in tested_first_aids:
                    continue
                v = self._eval_assignment(state, a, assignment, deadline)
                if v > best_v:
                    best_v = v
                    best_a = a

        return best_a


def make_bot(player_id: int, seed: int):
    return UnitPGSCommanderBot(player_id=player_id, seed=seed)
