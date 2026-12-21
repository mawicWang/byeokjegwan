"""StochasticBeam_v1_1：对手双最坏反击校验 + 非对称黄星势场的升级版随机束搜索。

迭代升级（Track B · 基于 996 局真实联赛战报）：
- 保留 StochasticBeamBot 对 StrongHeuristic 12/12 完胜且明军 0 主将阵亡的长视界束搜索骨架。
- 修复 v1 在对抗强对手时因“对手仅推演 Top-1 响应”漏算次优反击的短板：第 2 层对对手展开 Top-2 最坏反击取最小值（Minimax-Beam），再继续束前瞻至 4~5 步直达回合末黄星结算。
- 75ms 硬时间守卫，零神经网络。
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
from rl.bots._search_core import dedup_actions, state_hash
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "StochasticBeam_v1_1"
BOT_DESC = (
    "【流派D·Minimax束搜索v1.1】在随机束搜索第 2 层引入对手 Top-2 最坏反击极小化（Minimax-Beam），"
    "兼顾抗反击稳健性与 4~5 步长视界黄星结算前瞻，零神经网络。"
)

_EVAL_W = {
    "morale": 1.55,
    "star_proj": 1.85,
    "general_safety": 1.68,
    "general_hunt": 1.35,
    "material": 1.05,
    "position": 1.48,
    "pinning": 1.55,
    "flank": 1.20,
    "tempo": 1.12,
}

_ACT_W = {
    "aggression": 1.12,
    "star_control": 1.58,
    "pinning": 1.55,
    "retreat_block": 1.22,
    "morale_care": 1.45,
}


class StochasticBeamV11Bot(BaseBjgBot):
    """Minimax-Hardened Stochastic Beam Search (Top-2 worst-case opponent check + 4-5 ply beam)."""

    def __init__(
        self,
        player_id: int,
        seed: int = 0,
        budget_ms: float = 74.0,
        beam_width: int = 6,
        max_depth: int = 4,
        root_k: int = 10,
        branch_k: int = 3,
    ):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._beam_width = beam_width
        self._max_depth = max_depth
        self._root_k = root_k
        self._branch_k = branch_k

    def _eval_raw(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _EVAL_W)

    def _advance_branch(self, state) -> tuple[object, float]:
        ev = resolve_micro_and_chance(state, self._player_id, self._eval_raw, max_micro=5)
        cur_st = state.clone()
        guard = 0
        while not cur_st.is_terminal() and guard < 8:
            guard += 1
            if cur_st.is_chance_node():
                outs = cur_st.chance_outcomes()
                cur_st.apply_action(max(outs, key=lambda x: x[1])[0])
                continue
            if cur_st.engine.state.phase in (PH_ACT, PH_SETUP):
                break
            cur = cur_st.current_player()
            legal = cur_st.legal_action_objects()
            if not legal:
                break
            if len(legal) == 1:
                cur_st.apply_action(action_id(legal[0]))
            else:
                scored = score_actions_v2(cur_st.engine, SIDE_OF_PLAYER[cur], legal, _ACT_W)
                cur_st.apply_action(action_id(scored[0][1]))
        return cur_st, ev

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
                v = resolve_micro_and_chance(nxt, self._player_id, self._eval_raw, max_micro=6)
                if v > best_v:
                    best_v = v
                    best_a = a
            return best_a

        scored = score_actions_v2(gm, self._side, legal, _ACT_W)
        cands = select_diverse_candidates(scored, self._root_k, max_per_unit=2)

        # Layer 1: exact 1-ply EV
        beam: list[tuple[float, float, Action, object]] = []
        seen_hashes: set[tuple] = set()
        for _, a in cands:
            if time.perf_counter() >= deadline and beam:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            cont_st, ev1 = self._advance_branch(nxt)
            if ev1 >= 9999.0:
                return a
            h = state_hash(cont_st.engine) if not cont_st.is_terminal() else ("T", action_id(a))
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            beam.append((ev1, ev1, a, cont_st))

        if not beam:
            return cands[0][1]

        beam.sort(key=lambda x: x[0], reverse=True)
        best_action = beam[0][2]
        beam = beam[: self._beam_width]

        # Layers 2..max_depth: Minimax-Beam on opponent reply at depth 2!
        for depth in range(2, self._max_depth + 1):
            if time.perf_counter() >= deadline:
                break
            next_beam: list[tuple[float, float, Action, object]] = []
            seen_layer: set[tuple] = set()
            for _, ev1, root_a, st in beam:
                if time.perf_counter() >= deadline:
                    break
                if st.is_terminal():
                    r = st.returns()[self._player_id]
                    tv = 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)
                    next_beam.append((0.4 * ev1 + 0.6 * tv, ev1, root_a, st))
                    continue

                cur = st.current_player()
                cur_side = SIDE_OF_PLAYER[cur]
                lg = dedup_actions(st.engine, st.legal_action_objects())
                if not lg:
                    continue
                sc_list = score_actions_v2(st.engine, cur_side, lg, _ACT_W)

                if cur != self._player_id:
                    # Depth 2: check Top-2 worst-case opponent replies (Minimax-Beam!)
                    n_opp = 2 if depth == 2 else 1
                    opp_cands = [a for _, a in select_diverse_candidates(sc_list, n_opp, max_per_unit=1)]
                    worst_ev = 1e18
                    worst_st = None
                    for oa in opp_cands:
                        nxt = st.clone()
                        nxt.apply_action(action_id(oa))
                        cst, ev_d = self._advance_branch(nxt)
                        if ev_d < worst_ev:
                            worst_ev = ev_d
                            worst_st = cst
                    if worst_st is not None:
                        h = state_hash(worst_st.engine) if not worst_st.is_terminal() else ("T", action_id(root_a), depth)
                        if h not in seen_layer:
                            seen_layer.add(h)
                            comb = 0.35 * ev1 + 0.65 * worst_ev
                            next_beam.append((comb, ev1, root_a, worst_st))
                else:
                    sub_cands = select_diverse_candidates(sc_list, self._branch_k, max_per_unit=2)
                    for _, sa in sub_cands:
                        if time.perf_counter() >= deadline:
                            break
                        nxt = st.clone()
                        nxt.apply_action(action_id(sa))
                        cst, ev_d = self._advance_branch(nxt)
                        h = state_hash(cst.engine) if not cst.is_terminal() else ("T", action_id(root_a), action_id(sa))
                        if h not in seen_layer:
                            seen_layer.add(h)
                            comb = 0.35 * ev1 + 0.65 * ev_d
                            next_beam.append((comb, ev1, root_a, cst))

            if not next_beam:
                break
            next_beam.sort(key=lambda x: x[0], reverse=True)
            best_action = next_beam[0][2]
            beam = next_beam[: self._beam_width]

        return best_action


def make_bot(player_id: int, seed: int):
    return StochasticBeamV11Bot(player_id=player_id, seed=seed)
