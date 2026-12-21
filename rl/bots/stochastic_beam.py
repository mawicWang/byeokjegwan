"""StochasticBeamBot：Chokudai / 随机束搜索（跨越多步直达回合末黄星 7 格结算）。

核心架构（流派 D · 长视界束搜索，零神经网络）：
- 逐层展开前瞻 4~6 步（可穿透至本回合结束阶段黄星结算与下回合先手切换），每层仅保留 Beam Width W=6 个去重最优状态，防止束坍塌。
- 己方步展开 Top-4 动作，对手步采用快速战术响应模型推演，机会与微阶段以期望/主分支推进，专门克制只看 1~2 步的短视 Bot。
- 75ms 硬时间守卫，随时可返回当前最优长视界轨迹的首步动作。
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

BOT_NAME = "StochasticBeamBot"
BOT_DESC = (
    "【流派D·随机束搜索】多步长视界束搜索（Beam Width=6, Depth=4~5），"
    "跨越多步激活直达回合末黄星 7 格结算，状态去重防束坍塌，零神经网络。"
)

_EVAL_W = {
    "morale": 1.50,
    "star_proj": 1.80,
    "general_safety": 1.60,
    "general_hunt": 1.30,
    "material": 1.05,
    "position": 1.45,
    "pinning": 1.50,
    "flank": 1.15,
    "tempo": 1.10,
}

_ACT_W = {
    "aggression": 1.10,
    "star_control": 1.55,
    "pinning": 1.50,
    "retreat_block": 1.20,
    "morale_care": 1.40,
}


class StochasticBeamBot(BaseBjgBot):
    """Stochastic Beam Search looking 4-5 plies ahead to end-of-turn Star settlement."""

    def __init__(
        self,
        player_id: int,
        seed: int = 0,
        budget_ms: float = 72.0,
        beam_width: int = 6,
        max_depth: int = 5,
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

    def _advance_deterministic_branch(self, state) -> tuple[object, float]:
        """Advance chance/micro nodes to next PH_ACT while returning exact 1-step EV."""
        ev = resolve_micro_and_chance(state, self._player_id, self._eval_raw, max_micro=5)
        # Also produce the most-likely successor state for deeper beam continuation
        cur_st = state.clone()
        guard = 0
        while not cur_st.is_terminal() and guard < 8:
            guard += 1
            if cur_st.is_chance_node():
                outs = cur_st.chance_outcomes()
                best_out = max(outs, key=lambda x: x[1])[0]
                cur_st.apply_action(best_out)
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

        # Micro-phases: exact 1-ply expectation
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

        # Layer 1: exact 1-ply expectation on Top-10 root actions
        beam: list[tuple[float, float, Action, object]] = []
        seen_hashes: set[tuple] = set()
        for _, a in cands:
            if time.perf_counter() >= deadline and beam:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            cont_st, ev1 = self._advance_deterministic_branch(nxt)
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

        # Layers 2..max_depth: multi-step lookahead toward end-of-turn Star settlement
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
                    next_beam.append((0.5 * ev1 + 0.5 * tv, ev1, root_a, st))
                    continue

                cur = st.current_player()
                cur_side = SIDE_OF_PLAYER[cur]
                lg = dedup_actions(st.engine, st.legal_action_objects())
                if not lg:
                    continue
                sc_list = score_actions_v2(st.engine, cur_side, lg, _ACT_W)

                if cur != self._player_id:
                    # Opponent turn: fast strong opponent model (top-1 reply)
                    opp_a = sc_list[0][1]
                    nxt = st.clone()
                    nxt.apply_action(action_id(opp_a))
                    cont_st, ev_d = self._advance_deterministic_branch(nxt)
                    h = state_hash(cont_st.engine) if not cont_st.is_terminal() else ("T", action_id(root_a), depth)
                    if h not in seen_layer:
                        seen_layer.add(h)
                        # Blend exact 1-ply EV with deeper horizon score to stay grounded
                        comb = 0.45 * ev1 + 0.55 * ev_d
                        next_beam.append((comb, ev1, root_a, cont_st))
                else:
                    # Own turn: expand top branch_k diverse continuations
                    sub_cands = select_diverse_candidates(sc_list, self._branch_k, max_per_unit=2)
                    for _, sa in sub_cands:
                        if time.perf_counter() >= deadline:
                            break
                        nxt = st.clone()
                        nxt.apply_action(action_id(sa))
                        cont_st, ev_d = self._advance_deterministic_branch(nxt)
                        h = state_hash(cont_st.engine) if not cont_st.is_terminal() else ("T", action_id(root_a), action_id(sa))
                        if h not in seen_layer:
                            seen_layer.add(h)
                            comb = 0.45 * ev1 + 0.55 * ev_d
                            next_beam.append((comb, ev1, root_a, cont_st))

            if not next_beam:
                break
            next_beam.sort(key=lambda x: x[0], reverse=True)
            best_action = next_beam[0][2]
            beam = next_beam[: self._beam_width]

        return best_action


def make_bot(player_id: int, seed: int):
    return StochasticBeamBot(player_id=player_id, seed=seed)
