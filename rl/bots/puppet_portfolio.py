"""PuppetPortfolioBot：MicroRTS 冠军架构 Puppet Search / 宏观策略组合前瞻选手。

核心架构（流派 D · 宏观脚本组合搜索，零神经网络）：
- 内置 5 套风格迥异的高速兵棋微策略脚本（Portfolio）：
  1) ASSASSIN（斩首堵退路）  2) STAR_LOCK（死守/强夺黄星7格）
  3) FORTRESS_PIN（侧翼牵制与重整护主）  4) BLITZ_FLANK（高胜率强攻叠侧翼）
  5) BALANCED（综合平衡推进）
- 在高层树搜索中不枚举 60+ 底层动作，而是枚举 5 个宏观脚本（分支因子仅 5），在 70ms 内轻松前瞻 3~4 步完整回合走势（含对手响应与精确机会期望），择优执行最优宏观脚本的首步动作。
"""
from __future__ import annotations

import time

from bjg_core import Action
from bjg_core.state import PH_ACT, PH_SETUP
from rl.bjg_env import action_id
from rl.bots._common import BaseBjgBot, SIDE_OF_PLAYER, resolve_micro_and_chance
from rl.bots._search_core import dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "PuppetPortfolioBot"
BOT_DESC = (
    "【流派D·Puppet组合搜索】MicroRTS 冠军架构：高层在 5 套差异化宏观战术脚本"
    "（斩首/锁星/牵制/强攻/平衡）间做低分支多步前瞻搜索，直看多步回合走势，零神经网络。"
)

_PORTFOLIO: tuple[tuple[str, dict[str, float]], ...] = (
    ("ASSASSIN",     {"aggression": 1.65, "star_control": 1.05, "pinning": 1.00, "retreat_block": 1.85, "morale_care": 1.05}),
    ("STAR_LOCK",    {"aggression": 0.90, "star_control": 1.95, "pinning": 1.45, "retreat_block": 1.00, "morale_care": 1.50}),
    ("FORTRESS_PIN", {"aggression": 0.85, "star_control": 1.55, "pinning": 1.95, "retreat_block": 0.95, "morale_care": 1.75}),
    ("BLITZ_FLANK",  {"aggression": 1.50, "star_control": 1.35, "pinning": 1.25, "retreat_block": 1.45, "morale_care": 1.15}),
    ("BALANCED",     {"aggression": 1.12, "star_control": 1.52, "pinning": 1.52, "retreat_block": 1.18, "morale_care": 1.42}),
)

_EVAL_W = {
    "morale": 1.48,
    "star_proj": 1.75,
    "general_safety": 1.60,
    "general_hunt": 1.32,
    "material": 1.05,
    "position": 1.45,
    "pinning": 1.52,
    "flank": 1.18,
    "tempo": 1.08,
}

_OPP_W = _PORTFOLIO[4][1]


class PuppetPortfolioBot(BaseBjgBot):
    """Puppet Search over 5 macro tactical scripts with 3-4 ply horizon lookahead."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 68.0, horizon: int = 4):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._horizon = horizon

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _EVAL_W)

    def _script_action(self, state, aw: dict[str, float]) -> Action:
        gm = state.engine
        legal = dedup_actions(gm, state.legal_action_objects())
        if len(legal) == 1:
            return legal[0]
        cur_side = SIDE_OF_PLAYER[state.current_player()]
        return score_actions_v2(gm, cur_side, legal, aw)[0][1]

    def _advance_micro_most_likely(self, state) -> object:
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
            a = self._script_action(cur_st, _OPP_W)
            cur_st.apply_action(action_id(a))
        return cur_st

    def _rollout_puppet(self, state, own_aw: dict[str, float], opp_aw: dict[str, float], plies: int, deadline: float) -> float:
        """Roll out macro-script pair for `plies` steps, blending exact 1-step EV with horizon EV."""
        ev1 = resolve_micro_and_chance(state, self._player_id, self._eval_leaf, max_micro=5)
        if ev1 >= 9999.0 or ev1 <= -9999.0 or plies <= 1 or time.perf_counter() >= deadline:
            return ev1

        cur_st = self._advance_micro_most_likely(state)
        for _ in range(plies - 1):
            if cur_st.is_terminal() or time.perf_counter() >= deadline:
                break
            cur_p = cur_st.current_player()
            aw = own_aw if cur_p == self._player_id else opp_aw
            a = self._script_action(cur_st, aw)
            cur_st.apply_action(action_id(a))
            cur_st = self._advance_micro_most_likely(cur_st)

        ev_end = resolve_micro_and_chance(cur_st, self._player_id, self._eval_leaf, max_micro=4)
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

        # Collect distinct first moves proposed by the 5 macro scripts (+ top-2 of BALANCED for coverage)
        script_proposals: list[tuple[Action, dict[str, float]]] = []
        seen_aids: set[int] = set()
        for _, aw in _PORTFOLIO:
            scored = score_actions_v2(gm, self._side, legal, aw)
            for _, a in scored[:2]:
                aid = action_id(a)
                if aid not in seen_aids:
                    seen_aids.add(aid)
                    script_proposals.append((a, aw))
                    break
            if len(script_proposals) >= 7:
                break
        # Also include top-3 diverse moves from BALANCED so tactical gems aren't missed
        for _, a in score_actions_v2(gm, self._side, legal, _OPP_W)[:4]:
            aid = action_id(a)
            if aid not in seen_aids:
                seen_aids.add(aid)
                script_proposals.append((a, _OPP_W))
            if len(script_proposals) >= 8:
                break

        # Puppet Search: minimax over opponent's 2 toughest counter-scripts (ASSASSIN & STAR_LOCK)
        opp_scripts = (_PORTFOLIO[0][1], _PORTFOLIO[1][1])
        best_v = -1e18
        best_a = script_proposals[0][0]

        for idx, (a, own_aw) in enumerate(script_proposals):
            if idx > 0 and time.perf_counter() >= deadline:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            # Min over opponent's 2 primary counter-strategies
            worst_v = 1e18
            for o_aw in opp_scripts:
                v = self._rollout_puppet(nxt, own_aw, o_aw, self._horizon, deadline)
                if v < worst_v:
                    worst_v = v
                if worst_v <= best_v:
                    break
            if worst_v >= 9999.0:
                return a
            if worst_v > best_v:
                best_v = worst_v
                best_a = a

        return best_a


def make_bot(player_id: int, seed: int):
    return PuppetPortfolioBot(player_id=player_id, seed=seed)
