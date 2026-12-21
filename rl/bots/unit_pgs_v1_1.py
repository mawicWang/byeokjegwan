"""UnitPGSRegime_v1_1：逐单位 PGS 坐标下降分工 × 庙算 5 态战略状态机 + 2-ply 护主校验进化版。

迭代升级（Cycle 7 · 针对实时榜 UnitPGSCommander 1404.7 Elo / 50 局复盘）：
- 诊断原版 `UnitPGSCommander` 的主要失分：`MG_L: turn8_track (5), lirusong_dead (2)` 与 `JP_L: turn8_track (3), morale_below_1 (3)`。
- 精准改进：
  1) 将逐单位坐标下降（Coordinate Descent）的适应度评估接入庙算 5 态战略状态机，在 T7~T8 自动切入 `ENDGAME_HOLD` 强守战意线；
  2) 对坐标下降产出的 Top-3 最优分工首动追加强制包含对手主将攻击的 2-ply 极小极大校验，堵死 `lirusong_dead` 漏杀；
  3) 保持 MicroRTS 逐单位差异化分工核心特色，单步硬预算 64ms，零神经网络。
"""
from __future__ import annotations

import time

from bjg_core import Action
from bjg_core.state import PH_ACT, PH_SETUP
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    KEY_GENERALS,
    SIDE_OF_PLAYER,
    resolve_micro_and_chance,
    select_diverse_candidates,
)
from rl.bots._search_core import dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2
from rl.bots.miaosuan_regime import (
    REGIME_STAR,
    _REGIME_ACT_W,
    _REGIME_EVAL_W,
    classify_regime,
)

BOT_NAME = "UnitPGSRegime_v1_1"
BOT_DESC = (
    "【Cycle7·逐单位PGS×庙算v1.1】MicroRTS 逐单位坐标下降 PGS 分工 + 庙算 5 态战略评估 + "
    "Top-3 分工首动 2-ply 强制防斩首校验，兼具多单位协同与战术严谨性，零神经网络。"
)

_SCRIPTS: tuple[dict[str, float], ...] = (
    {"aggression": 1.70, "star_control": 1.05, "pinning": 1.00, "retreat_block": 1.85, "morale_care": 1.05},  # 0: ASSASSIN
    {"aggression": 0.90, "star_control": 1.95, "pinning": 1.50, "retreat_block": 1.00, "morale_care": 1.55},  # 1: STAR_HOLDER
    {"aggression": 0.85, "star_control": 1.50, "pinning": 2.00, "retreat_block": 0.95, "morale_care": 1.75},  # 2: FLANK_PINNER
    {"aggression": 1.15, "star_control": 1.55, "pinning": 1.52, "retreat_block": 1.22, "morale_care": 1.45},  # 3: BALANCED
)


class UnitPGSRegimeV11Bot(BaseBjgBot):
    """Per-unit Coordinate-Descent PGS + 5-Regime Evaluation + Top-3 2-ply Safety Verification."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 64.0, rollout_plies: int = 3):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._rollout_plies = rollout_plies
        self._cur_regime = REGIME_STAR

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _REGIME_EVAL_W[self._cur_regime])

    def _ply1(self, state) -> float:
        return resolve_micro_and_chance(state, self._player_id, self._eval_leaf, max_micro=5)

    def _pick_by_assignment(self, state, unit_scripts: dict[str, int]) -> Action:
        gm = state.engine
        legal = dedup_actions(gm, state.legal_action_objects())
        if len(legal) == 1:
            return legal[0]
        cur_p = state.current_player()
        cur_side = SIDE_OF_PLAYER[cur_p]
        if cur_p != self._player_id:
            return score_actions_v2(gm, cur_side, legal, _SCRIPTS[3])[0][1]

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
        ev1 = self._ply1(nxt)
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

    def _ply2_verify(self, state, deadline: float, alpha: float = -1e18) -> float:
        if state.is_terminal():
            r = state.returns()[self._player_id]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)
        if state.is_chance_node():
            val = 0.0
            for out, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(out)
                val += prob * self._ply2_verify(nxt, deadline, -1e18)
            return val
        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            cur = state.current_player()
            legal = state.legal_action_objects()
            if len(legal) == 1:
                nxt = state.clone()
                nxt.apply_action(action_id(legal[0]))
                return self._ply2_verify(nxt, deadline, alpha)
            maximizing = (cur == self._player_id)
            best = -1e18 if maximizing else 1e18
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._ply2_verify(nxt, deadline, alpha if not maximizing else -1e18)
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
        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _REGIME_ACT_W[REGIME_STAR])
        cands = [a for _, a in select_diverse_candidates(scored, 4, max_per_unit=2)]
        if cur != self._player_id:
            cids = {action_id(a) for a in cands}
            for _, a in scored:
                if a.kind in ("attack", "move_attack") and a.target in KEY_GENERALS:
                    aid = action_id(a)
                    if aid not in cids:
                        cands.append(a)
                        cids.add(aid)
                        if len(cands) >= 6:
                            break
        maximizing = (cur == self._player_id)
        best = -1e18 if maximizing else 1e18
        for a in cands:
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
        pgs_deadline = t0 + self._budget_s * 0.58
        gm = state.engine
        legal = dedup_actions(gm, state.legal_action_objects())
        if len(legal) == 1:
            return legal[0]

        if gm.state.phase == PH_SETUP:
            for a in legal:
                if a.cell == (1, 1):
                    return a
            return legal[0]

        self._cur_regime = classify_regime(gm, self._side)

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

        act_units = sorted({a.unit for a in legal if a.unit is not None})
        assignment: dict[str, int] = {uid: 3 for uid in act_units}

        # Track best score per distinct first action
        first_scores: dict[int, tuple[float, Action]] = {}
        init_a = self._pick_by_assignment(state, assignment)
        init_v = self._eval_assignment(state, init_a, assignment, pgs_deadline)
        if init_v >= 9999.0:
            return init_a
        first_scores[action_id(init_a)] = (init_v, init_a)

        # Phase 1: Per-unit Coordinate Descent (PGS)
        for uid in act_units:
            if time.perf_counter() >= pgs_deadline:
                break
            cur_best_s = assignment[uid]
            cur_best_v = init_v
            for s_idx in range(len(_SCRIPTS)):
                if s_idx == cur_best_s or time.perf_counter() >= pgs_deadline:
                    continue
                assignment[uid] = s_idx
                cand_a = self._pick_by_assignment(state, assignment)
                v = self._eval_assignment(state, cand_a, assignment, pgs_deadline)
                if v >= 9999.0:
                    return cand_a
                aid = action_id(cand_a)
                prev = first_scores.get(aid)
                if prev is None or v > prev[0]:
                    first_scores[aid] = (v, cand_a)
                if v > cur_best_v:
                    cur_best_v = v
                    cur_best_s = s_idx
            assignment[uid] = cur_best_s

        # Also seed top-3 regime moves if not yet in candidate pool
        scored_r = score_actions_v2(gm, self._side, legal, _REGIME_ACT_W[self._cur_regime])
        for _, a in select_diverse_candidates(scored_r, 4, max_per_unit=2):
            if time.perf_counter() >= pgs_deadline:
                break
            aid = action_id(a)
            if aid not in first_scores:
                v = self._eval_assignment(state, a, assignment, pgs_deadline)
                if v >= 9999.0:
                    return a
                first_scores[aid] = (v, a)

        ranked = sorted(first_scores.values(), key=lambda t: t[0], reverse=True)
        if time.perf_counter() >= deadline or len(ranked) == 1:
            return ranked[0][1]

        # Phase 2: 2-ply forced-general-threat verification on Top-3 PGS proposals
        top3 = ranked[:3]
        deep: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        for idx, (v_pgs, a) in enumerate(top3):
            if idx > 0 and time.perf_counter() >= deadline:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v2 = self._ply2_verify(nxt, deadline, best_v2 - 0.15)
            if v2 >= 9999.0:
                return a
            if v2 > best_v2:
                best_v2 = v2
            # Blend 2-ply safety with 3-ply PGS multi-unit vision
            deep.append((0.70 * v2 + 0.30 * v_pgs, v2, a))

        if len(deep) == len(top3):
            deep.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return deep[0][2]
        return ranked[0][1]


def make_bot(player_id: int, seed: int):
    return UnitPGSRegimeV11Bot(player_id=player_id, seed=seed)
