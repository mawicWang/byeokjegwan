"""Miaosuan3Ply_v2_2：#1 庙算 5 态评估 + 完整 2-ply 筛选 + Top-3 精确 3-ply 连招延展。

迭代升级（Cycle 10 · 基于第 4 赛季 1,772 局战报）：
- 实时榜 #1 `MiaosuanRegimeAI`（1643.5 Elo，84.6%）单步仅耗 ~38ms，存在充足算力余量。
- 本版本 100% 保留 #1 庙算的纯净 5 态战略评估，在算完完整 2-ply（Top-5 × 4）后，利用剩余 ~45ms 预算对前 3 名候选执行 **精确 3-ply 期望连招延展**（我方→对手前 3 最优应对→我方前 3 反制连招），并以 `0.35·v2 + 0.65·v3` 融合抑制奇数层地平线乐观偏差，精准发现“先卡位叠侧翼→对手应对→下动斩杀”及“对手清星→我方末动骑兵反抢黄星”的两步组合技（单步硬预算 82ms，零神经网络）。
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

BOT_NAME = "Miaosuan3Ply_v2_2"
BOT_DESC = (
    "【Cycle10·3层连招庙算v2.2】保留实时榜 #1 庙算纯净 5 态评估，在完整 2-ply 基础上对 "
    "Top-3 候选执行精确 3-ply 期望连招延展（发现两步侧翼围杀与末动反抢黄星组合技），零神经网络。"
)


class Miaosuan3PlyV22Bot(BaseBjgBot):
    """#1 Miaosuan 5-Regime + Complete 2-ply + Selective 3-ply Combo Extension."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 82.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._cur_regime = REGIME_STAR

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _REGIME_EVAL_W[self._cur_regime])

    def _ply1(self, state) -> float:
        return resolve_micro_and_chance(state, self._player_id, self._eval_leaf, max_micro=5)

    def _search_d(self, state, depth: int, deadline: float, alpha: float = -1e18, beta: float = 1e18) -> float:
        """Exact Expectiminimax with alpha-beta on deterministic nodes, depth=1 -> 1-ply reply."""
        if state.is_terminal():
            r = state.returns()[self._player_id]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)
        if state.is_chance_node():
            val = 0.0
            for out, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(out)
                val += prob * self._search_d(nxt, depth, deadline, -1e18, 1e18)
            return val
        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            cur = state.current_player()
            legal = state.legal_action_objects()
            if len(legal) == 1:
                nxt = state.clone()
                nxt.apply_action(action_id(legal[0]))
                return self._search_d(nxt, depth, deadline, alpha, beta)
            maximizing = (cur == self._player_id)
            best = -1e18 if maximizing else 1e18
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._search_d(nxt, depth, deadline, alpha, beta)
                if maximizing:
                    if v > best:
                        best = v
                    if best > alpha:
                        alpha = best
                    if alpha >= beta:
                        break
                else:
                    if v < best:
                        best = v
                    if best < beta:
                        beta = best
                    if alpha >= beta:
                        break
            return best

        if depth <= 0 or time.perf_counter() >= deadline:
            return self._eval_leaf(state)

        cur = state.current_player()
        legal = dedup_actions(state.engine, state.legal_action_objects())
        if not legal:
            return self._eval_leaf(state)

        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _REGIME_ACT_W[REGIME_STAR])
        k = 4 if depth == 1 else 3
        cands = [a for _, a in select_diverse_candidates(scored, k, max_per_unit=2)]

        # Always include opponent key-general attacks at ply 2
        if cur != self._player_id and depth >= 1:
            cids = {action_id(a) for a in cands}
            for _, a in scored:
                if a.kind in ("attack", "move_attack") and a.target in KEY_GENERALS:
                    aid = action_id(a)
                    if aid not in cids:
                        cands.append(a)
                        cids.add(aid)
                        if len(cands) >= k + 2:
                            break

        maximizing = (cur == self._player_id)
        best = -1e18 if maximizing else 1e18
        for a in cands:
            if time.perf_counter() >= deadline and -1e12 < best < 1e12:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            if depth == 1:
                v = self._ply1(nxt)
            else:
                v = self._search_d(nxt, depth - 1, deadline, alpha, beta)
            if maximizing:
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            else:
                if v < best:
                    best = v
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break
        return best

    def choose_action(self, state) -> Action:
        t0 = time.perf_counter()
        deadline = t0 + self._budget_s
        ply2_deadline = t0 + self._budget_s * 0.52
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
            m0 = []
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                m0.append((self._ply1(nxt), a))
            m0.sort(key=lambda t: t[0], reverse=True)
            if gm.state.phase == PH_COMBAT and len(m0) <= 4 and time.perf_counter() < deadline:
                c_dl = min(deadline, t0 + 0.038)
                best_v, best_a = -1e18, m0[0][1]
                for v0, a in m0:
                    if v0 <= -9000.0 or time.perf_counter() >= c_dl:
                        continue
                    nxt = state.clone()
                    nxt.apply_action(action_id(a))
                    v2 = self._search_d(nxt, 1, c_dl, best_v - 0.15, 1e18)
                    if v2 > best_v:
                        best_v, best_a = v2, a
                return best_a
            return m0[0][1]

        # Stage 1: Exact 1-ply on Top-10
        scored = score_actions_v2(gm, self._side, legal, _REGIME_ACT_W[self._cur_regime])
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

        # Stage 2: Exact 2-ply on Top-5
        top5 = ply1_res[:5]
        ply2_res: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        for idx, (v1, _, a) in enumerate(top5):
            if idx > 0 and time.perf_counter() >= ply2_deadline:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v2 = self._search_d(nxt, 1, ply2_deadline, best_v2 - 0.15, 1e18)
            if v2 >= 9999.0:
                return a
            if v2 > best_v2:
                best_v2 = v2
            ply2_res.append((v2, v1, a))

        if len(ply2_res) < 2:
            return ply1_res[0][2]
        ply2_res.sort(key=lambda t: (t[0], t[1]), reverse=True)

        # Stage 3: Selective 3-ply combo extension on Top-3 2-ply contenders
        if time.perf_counter() >= deadline:
            return ply2_res[0][2]

        top3 = ply2_res[:3]
        ply3_res: list[tuple[float, float, Action]] = []
        for idx, (v2, v1, a) in enumerate(top3):
            if idx > 0 and time.perf_counter() >= deadline:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v3 = self._search_d(nxt, 2, deadline, -1e18, 1e18)
            if v3 >= 9999.0:
                return a
            # Blend 2-ply (even-horizon grounded) with 3-ply (2-move combo vision)
            comb = 0.40 * v2 + 0.60 * v3
            ply3_res.append((comb, v2, a))

        if len(ply3_res) == len(top3):
            ply3_res.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return ply3_res[0][2]
        return ply2_res[0][2]


def make_bot(player_id: int, seed: int):
    return Miaosuan3PlyV22Bot(player_id=player_id, seed=seed)
