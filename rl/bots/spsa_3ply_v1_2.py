"""SPSADeep3Ply_v1_2：#2 SPSAEvolvedKing (1586 Elo) 纯净 SPSA 权重 + 空间势场 + 精确 3-ply 连招延展。

迭代升级（Cycle 11 · 基于第 4 赛季 1,772 局战报）：
- 实时榜 #2 `SPSAEvolvedKing`（1586.4 Elo，58 局仅死 1 次隆景、1 次李如松）的 15 场失利中有 12 场为 `turn8_track`。
- 吸取 Cycle 3 教训（不人为叠加扭曲的 T8 跳变权重），100% 保留原版经 SPSA 进化的 9 维最优权重与 `0.45 × compute_influence_bonus` 空间势场，直接用 **真搜索深度** 解决残局与组合技：
  1) 完整 2-ply（Top-5 × 4 + 强制主将威胁）筛选；
  2) 对前 3 名候选追加精确 3-ply 期望连招延展（`0.40·v2 + 0.60·v3`），直看回合末黄星反抢与两步侧翼围杀；
  3) `PH_COMBAT` 败方抉择引入 1-ply 对手反击深检（单步硬预算 82ms，零神经网络）。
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
from rl.bots.influence_field import compute_influence_bonus
from rl.bots.spsa_king import _SPSA_ACT_W, _SPSA_EVAL_W

BOT_NAME = "SPSADeep3Ply_v1_2"
BOT_DESC = (
    "【Cycle11·3层SPSA进化v1.2】100% 保留实时榜 #2 SPSAEvolvedKing 的 SPSA 进化权重与空间势场，"
    "升级为完整 2-ply + Top-3 精确 3-ply 连招延展 + 战斗败方深检，用纯深度破解 turn8_track，零神经网络。"
)


class SPSADeep3PlyV12Bot(BaseBjgBot):
    """#2 SPSAEvolvedKing exact weights + Spatial Field + Complete 2-ply + Selective 3-ply."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 82.0):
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

    def _search_d(self, state, depth: int, deadline: float, alpha: float = -1e18, beta: float = 1e18) -> float:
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

        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _SPSA_ACT_W)
        k = 4 if depth == 1 else 3
        cands = [a for _, a in select_diverse_candidates(scored, k, max_per_unit=2)]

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
            v = self._ply1(nxt) if depth == 1 else self._search_d(nxt, depth - 1, deadline, alpha, beta)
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
            comb = 0.40 * v2 + 0.60 * v3
            ply3_res.append((comb, v2, a))

        if len(ply3_res) == len(top3):
            ply3_res.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return ply3_res[0][2]
        return ply2_res[0][2]


def make_bot(player_id: int, seed: int):
    return SPSADeep3PlyV12Bot(player_id=player_id, seed=seed)
