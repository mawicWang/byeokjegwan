"""GrandSynthesizer_v3：集大成 v3.0 旗舰——庙算 5 态 × SPSA 进化中心 × UoC 8 大战法包 × 3-ply 连招延展。

核心架构（Cycle 13 · v3.0 大版本架构综合，绝对零神经网络）：
- 综合第 1~4 赛季近 1,800 局实时联赛验证出的全部最强纯算法基因：
  1) 战略层：#1 `MiaosuanRegimeAI` 的 5 态战略状态机，以 #2 `SPSAEvolvedKing` 的 SPSA 进化权重为基准中心做比例缩放；
  2) 战术层：#4 `UoCDeep3Ply` 的 8 大离散战法包（斩首链/破牵制/雨天处决/护主/清星/黄星2格系留/高地锚点）负责候选动作精准排序；
  3) 空间层：阵地/士气/残局态融合 `0.32 × compute_influence_bonus` 六角格影响力势场；
  4) 搜索层：完整 2-ply（Top-5×4 + 强制纳入对手主将斩首攻击）+ Top-3 精确 3-ply 两步连招延展 + `PH_COMBAT` 败方 1-ply 深检。
- 单步硬预算 86ms（均耗 ~50ms，P95 < 100ms），纯算法冲顶旗舰。
"""
from __future__ import annotations

import time

from bjg_core import Action, data as D, hex as H
from bjg_core.state import DISRUPTED, FORMED, JP, MING, PH_ACT, PH_COMBAT, PH_SETUP, RAIN
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    KEY_GENERALS,
    KEY_HILLS,
    SIDE_OF_PLAYER,
    STAR,
    enemy_of,
    resolve_micro_and_chance,
    select_diverse_candidates,
)
from rl.bots._search_core import dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2
from rl.bots.influence_field import compute_influence_bonus
from rl.bots.miaosuan_regime import (
    REGIME_ENDGAME,
    REGIME_MORALE,
    REGIME_STAR,
    classify_regime,
)
from rl.bots.miaosuan_spsa_v2 import _REGIME_ACT_W, _REGIME_EVAL_W
from rl.bots.uoc_tactician import _detect_enemy_pinners

BOT_NAME = "GrandSynthesizer_v3"
BOT_DESC = (
    "【Cycle13·v3.0大综合旗舰】集结前 4 赛季全部顶尖纯算法基因：庙算 5 态状态机 × "
    "SPSA 进化权重中心 × UoC 8 大离散战法包 × 空间势场 × 3-ply 精确连招延展，零神经网络。"
)


class GrandSynthesizerV3Bot(BaseBjgBot):
    """v3.0 Grand Synthesis: 5-Regime x SPSA Center x 8 UoC Patterns x 3-ply Combo Extension."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 86.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._cur_regime = REGIME_STAR

    def _eval_leaf(self, state) -> float:
        gm = state.engine
        base = eval_state_v2(gm, self._side, _REGIME_EVAL_W[self._cur_regime])
        if abs(base) >= 9000.0:
            return base
        if self._cur_regime in (REGIME_STAR, REGIME_MORALE, REGIME_ENDGAME):
            return base + 0.32 * compute_influence_bonus(gm, self._side)
        return base

    def _ply1(self, state) -> float:
        return resolve_micro_and_chance(state, self._player_id, self._eval_leaf, max_micro=5)

    def _score_with_uoc_patterns(self, gm, legal: list[Action]) -> list[tuple[float, Action]]:
        s = gm.state
        enemy = enemy_of(self._side)
        is_rain = (s.weather == RAIN)
        base_scored = score_actions_v2(gm, self._side, legal, _REGIME_ACT_W[self._cur_regime])
        own_on = gm.onboard(self._side)
        enemy_on = gm.onboard(enemy)
        pinners = _detect_enemy_pinners(gm, self._side)

        vuln_gens = []
        for e in enemy_on:
            if e.uid in KEY_GENERALS:
                ret = 0 if is_rain else len(gm._retreat_cells(e))
                if e.face == DISRUPTED or ret <= 1:
                    vuln_gens.append((e, ret))

        own_threat_gens = [
            u for u in own_on
            if u.uid in KEY_GENERALS and (
                u.face == DISRUPTED or any(H.distance(e.cell, u.cell) <= 2 for e in enemy_on)
            )
        ]
        ming_in_s2 = sum(1 for u in own_on if H.distance(u.cell, STAR) <= 2) if self._side == MING else 0

        out: list[tuple[float, Action]] = []
        for sc, a in base_scored:
            bonus = 0.0
            if a.kind in ("attack", "move_attack"):
                t = s.units[a.target]
                if t.uid in KEY_GENERALS:
                    ret = 0 if is_rain else len(gm._retreat_cells(t))
                    bonus += (22.0 if ret == 0 else 13.0) if t.face == DISRUPTED else (8.0 if ret <= 1 else 0.0)
                if t.uid in pinners:
                    bonus += 10.0
                if is_rain and t.face == DISRUPTED:
                    bonus += 15.0
                if self._side == JP and H.distance(t.cell, STAR) <= 1:
                    bonus += 10.5
                frm = a.path[-1] if a.path else s.units[a.unit].cell
                if frm is not None and D.is_hill(frm) and not D.is_hill(t.cell):
                    bonus += 5.0
            elif a.kind == "move":
                dst = a.path[-1]
                u = s.units[a.unit]
                for g, _ in vuln_gens:
                    if H.distance(dst, g.cell) == 1:
                        if H.neighbor_dir(g.cell, dst) in H.RETREAT_DIRS[enemy]:
                            bonus += 18.0 if g.face == DISRUPTED else 8.0
                        else:
                            bonus += 7.0
                for og in own_threat_gens:
                    if og.uid != u.uid and H.distance(dst, og.cell) == 1:
                        bonus += 9.5 if og.face == DISRUPTED else 4.5
                if dst in KEY_HILLS and u.face == FORMED and u.spec["d_def"] >= 7:
                    bonus += 6.0
                if self._side == MING and ming_in_s2 == 0 and H.distance(dst, STAR) <= 2:
                    bonus += 15.0 if s.morale >= 6 else 7.5
                elif self._side == MING and u.cell is not None and H.distance(u.cell, STAR) <= 2 and H.distance(dst, STAR) > 2 and ming_in_s2 <= 1:
                    bonus -= 15.0 if s.morale >= 6 else 7.5
            elif a.kind == "rally":
                u = s.units[a.unit]
                if u.uid in KEY_GENERALS or u.cell in KEY_HILLS:
                    bonus += 8.0
            out.append((sc + bonus, a))
        out.sort(key=lambda t: t[0], reverse=True)
        return out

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

        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _REGIME_ACT_W[REGIME_STAR])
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

        self._cur_regime = classify_regime(gm, self._side)

        if gm.state.phase != PH_ACT:
            m0 = []
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                m0.append((self._ply1(nxt), a))
            m0.sort(key=lambda t: t[0], reverse=True)
            if gm.state.phase == PH_COMBAT and len(m0) <= 4 and time.perf_counter() < deadline:
                c_dl = min(deadline, t0 + 0.040)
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

        scored = self._score_with_uoc_patterns(gm, legal)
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
    return GrandSynthesizerV3Bot(player_id=player_id, seed=seed)
