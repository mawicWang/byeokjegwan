"""UoCPattern_v1_1：针对实时榜 #3 UoCPatternTactician 败因画像的精准进化版。

迭代升级（基于实时榜 #3 UoCPatternTactician 1489.6 Elo / 明军 19/22、日军 14/22 复盘）：
- 保留 v1 极快的离散战法包骨架与明军 0 李如松阵亡优势，精准补齐三大高频败因：
  1) 针对 `JP_L: takakage_dead (3)`：新增 **主将护卫锚点包（GEN_GUARD）** 并将 2-ply 反击校验从 Top-3×4 扩宽至 Top-5×5（仍有充足预算，均耗 ~45ms）。
  2) 针对 `JP_L: turn8_track (4)`：新增 **日军清星压迫包（JP_STAR_CLEAR）** + 融合空间影响力场（`0.35 × compute_influence_bonus`）。
  3) 针对 `MG_L: morale_above_8 (3)`：新增 **明军黄星 2 格系留包（MING_STAR2_TETHER）**，严防明军全员撤出黄星 2 格半径白送日军每回合 +1 士气。
- 零神经网络，单步硬预算 58ms。
"""
from __future__ import annotations

import time

from bjg_core import Action, data as D, hex as H
from bjg_core.state import DISRUPTED, FORMED, JP, MING, PH_ACT, PH_SETUP, RAIN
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
from rl.bots.uoc_tactician import _detect_enemy_pinners

BOT_NAME = "UoCPattern_v1_1"
BOT_DESC = (
    "【Cycle2·UoC战法v1.1】针对实时榜 #3 UoCPatternTactician 败因精准补强：新增主将护卫包、"
    "日军清星包、明军黄星2格系留包 + 空间势场融合 + Top-5×5 2-ply 校验，零神经网络。"
)

_EVAL_W = {
    "morale": 1.54,
    "star_proj": 1.84,
    "general_safety": 1.78,
    "general_hunt": 1.48,
    "material": 1.08,
    "position": 1.44,
    "pinning": 1.62,
    "flank": 1.38,
    "tempo": 1.08,
}

_ACT_W = {
    "aggression": 1.22,
    "star_control": 1.60,
    "pinning": 1.62,
    "retreat_block": 1.42,
    "morale_care": 1.48,
}


class UoCPatternV11Bot(BaseBjgBot):
    """Upgraded Unity-of-Command 8-pattern matcher + Spatial Field + Top-5x5 2-ply."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 58.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0

    def _eval_leaf(self, state) -> float:
        gm = state.engine
        base = eval_state_v2(gm, self._side, _EVAL_W)
        if abs(base) >= 9000.0:
            return base
        return base + 0.35 * compute_influence_bonus(gm, self._side)

    def _ply1(self, state) -> float:
        return resolve_micro_and_chance(state, self._player_id, self._eval_leaf, max_micro=5)

    def _apply_uoc_v11_patterns(self, gm, legal: list[Action]) -> list[tuple[float, Action]]:
        s = gm.state
        enemy = enemy_of(self._side)
        is_rain = (s.weather == RAIN)
        base_scored = score_actions_v2(gm, self._side, legal, _ACT_W)

        own_on = gm.onboard(self._side)
        enemy_on = gm.onboard(enemy)
        pinners = _detect_enemy_pinners(gm, self._side)

        vuln_gens = []
        for e in enemy_on:
            if e.uid in KEY_GENERALS:
                ret = 0 if is_rain else len(gm._retreat_cells(e))
                if e.face == DISRUPTED or ret <= 1:
                    vuln_gens.append((e, ret))

        # Own threatened key generals (GEN_GUARD fixes JP takakage_dead!)
        own_threat_gens = [
            u for u in own_on
            if u.uid in KEY_GENERALS and (
                u.face == DISRUPTED or any(H.distance(e.cell, u.cell) <= 2 for e in enemy_on)
            )
        ]

        # MING Star-2 tether count (fixes MG morale_above_8!)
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
                    bonus += 10.5
                if is_rain and t.face == DISRUPTED:
                    bonus += 16.0
                # JP_STAR_CLEAR: attacking MING units inside Star-7
                if self._side == JP and H.distance(t.cell, STAR) <= 1:
                    bonus += 11.0
                frm = a.path[-1] if a.path else s.units[a.unit].cell
                if frm is not None and D.is_hill(frm) and not D.is_hill(t.cell):
                    bonus += 5.5

            elif a.kind == "move":
                dst = a.path[-1]
                u = s.units[a.unit]
                # DECAP_PKG
                for g, _ in vuln_gens:
                    if H.distance(dst, g.cell) == 1:
                        if H.neighbor_dir(g.cell, dst) in H.RETREAT_DIRS[enemy]:
                            bonus += 18.0 if g.face == DISRUPTED else 8.0
                        else:
                            bonus += 7.0
                # GEN_GUARD: step adjacent to threatened own general to escort/pin!
                for og in own_threat_gens:
                    if og.uid != u.uid and H.distance(dst, og.cell) == 1:
                        bonus += 9.5 if og.face == DISRUPTED else 4.5
                # HILL_ANCHOR
                if dst in KEY_HILLS and u.face == FORMED and u.spec["d_def"] >= 7:
                    bonus += 6.5
                # MING_STAR2_TETHER: never abandon the 2-hex Star radius when morale >= 6
                if self._side == MING and ming_in_s2 == 0 and H.distance(dst, STAR) <= 2:
                    bonus += 16.0 if s.morale >= 6 else 8.0
                elif self._side == MING and u.cell is not None and H.distance(u.cell, STAR) <= 2 and H.distance(dst, STAR) > 2 and ming_in_s2 <= 1:
                    bonus -= 16.0 if s.morale >= 6 else 8.0

            elif a.kind == "rally":
                u = s.units[a.unit]
                if u.uid in KEY_GENERALS or u.cell in KEY_HILLS:
                    bonus += 8.5

            out.append((sc + bonus, a))

        out.sort(key=lambda t: t[0], reverse=True)
        return out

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
            best = -1e18 if maximizing else 1e18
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
        legal = dedup_actions(state.engine, state.legal_action_objects())
        if not legal:
            return self._eval_leaf(state)
        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _ACT_W)
        cands = select_diverse_candidates(scored, 5, max_per_unit=2)
        maximizing = (cur == self._player_id)
        best = -1e18 if maximizing else 1e18
        for _, a in cands:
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
                v = self._ply1(nxt)
                if v > best_v:
                    best_v = v
                    best_a = a
            return best_a

        scored = self._apply_uoc_v11_patterns(gm, legal)
        cands = select_diverse_candidates(scored, 11, max_per_unit=2)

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
        deep: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        for idx, (v1, _, a) in enumerate(top5):
            if idx > 0 and time.perf_counter() >= deadline:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v2 = self._ply2_check(nxt, deadline, best_v2 - 0.15)
            if v2 >= 9999.0:
                return a
            if v2 > best_v2:
                best_v2 = v2
            deep.append((v2, v1, a))

        if len(deep) == len(top5):
            deep.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return deep[0][2]
        return ply1_res[0][2]


def make_bot(player_id: int, seed: int):
    return UoCPatternV11Bot(player_id=player_id, seed=seed)
