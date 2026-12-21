"""BlitzAssassin_v2：手术刀斩首、退路封锁 + 2-ply 主将防反杀校验版选手。

迭代升级（基于首轮 295 局联赛日志）：
- 保留 v1 激进追踪敌方主将、堵散乱退路、叠多侧翼与雨天强杀的进攻基因。
- 针对 v1 执明军 `lirusong_dead`(4 局) 与执日军 `morale_below_1`(3 局)/`takakage_dead`(2 局) 的失分：切换至 v2 黄星/侧翼牵制基础估值，并对 Top-4 候选追加 2-ply 对手反击校验，精准避开孤军深入被反杀或漏守黄星（单步均耗 ~25-40ms）。
"""
from __future__ import annotations

import time

from bjg_core import Action, data as D, hex as H
from bjg_core.state import DISRUPTED, MING, PH_ACT, PH_SETUP, RAIN
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    KEY_GENERALS,
    SIDE_OF_PLAYER,
    enemy_of,
    resolve_micro_and_chance,
    select_diverse_candidates,
)
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "BlitzAssassin_v2"
BOT_DESC = "【v2升级·手术刀斩首】激进斩首/封堵退路/雨天强杀 + v2 黄星牵制评估 + Top-4 的 2-ply 主将防反杀校验。"

_V2_EVAL_W = {
    "morale": 1.35,
    "star_proj": 1.50,
    "general_safety": 1.65,
    "general_hunt": 1.85,
    "material": 1.10,
    "position": 1.25,
    "pinning": 1.30,
    "flank": 1.55,
    "tempo": 1.20,
}

_V2_ACT_W = {
    "aggression": 1.45,
    "star_control": 1.35,
    "pinning": 1.30,
    "retreat_block": 1.65,
    "morale_care": 1.25,
}


class BlitzAssassinV2Bot(BaseBjgBot):
    """Surgical decapitation & encirclement bot with 2-ply counter-attack safety check."""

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
        gm = state.engine
        s = gm.state
        base = eval_state_v2(gm, self._side, _V2_EVAL_W)
        if abs(base) >= 9000.0:
            return base

        # Blitz-specific decapitation, retreat-blocking & rain execution bonuses
        enemy = enemy_of(self._side)
        own_on = gm.onboard(self._side)
        enemy_gens = [u for u in gm.onboard(enemy) if u.uid in KEY_GENERALS]
        bonus = 0.0
        for g in enemy_gens:
            for u in own_on:
                d = H.distance(u.cell, g.cell)
                if d == 1:
                    bonus += 9.5 if g.face == DISRUPTED else 4.5
                    if H.neighbor_dir(g.cell, u.cell) in H.RETREAT_DIRS[enemy]:
                        bonus += 15.0 if g.face == DISRUPTED else 5.0
                elif d == 2:
                    bonus += 3.0 if g.face == DISRUPTED else 1.5

        if self._side == MING and s.morale in (2, 3):
            bonus += 12.0

        if s.weather == RAIN:
            for e in gm.onboard(enemy):
                if e.face == DISRUPTED:
                    adj = sum(1 for u in own_on if H.distance(u.cell, e.cell) == 1)
                    bonus += adj * (16.0 if e.uid in KEY_GENERALS else 6.0)

        return base + bonus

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

    def _boost_blitz(self, gm, scored: list[tuple[float, Action]]):
        s = gm.state
        enemy = enemy_of(self._side)
        is_rain = (s.weather == RAIN)
        out: list[tuple[float, Action]] = []
        for sc, a in scored:
            extra = 0.0
            if a.kind in ("attack", "move_attack"):
                t = s.units[a.target]
                if t.uid in KEY_GENERALS:
                    extra += 14.0 if t.face == DISRUPTED else 6.0
                if is_rain and t.face == DISRUPTED:
                    extra += 10.0
                if a.kind == "move_attack" and len(a.path) == 2:
                    extra += 4.0
                frm = a.path[-1] if a.path else s.units[a.unit].cell
                if frm is not None and D.is_hill(frm) and not D.is_hill(t.cell):
                    extra += 5.0
            elif a.kind == "move":
                dst = a.path[-1]
                for e in gm.onboard(enemy):
                    if e.uid in KEY_GENERALS and H.distance(dst, e.cell) == 1:
                        if H.neighbor_dir(e.cell, dst) in H.RETREAT_DIRS[enemy]:
                            extra += 12.0 if e.face == DISRUPTED else 4.0
            out.append((sc + extra, a))
        out.sort(key=lambda t: t[0], reverse=True)
        return out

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
        scored = self._boost_blitz(gm, scored)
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
    return BlitzAssassinV2Bot(player_id=player_id, seed=seed)
