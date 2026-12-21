"""BlitzAssassin：激进斩首、侧翼围杀与雨天强杀型专家。

策略风格：
- 重点追踪并斩首敌方核心主将（李如松 / 小早川隆景 / 宇喜多秀家）。
- 主动卡位封堵散乱敌军退路，叠加多单位侧翼加成；明军善用晴天 2 格骑兵奔袭与打压日军至畏战战意（2/3），日军强化高打低突击与雨天禁撤退绝杀。
- 对 Top-9 激进候选动作执行 1-ply 精确期望校验（含机会节点与败方/进占微阶段），进攻犀利且避免低级漏算（单步均耗 ~16ms）。
"""
from __future__ import annotations

import time

from bjg_core import Action, data as D, hex as H
from bjg_core.state import DISRUPTED, JP, MING, PH_ACT, RAIN
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    KEY_GENERALS,
    STAR,
    enemy_of,
    eval_state,
    resolve_micro_and_chance,
    score_actions_fast,
    select_diverse_candidates,
)

BOT_NAME = "BlitzAssassin"
BOT_DESC = "【v1基准·激进斩首】专打侧翼围杀、堵散乱退路、雨天强杀与斩首敌方主将，1-ply 精确期望校验。"

_EVAL_WEIGHTS = {
    "morale": 1.15,
    "star_proj": 1.15,
    "general_safety": 1.25,
    "general_hunt": 1.75,
    "material": 1.15,
    "position": 0.90,
    "flank": 1.55,
    "tempo": 1.25,
}

_ACT_WEIGHTS = {
    "aggression": 1.45,
    "star_control": 1.00,
    "pinning": 0.90,
    "retreat_block": 1.65,
    "morale_care": 0.95,
}


class BlitzAssassinBot(BaseBjgBot):
    """Hyper-aggressive decapitation & encirclement bot with 1-ply exact verification."""

    def __init__(self, player_id: int, seed: int = 0, top_k: int = 9, budget_ms: float = 45.0):
        super().__init__(player_id, seed)
        self._top_k = top_k
        self._budget_s = budget_ms / 1000.0

    def _eval_leaf(self, state) -> float:
        gm = state.engine
        s = gm.state
        base = eval_state(gm, self._side, _EVAL_WEIGHTS)
        if abs(base) >= 9000.0:
            return base

        # Extra aggressive bonuses:
        # 1. Closing distance to enemy key generals
        enemy = enemy_of(self._side)
        own_on = gm.onboard(self._side)
        enemy_gens = [u for u in gm.onboard(enemy) if u.uid in KEY_GENERALS]
        bonus = 0.0
        for g in enemy_gens:
            for u in own_on:
                d = H.distance(u.cell, g.cell)
                if d == 1:
                    bonus += 9.0 if g.face == DISRUPTED else 4.5
                elif d == 2:
                    bonus += 3.0 if g.face == DISRUPTED else 1.5
                # Blocking enemy general's retreat direction
                if d == 1 and H.neighbor_dir(g.cell, u.cell) in H.RETREAT_DIRS[enemy]:
                    bonus += 14.0 if g.face == DISRUPTED else 5.0

        # 2. If MING, extra reward for pushing JP morale into fear zone (2 or 3)
        if self._side == MING and s.morale in (2, 3):
            bonus += 12.0

        # 3. Rain-turn execution pressure: reward being adjacent to any disrupted enemy
        if s.weather == RAIN:
            for e in gm.onboard(enemy):
                if e.face == DISRUPTED:
                    adj = sum(1 for u in own_on if H.distance(u.cell, e.cell) == 1)
                    bonus += adj * (16.0 if e.uid in KEY_GENERALS else 6.0)

        return base + bonus

    def _boost_aggressive_candidates(self, gm, legal: list[Action], scored: list[tuple[float, Action]]):
        """Add Blitz-specific tactical priorities before selecting top-K for 1-ply check."""
        s = gm.state
        enemy = enemy_of(self._side)
        is_rain = (s.weather == RAIN)
        boosted: list[tuple[float, Action]] = []
        for sc, a in scored:
            extra = 0.0
            if a.kind in ("attack", "move_attack"):
                t = s.units[a.target]
                if t.uid in KEY_GENERALS:
                    extra += 14.0 if t.face == DISRUPTED else 6.0
                if is_rain and t.face == DISRUPTED:
                    extra += 10.0
                if a.kind == "move_attack" and len(a.path) == 2:
                    # Reward clear-weather cavalry blitz strikes
                    extra += 4.0
                # High-ground downhill strike bonus
                frm = a.path[-1] if a.path else s.units[a.unit].cell
                if frm is not None and D.is_hill(frm) and not D.is_hill(t.cell):
                    extra += 5.0
            elif a.kind == "move":
                dst = a.path[-1]
                # Reward stepping onto a disrupted enemy general's retreat hex
                for e in gm.onboard(enemy):
                    if e.uid in KEY_GENERALS and H.distance(dst, e.cell) == 1:
                        if H.neighbor_dir(e.cell, dst) in H.RETREAT_DIRS[enemy]:
                            extra += 12.0 if e.face == DISRUPTED else 4.0
            boosted.append((sc + extra, a))
        boosted.sort(key=lambda t: t[0], reverse=True)
        return boosted

    def choose_action(self, state) -> Action:
        t0 = time.perf_counter()
        deadline = t0 + self._budget_s
        gm = state.engine
        legal = state.legal_action_objects()

        if gm.state.phase != PH_ACT:
            # Exact 1-ply evaluation of all micro-phase options
            best_v = -1e18
            best_acts: list[Action] = []
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = resolve_micro_and_chance(nxt, self._player_id, self._eval_leaf, max_micro=6)
                if v > best_v + 1e-6:
                    best_v = v
                    best_acts = [a]
                elif abs(v - best_v) <= 1e-6:
                    best_acts.append(a)
            return self._rng.choice(best_acts)

        scored = score_actions_fast(gm, self._side, legal, _ACT_WEIGHTS)
        scored = self._boost_aggressive_candidates(gm, legal, scored)
        cands = select_diverse_candidates(scored, self._top_k, max_per_unit=2)

        best_v = -1e18
        best_acts = [cands[0][1]]
        for idx, (h_sc, a) in enumerate(cands):
            if idx > 0 and time.perf_counter() >= deadline:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v = resolve_micro_and_chance(nxt, self._player_id, self._eval_leaf, max_micro=6)
            if v >= 9999.0:
                return a
            # Slight tie-break toward higher tactical heuristic
            v_adj = v + 0.02 * h_sc
            if v_adj > best_v + 0.15:
                best_v = v_adj
                best_acts = [a]
            elif v_adj >= best_v - 0.15:
                best_acts.append(a)
        return self._rng.choice(best_acts)


def make_bot(player_id: int, seed: int):
    return BlitzAssassinBot(player_id=player_id, seed=seed)
