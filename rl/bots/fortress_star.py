"""FortressStar：阵地控场、黄星 7 格争夺与士气消耗型专家。

策略风格：
- 死守黄星 7 格胜利区与小丸山 (1,1)(1,2)、望客岘 (3,1)(3,2)(4,1)(4,2) 制高点，围绕回合末黄星士气拉锯与第 8 回合战意线稳步压制。
- 高权重强化侧翼牵制抵消（贴身卡位保护主将与黄星守军），积极重整散乱关键部队，严控平地上山士气代价与日军畏战阈值（战意 2/3）。
- 对 Top-7 阵地候选动作执行 1-ply 精确期望校验（含机会节点与败方/进占微阶段），稳健扎实、决策极快（单步均耗 ~10ms）。
"""
from __future__ import annotations

import time

from bjg_core import Action, hex as H
from bjg_core.state import DISRUPTED, FORMED, JP, MING, PH_ACT
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    KEY_GENERALS,
    KEY_HILLS,
    STAR,
    enemy_of,
    eval_state,
    resolve_micro_and_chance,
    score_actions_fast,
    select_diverse_candidates,
)

BOT_NAME = "FortressStar"
BOT_DESC = "【v1基准·阵地控场】死守黄星 7 格与小丸山/望客岘制高点、侧翼牵制卡位与士气消耗，1-ply 精确期望校验。"

_EVAL_WEIGHTS = {
    "morale": 1.45,
    "star_proj": 1.65,
    "general_safety": 1.55,
    "general_hunt": 0.95,
    "material": 1.05,
    "position": 1.45,
    "flank": 1.05,
    "tempo": 0.95,
}

_ACT_WEIGHTS = {
    "aggression": 0.90,
    "star_control": 1.60,
    "pinning": 1.65,
    "retreat_block": 0.95,
    "morale_care": 1.50,
}


class FortressStarBot(BaseBjgBot):
    """Positional Yellow Star fortress & morale-attrition bot with 1-ply exact verification."""

    def __init__(self, player_id: int, seed: int = 0, top_k: int = 7, budget_ms: float = 40.0):
        super().__init__(player_id, seed)
        self._top_k = top_k
        self._budget_s = budget_ms / 1000.0

    def _eval_leaf(self, state) -> float:
        gm = state.engine
        base = eval_state(gm, self._side, _EVAL_WEIGHTS)
        if abs(base) >= 9000.0:
            return base

        # Extra fortress / pinning / cohesion evaluation
        enemy = enemy_of(self._side)
        own_on = gm.onboard(self._side)
        enemy_on = gm.onboard(enemy)
        bonus = 0.0

        # 1. Mutual support & flank pinning around Star zone & key hills
        for u in own_on:
            in_core = (H.distance(u.cell, STAR) <= 1 or u.cell in KEY_HILLS)
            adj_f = sum(1 for f in own_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1)
            if in_core:
                bonus += 4.0 if u.face == FORMED else 1.5
                bonus += min(adj_f, 2) * 3.0
            # Reward pinning: if u is adjacent to a threatened friendly unit AND an enemy touching that ally
            for f in own_on:
                if f.uid == u.uid or H.distance(u.cell, f.cell) != 1:
                    continue
                pinned = sum(
                    1 for e in enemy_on
                    if H.distance(e.cell, f.cell) == 1 and H.distance(e.cell, u.cell) == 1
                )
                if pinned > 0:
                    w_p = 4.5 if (f.uid in KEY_GENERALS or H.distance(f.cell, STAR) <= 1) else 2.0
                    bonus += w_p * pinned

        # 2. Penalize enemy units holding key hills
        for e in enemy_on:
            if e.cell in KEY_HILLS:
                bonus -= 4.5

        return base + bonus

    def _boost_fortress_candidates(self, gm, scored: list[tuple[float, Action]]):
        s = gm.state
        boosted: list[tuple[float, Action]] = []
        for sc, a in scored:
            extra = 0.0
            if a.kind == "rally":
                u = s.units[a.unit]
                if u.uid in KEY_GENERALS or u.cell in KEY_HILLS or H.distance(u.cell, STAR) <= 1:
                    extra += 8.0
            elif a.kind == "move":
                dst = a.path[-1]
                if dst in KEY_HILLS:
                    extra += 5.0
                if H.distance(dst, STAR) <= 1:
                    extra += 5.0
            elif a.kind in ("attack", "move_attack"):
                t = s.units[a.target]
                # Clearing enemy out of Yellow Star 7-zone or key hills
                if H.distance(t.cell, STAR) <= 1:
                    extra += 8.0
                if t.cell in KEY_HILLS:
                    extra += 5.0
            boosted.append((sc + extra, a))
        boosted.sort(key=lambda t: t[0], reverse=True)
        return boosted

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
                v = resolve_micro_and_chance(nxt, self._player_id, self._eval_leaf, max_micro=6)
                if v > best_v + 1e-6:
                    best_v = v
                    best_acts = [a]
                elif abs(v - best_v) <= 1e-6:
                    best_acts.append(a)
            return self._rng.choice(best_acts)

        scored = score_actions_fast(gm, self._side, legal, _ACT_WEIGHTS)
        scored = self._boost_fortress_candidates(gm, scored)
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
            v_adj = v + 0.02 * h_sc
            if v_adj > best_v + 0.15:
                best_v = v_adj
                best_acts = [a]
            elif v_adj >= best_v - 0.15:
                best_acts.append(a)
        return self._rng.choice(best_acts)


def make_bot(player_id: int, seed: int):
    return FortressStarBot(player_id=player_id, seed=seed)
