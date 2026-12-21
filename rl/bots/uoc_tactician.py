"""UoCPatternTactician：Unity of Command 离散战法模式匹配与杀伤链规划专家。

核心架构（流派 C · 商业兵棋离散战法包，零神经网络）：
- 显式识别并动态激活 5 大高价值兵棋离散战法包（Tactical Packages）：
  1) 斩首杀伤链（DECAP_PKG）：检测敌主将散乱或退路≤1，联动“封退路→叠侧翼→强攻斩首”。
  2) 反牵制破防包（PIN_BREAK）：识别正在抵消我方侧翼的敌方牵制单位，优先击打/逼退破防。
  3) 雨天处决包（RAIN_EXEC）：暴雨回合（禁撤退）自动切入高烈度处决模式，优先打击一切散乱敌军。
  4) 高地堡垒锚点（HILL_ANCHOR）：以列阵高防单位抢占并固化小丸山/望客岘 2d6 取大制高点。
  5) 黄星 7 格锁控包（STAR_LOCK）：结合本回合剩余激活数锁死黄星 7 格归属。
- 对战法包筛选的 Top-8 候选执行精确 1-ply 期望 + Top-3 轻量 2-ply 校验（单步均耗 ~30ms）。
"""
from __future__ import annotations

import time

from bjg_core import Action, data as D, hex as H
from bjg_core.state import DISRUPTED, FORMED, JP, MING, ONBOARD, PH_ACT, PH_SETUP, RAIN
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

BOT_NAME = "UoCPatternTactician"
BOT_DESC = (
    "【流派C·离散战法包】Unity of Command 战法模式匹配引擎：显式识别斩首杀伤链、"
    "反牵制破防、雨天处决、高地堡垒锚点与黄星锁控 5 大战法包 + 精确期望校验，零神经网络。"
)

_EVAL_W = {
    "morale": 1.48,
    "star_proj": 1.72,
    "general_safety": 1.60,
    "general_hunt": 1.45,
    "material": 1.08,
    "position": 1.42,
    "pinning": 1.55,
    "flank": 1.35,
    "tempo": 1.05,
}

_ACT_W = {
    "aggression": 1.20,
    "star_control": 1.48,
    "pinning": 1.55,
    "retreat_block": 1.40,
    "morale_care": 1.38,
}


def _detect_enemy_pinners(gm, side: str) -> set[str]:
    """Find enemy units currently negating our flankers around another enemy unit."""
    enemy = enemy_of(side)
    own_on = gm.onboard(side)
    enemy_on = gm.onboard(enemy)
    pinners: set[str] = set()
    for target in enemy_on:
        adj_own = [u for u in own_on if H.distance(u.cell, target.cell) == 1]
        if len(adj_own) < 2:
            continue
        for g in enemy_on:
            if g.uid == target.uid or H.distance(g.cell, target.cell) != 1:
                continue
            if any(H.distance(g.cell, u.cell) == 1 for u in adj_own):
                pinners.add(g.uid)
    return pinners


class UoCPatternTacticianBot(BaseBjgBot):
    """Unity-of-Command discrete tactical pattern matcher with 1~2-ply exact verification."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 48.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _EVAL_W)

    def _ply1(self, state) -> float:
        return resolve_micro_and_chance(state, self._player_id, self._eval_leaf, max_micro=5)

    def _apply_uoc_patterns(self, gm, legal: list[Action]) -> list[tuple[float, Action]]:
        s = gm.state
        enemy = enemy_of(self._side)
        is_rain = (s.weather == RAIN)
        base_scored = score_actions_v2(gm, self._side, legal, _ACT_W)

        own_on = gm.onboard(self._side)
        enemy_on = gm.onboard(enemy)
        pinners = _detect_enemy_pinners(gm, self._side)

        # Detect vulnerable enemy key generals (DECAP_PKG)
        vuln_gens = []
        for e in enemy_on:
            if e.uid in KEY_GENERALS:
                ret = 0 if is_rain else len(gm._retreat_cells(e))
                if e.face == DISRUPTED or ret <= 1:
                    vuln_gens.append((e, ret))

        out: list[tuple[float, Action]] = []
        for sc, a in base_scored:
            bonus = 0.0
            if a.kind in ("attack", "move_attack"):
                t = s.units[a.target]
                # 1. DECAP_PKG: kill-chain strike on vulnerable general
                if t.uid in KEY_GENERALS:
                    ret = 0 if is_rain else len(gm._retreat_cells(t))
                    if t.face == DISRUPTED:
                        bonus += 22.0 if ret == 0 else 12.0
                    elif ret <= 1:
                        bonus += 8.0
                # 2. PIN_BREAK: attack an enemy unit currently pinning our flankers
                if t.uid in pinners:
                    bonus += 10.5
                # 3. RAIN_EXEC: in rain, any disrupted enemy dies on hit!
                if is_rain and t.face == DISRUPTED:
                    bonus += 16.0
                # 4. HILL_ANCHOR: downhill 2d6-max strike
                frm = a.path[-1] if a.path else s.units[a.unit].cell
                if frm is not None and D.is_hill(frm) and not D.is_hill(t.cell):
                    bonus += 5.5

            elif a.kind == "move":
                dst = a.path[-1]
                u = s.units[a.unit]
                # 1. DECAP_PKG: step onto vulnerable enemy general's retreat hex or flank ring
                for g, ret in vuln_gens:
                    if H.distance(dst, g.cell) == 1:
                        if H.neighbor_dir(g.cell, dst) in H.RETREAT_DIRS[enemy]:
                            bonus += 18.0 if g.face == DISRUPTED else 8.0
                        else:
                            bonus += 7.0
                # 4. HILL_ANCHOR: high-defense formed unit anchoring 小丸山 / 望客岘
                if dst in KEY_HILLS and u.face == FORMED and u.spec["d_def"] >= 7:
                    bonus += 6.5
                # 5. STAR_LOCK: late-turn Star-7 lock-in
                rem_own = sum(1 for f in own_on if not f.activated)
                if rem_own <= 2 and H.distance(dst, STAR) <= 1:
                    bonus += 7.0

            elif a.kind == "rally":
                u = s.units[a.unit]
                # High-value anchor or general rally
                if u.uid in KEY_GENERALS or u.cell in KEY_HILLS:
                    bonus += 7.5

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
        legal = dedup_actions(state.engine, state.legal_action_objects())
        if not legal:
            return self._eval_leaf(state)
        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _ACT_W)
        cands = select_diverse_candidates(scored, 4, max_per_unit=2)
        maximizing = (cur == self._player_id)
        best = -1e9 if maximizing else 1e9
        for _, a in cands:
            if time.perf_counter() >= deadline and -1e8 < best < 1e8:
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

        scored = self._apply_uoc_patterns(gm, legal)
        cands = select_diverse_candidates(scored, 9, max_per_unit=2)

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

        top3 = ply1_res[:3]
        deep: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        for idx, (v1, _, a) in enumerate(top3):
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

        if len(deep) == len(top3):
            deep.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return deep[0][2]
        return ply1_res[0][2]


def make_bot(player_id: int, seed: int):
    return UoCPatternTacticianBot(player_id=player_id, seed=seed)
