"""基线策略：随机 / 强战术启发式（陪练与考官）。

强启发式 HeuristicAgent 特性：
- 战斗精确估算胜率（含真实侧翼加成与牵制、路径+攻击边跨溪惩罚、山丘优劣、平地上山翻面后战力）
- 优先斩首敌方主将（隆景/宇喜多/李如松）与清剿黄星 7 格区敌军
- 败方智能决策：列阵优先翻面保士气保阵地；散乱按士气安全边际与主将身份权衡撤退/阵亡
- 智能走位：抢占小丸山/望客岘制高点、组侧翼包抄、黄星 7 格争夺、保护散乱主将、援军积极入场
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from bjg_core import Action, data as D, hex as H           # noqa: E402
from bjg_core.state import JP, MING, FORMED, DISRUPTED, ONBOARD, OFFBOARD  # noqa: E402

_KEY_GENERALS = {"lirusong", "takakage", "ukita"}
_KEY_HILLS = {(1, 1), (1, 2), (3, 1), (3, 2), (4, 1), (4, 2)}  # 小丸山 & 望客岘


def _combat_win_prob(total: int, defense: int, terrain: str) -> float:
    need = defense - total
    if need <= 1:
        return 1.0
    if need > 6:
        return 0.0
    if terrain == "advantage":
        return 1.0 - ((need - 1) / 6.0) ** 2
    if terrain == "disadvantage":
        return ((7 - need) / 6.0) ** 2
    return (7 - need) / 6.0


def _rally_prob(need: int) -> float:
    if need >= 12:
        return 1.0
    if need < 2:
        return 0.0
    ok = sum(1 for a in range(1, 7) for b in range(1, 7) if a + b <= need)
    return ok / 36.0


class RandomAgent:
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def choose(self, legal: list[Action], side: str, game) -> Action:
        return self.rng.choice(legal)


class HeuristicAgent:
    """强战术启发式：精确战斗胜率 + 侧翼/山丘/黄星/主将攻防 + 智能败方/进占决策。"""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def _pick_top(self, scored: list[tuple[float, Action]], tol: float = 0.25) -> Action:
        scored.sort(key=lambda t: t[0], reverse=True)
        best = scored[0][0]
        top = [a for sc, a in scored if sc >= best - tol]
        return self.rng.choice(top)

    def _morale_margin(self, side: str, morale: int) -> int:
        # 本方还能承受多少次士气 -1 而不立即输掉
        return (morale - 1) if side == JP else (8 - morale)

    def _sim_hill_cost(self, u, path: list[tuple[int, int]]) -> tuple[bool, int]:
        """返回 (是否会从列阵翻散乱, 需支付的士气惩罚点数)。"""
        frm = u.cell
        face = u.face
        flipped = False
        morale_cost = 0
        for step in path:
            if D.is_hill(step) and (frm is None or not D.is_hill(frm)):
                if face == FORMED:
                    face = DISRUPTED
                    flipped = True
                else:
                    morale_cost += 1
            frm = step
        return flipped, morale_cost

    def _estimate_flank(self, game, attacker_uid: str, attacker_side: str,
                        attacker_end: tuple[int, int], defender) -> int:
        dcell = defender.cell
        ring = set(H.neighbors_cached(dcell, D.ROWS, D.COLS))
        def_ring_friends = [
            g.cell for g in game.onboard(defender.side)
            if g.uid != defender.uid and g.cell in ring
        ]
        bonus = 0
        for f in game.onboard(attacker_side):
            if f.uid == attacker_uid or f.cell not in ring:
                continue
            if not any(H.distance(f.cell, gc) == 1 for gc in def_ring_friends):
                bonus += 1
        return bonus

    def choose(self, legal: list[Action], side: str, game) -> Action:
        s = game.state
        enemy_side = MING if side == JP else JP

        if s.phase == "setup":
            # 优先放 (1,1) 小丸山西格，离大石桥与黑田侧翼更近
            for a in legal:
                if a.cell == (1, 1):
                    return a
            return self.rng.choice(legal)

        if s.phase == "bombard":
            scored = []
            for a in legal:
                if a.kind == "bombard":
                    t = s.units[a.target]
                    val = 30.0 if t.uid in _KEY_GENERALS else 15.0
                    val += t.atk * 3.0 - H.distance(t.cell, D.STAR)
                    scored.append((val, a))
                else:
                    scored.append((-10.0, a))
            return self._pick_top(scored)

        if s.phase == "combat":
            d = s.units[s.combat["defender"]]
            margin = self._morale_margin(d.side, s.morale)
            is_key = d.uid in _KEY_GENERALS
            scored = []
            for a in legal:
                if a.choice == "flip":
                    # 列阵翻面不扣士气且守住阵地，绝大多数情况最优
                    val = 25.0
                    if is_key and margin >= 2:
                        # 若主将已被多敌包围，略微降低硬抗倾向
                        adj_e = sum(1 for e in game.onboard(enemy_side)
                                    if H.distance(e.cell, d.cell) == 1 and not e.activated)
                        val -= adj_e * 6.0
                    scored.append((val, a))
                elif a.choice == "retreat":
                    cost = 2 if D.is_hill(a.cell) else 1
                    if cost > margin:
                        scored.append((-500.0, a))  # 撤退直接士气崩盘输掉
                    else:
                        val = 18.0 - cost * 7.0
                        if d.face == DISRUPTED:
                            val += 35.0 if is_key else 14.0
                        if H.distance(a.cell, D.STAR) <= 1:
                            val += 4.0
                        if margin - cost == 0:
                            val -= 10.0
                        scored.append((val, a))
                elif a.choice == "eliminate":
                    if is_key:
                        scored.append((-999.0, a))  # 绝不主动阵亡主将
                    else:
                        # 残局士气紧缺时，弃卒保士气有时优于掉 2 士气撤退
                        val = 5.0 if margin <= 1 else -8.0
                        scored.append((val, a))
            return self._pick_top(scored)

        if s.phase == "advance":
            target_cell = s.advance_cell
            margin = self._morale_margin(side, s.morale)
            scored = []
            for a in legal:
                if a.kind == "advance":
                    u = s.units[a.unit]
                    flipped, mcost = self._sim_hill_cost(u, [target_cell])
                    if mcost > margin:
                        scored.append((-500.0, a))
                        continue
                    val = 6.0
                    if H.distance(target_cell, D.STAR) <= 1:
                        val += 14.0
                    if target_cell in _KEY_HILLS:
                        val += 8.0
                    if flipped:
                        val -= 6.0 if u.uid not in _KEY_GENERALS else 14.0
                    if mcost > 0:
                        val -= 14.0 * mcost
                    if u.uid in _KEY_GENERALS and u.face == DISRUPTED:
                        adj_e = sum(1 for e in game.onboard(enemy_side)
                                    if H.distance(e.cell, target_cell) == 1)
                        val -= adj_e * 10.0
                    scored.append((val, a))
                else:
                    scored.append((0.0, a))
            return self._pick_top(scored)

        # ---------------- PH_ACT 统一战术评分 ----------------
        margin = self._morale_margin(side, s.morale)
        own_onboard = game.onboard(side)
        enemy_onboard = game.onboard(enemy_side)
        own_in_star7 = sum(1 for u in own_onboard if H.distance(u.cell, D.STAR) <= 1)
        enemy_in_star7 = [e for e in enemy_onboard if H.distance(e.cell, D.STAR) <= 1]

        scored: list[tuple[float, Action]] = []
        for a in legal:
            if a.kind == "wait":
                u = s.units[a.unit]
                # 正常单位尽量不白白待命；仅在所有行动均负收益时兜底
                base = -0.5 if u.status == ONBOARD else -4.0
                scored.append((base, a))
                continue

            u = s.units[a.unit]

            if a.kind == "rally":
                friends = sum(1 for f in own_onboard
                              if f.uid != u.uid and H.distance(f.cell, u.cell) == 1)
                p_ok = _rally_prob(u.df + friends)
                val = p_ok * (26.0 if u.uid in _KEY_GENERALS else 14.0)
                if u.spec["f_atk"] > u.spec["d_atk"]:
                    val += p_ok * 4.0
                scored.append((val, a))
                continue

            if a.kind in ("attack", "move_attack"):
                t = s.units[a.target]
                path = a.path if a.kind == "move_attack" else []
                frm = path[-1] if path else u.cell
                flipped, mcost = self._sim_hill_cost(u, path)
                if mcost > margin:
                    scored.append((-500.0, a))
                    continue
                eff_atk = u.spec["d_atk"] if (flipped or u.face == DISRUPTED) else u.spec["f_atk"]
                flank = self._estimate_flank(game, u.uid, side, frm, t)
                start = game._move_start(u, path) if path else u.cell
                crossed = (game._path_crossed_stream(start, path) if path else False) or (
                    D.is_stream_edge(frm, t.cell) and not D.is_bridge_edge(frm, t.cell)
                )
                total = eff_atk + flank - (1 if crossed else 0)
                a_hill, d_hill = D.is_hill(frm), D.is_hill(t.cell)
                terrain = "advantage" if (a_hill and not d_hill) else (
                    "disadvantage" if (d_hill and not a_hill) else "none")
                p_win = _combat_win_prob(total, t.df, terrain)

                # 目标价值（雨天禁撤退或退路全堵时，散乱敌军打赢即必杀！）
                no_retreat = (s.weather == "rain") or (len(game._retreat_cells(t)) == 0)
                if t.uid in _KEY_GENERALS and t.face == DISRUPTED:
                    t_val = 140.0 if no_retreat else 95.0
                elif t.uid in _KEY_GENERALS:
                    t_val = 42.0
                elif t.face == DISRUPTED:
                    t_val = 50.0 if no_retreat else 34.0
                else:
                    t_val = 22.0
                if H.distance(t.cell, D.STAR) <= 1:
                    t_val += 12.0

                # 期望收益 - 代价；低胜率硬攻扣分
                val = p_win * t_val - (1.0 - p_win) * 4.0
                if p_win < 0.30 and not (t.uid in _KEY_GENERALS and t.face == DISRUPTED):
                    val -= 10.0
                if flipped:
                    val -= 6.0 if u.uid not in _KEY_GENERALS else 15.0
                if mcost > 0:
                    # 日军避免无谓把战意拉低到 2/3 触发畏战
                    fear_pen = 6.0 if (side == JP and (s.morale - mcost) in (2, 3)) else 0.0
                    val -= (16.0 * mcost + fear_pen)
                if u.status == OFFBOARD:
                    val += 8.0
                scored.append((val, a))
                continue

            if a.kind == "move":
                dst = a.path[-1]
                flipped, mcost = self._sim_hill_cost(u, a.path)
                if mcost > margin:
                    scored.append((-500.0, a))
                    continue

                val = 0.0
                if u.status == OFFBOARD:
                    start = game._move_start(u, a.path) or dst
                    d0 = H.distance(start, D.STAR)
                    d1 = H.distance(dst, D.STAR)
                    val += 15.0 + 3.0 * (d0 - d1)
                else:
                    d0 = H.distance(u.cell, D.STAR)
                    d1 = H.distance(dst, D.STAR)
                    val += 2.8 * (d0 - d1)

                # 黄星 7 格争夺
                in_star7_after = H.distance(dst, D.STAR) <= 1
                in_star7_before = u.cell is not None and H.distance(u.cell, D.STAR) <= 1
                if side == MING:
                    if in_star7_after and not in_star7_before:
                        val += 18.0 if own_in_star7 == 0 else (8.0 if own_in_star7 == 1 else 2.0)
                    elif in_star7_before and not in_star7_after and own_in_star7 <= 1:
                        val -= 18.0  # 不要轻易丢掉唯一的黄星占领单位
                else:
                    # 日军：压入黄星区并贴身围攻黄星明军
                    if in_star7_after and not in_star7_before:
                        val += 10.0
                    for e in enemy_in_star7:
                        if H.distance(dst, e.cell) == 1:
                            val += 7.0

                # 侧翼阵型：贴近已被友军接敌的敌人，准备下一动侧翼围攻；
                # 若顺便堵住散乱敌军退路（尤其主将），额外加分
                for e in enemy_onboard:
                    if H.distance(dst, e.cell) == 1:
                        has_friend_adj = any(
                            f.uid != u.uid and H.distance(f.cell, e.cell) == 1
                            for f in own_onboard
                        )
                        if has_friend_adj:
                            val += 6.0 if e.uid not in _KEY_GENERALS else 12.0
                        if e.face == DISRUPTED and H.neighbor_dir(e.cell, dst) in H.RETREAT_DIRS[enemy_side]:
                            val += 10.0 if e.uid in _KEY_GENERALS else 4.0

                # 侧翼牵制卡位：贴近己方被围单位（主将/黄星守军）且邻接围攻敌军，可抵消敌方侧翼
                for f in own_onboard:
                    if f.uid == u.uid or H.distance(dst, f.cell) != 1:
                        continue
                    negated_cnt = sum(
                        1 for e in enemy_onboard
                        if H.distance(e.cell, f.cell) == 1 and H.distance(e.cell, dst) == 1
                    )
                    if negated_cnt > 0:
                        w_prot = 8.0 if (f.uid in _KEY_GENERALS or H.distance(f.cell, D.STAR) <= 1) else 4.0
                        val += w_prot * negated_cnt

                # 占山制高点（小丸山/望客岘）
                if dst in _KEY_HILLS:
                    val += 7.0
                if flipped:
                    val -= 4.5 if dst in _KEY_HILLS else 9.0
                    if u.uid in _KEY_GENERALS:
                        val -= 8.0
                if mcost > 0:
                    fear_pen = 6.0 if (side == JP and (s.morale - mcost) in (2, 3)) else 0.0
                    val -= (15.0 * mcost + fear_pen)

                # 主将/雨天散乱单位安全：远离多个未激活敌军
                if (u.uid in _KEY_GENERALS or s.weather == "rain") and (u.face == DISRUPTED or flipped):
                    adj_threat = sum(1 for e in enemy_onboard
                                     if H.distance(dst, e.cell) <= 2 and not e.activated)
                    val -= adj_threat * (11.0 if u.uid in _KEY_GENERALS else 5.0)

                scored.append((val, a))

        return self._pick_top(scored)
