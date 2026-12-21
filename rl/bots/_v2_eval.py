"""Shared v2 evaluation & action pre-scorer for v2 bots (strictly separate from _common.py).

Prefixed with '_' so tools/az_league.py ignores it.
Designed from 295-match live league log diagnostics:
- Incorporates FortressStar's proven flank-pinning, key-hill cohesion, and Star-7 dominance.
- Fixes MING turn8_track attrition weakness via stronger Star-7/within-2 occupation & JP fear targeting.
- Fixes JP morale_below_1 & takakage_dead weakness via strict general escort & Star-clearing priority.
- Adds opponent immediate-threat exposure penalty on disrupted & key general units.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "core") not in sys.path:
    sys.path.insert(0, str(_ROOT / "core"))

from bjg_core import Action, data as D, hex as H  # noqa: E402
from bjg_core.state import (  # noqa: E402
    JP, MING, FORMED, DISRUPTED, ONBOARD, OFFBOARD, DEAD, CLEAR, RAIN,
    PH_SETUP, PH_BOMBARD, PH_ACT, PH_COMBAT, PH_ADVANCE, PH_OVER,
)
from rl.bots._common import (  # noqa: E402
    KEY_GENERALS,
    KEY_HILLS,
    STAR,
    combat_win_prob,
    enemy_of,
    estimate_flank,
    morale_margin,
    rally_prob,
    sim_hill_cost,
)

# High-value tactical hills (小丸山 is #1 strategic anchor; 望客岘 is #2)
XIAOWAN_HILLS = frozenset({(1, 1), (1, 2)})
WANGKE_HILLS = frozenset({(3, 1), (3, 2), (4, 1), (4, 2)})

DEFAULT_V2_WEIGHTS = {
    "morale": 1.45,
    "star_proj": 1.65,
    "general_safety": 1.55,
    "general_hunt": 1.25,
    "material": 1.05,
    "position": 1.40,
    "pinning": 1.45,
    "flank": 1.15,
    "tempo": 1.05,
}


def _unit_val(u) -> float:
    spec = u.spec
    v = 12.0 + spec["f_atk"] * 3.5 + (spec["f_def"] - 5) * 2.2
    if spec["cavalry"]:
        v += 3.5
    if u.uid in KEY_GENERALS:
        v += 15.0
    return v


def eval_state_v2(gm, pov_side: str, w: dict[str, float] | None = None) -> float:
    """Calibrated v2 board evaluation incorporating league log insights."""
    s = gm.state
    if s.phase == PH_OVER:
        if s.winner == pov_side:
            return 10000.0
        if s.winner is not None:
            return -10000.0
        return 0.0

    wt = w or DEFAULT_V2_WEIGHTS
    w_morale = wt.get("morale", 1.45)
    w_star = wt.get("star_proj", 1.65)
    w_gsafe = wt.get("general_safety", 1.55)
    w_ghunt = wt.get("general_hunt", 1.25)
    w_mat = wt.get("material", 1.05)
    w_pos = wt.get("position", 1.40)
    w_pin = wt.get("pinning", 1.45)
    w_flank = wt.get("flank", 1.15)
    w_tempo = wt.get("tempo", 1.05)

    enemy = enemy_of(pov_side)
    score = 0.0

    # 1. Morale track with strong Turn 5-8 threshold urgency & JP fear awareness
    turn_urgency = 1.0 + 0.16 * (s.turn - 1)
    jp_adv = s.morale - 4.5
    morale_val = jp_adv * 30.0 * turn_urgency

    if s.morale <= 1:
        morale_val -= 75.0
    elif s.morale == 2:
        morale_val -= 28.0
    elif s.morale >= 8:
        morale_val += 75.0
    elif s.morale == 7:
        morale_val += 28.0

    # Decisive T8 morale threshold (<=4 MING wins, >=5 JP wins)
    if s.turn >= 5:
        th_bonus = {5: 12.0, 6: 24.0, 7: 44.0, 8: 80.0}[s.turn]
        morale_val += th_bonus if s.morale >= 5 else -th_bonus

    # JP fear penalty: morale 2 freezes Kuroda & Takakage; morale 3 freezes Ishida & Ukita
    if s.morale in (2, 3):
        feared_cnt = sum(
            1 for u in s.units.values()
            if u.side == JP and u.status != DEAD and u.spec.get("fear") == s.morale
        )
        morale_val -= feared_cnt * 12.0

    score += (morale_val if pov_side == JP else -morale_val) * w_morale

    # 2. Units & spatial control
    own_on = []
    enemy_on = []
    ming_in_star7 = 0
    ming_in_star2 = 0
    jp_in_star7 = 0
    ming_formed_star7 = 0

    for u in s.units.values():
        if u.status == DEAD:
            mv = _unit_val(u) * 1.18 * w_mat
            score += (-mv if u.side == pov_side else mv)
            continue

        if u.status == OFFBOARD:
            mv = _unit_val(u) * (0.78 if u.spec["entry"] <= s.turn else 0.55) * w_mat
            score += (mv if u.side == pov_side else -mv)
            continue

        c = u.cell
        d_star = H.distance(c, STAR)
        if u.side == MING:
            if d_star <= 1:
                ming_in_star7 += 1
                ming_in_star2 += 1
                if u.face == FORMED:
                    ming_formed_star7 += 1
            elif d_star <= 2:
                ming_in_star2 += 1
        else:
            if d_star <= 1:
                jp_in_star7 += 1

        if u.side == pov_side:
            own_on.append(u)
        else:
            enemy_on.append(u)

        # Material & state
        mv = _unit_val(u)
        if u.face == DISRUPTED:
            mv -= (5.0 if u.spec["d_def"] >= 9 else 11.5)
        if gm._fear(u):
            mv -= 8.0
        score += (mv if u.side == pov_side else -mv) * w_mat

        # Positional value: Star 7-zone + 小丸山 / 望客岘
        pos_v = 0.0
        if d_star == 0:
            pos_v += 11.0
        elif d_star == 1:
            pos_v += 8.0
        elif d_star == 2:
            pos_v += 3.0
        else:
            pos_v -= d_star * 0.9

        if c in XIAOWAN_HILLS:
            pos_v += 9.5
        elif c in WANGKE_HILLS:
            pos_v += 7.5
        elif D.is_hill(c):
            pos_v += 2.0

        # Tempo: unactivated units still able to act this turn
        if not u.activated and not gm._fear(u):
            t_v = 3.5 if u.face == FORMED else 2.0
            score += (t_v if u.side == pov_side else -t_v) * w_tempo

        score += (pos_v if u.side == pov_side else -pos_v) * w_pos

    # 3. Projected end-of-turn Yellow Star morale swing (critical for both JP and MING!)
    # Check remaining unactivated units: late in turn, current Star occupancy is nearly locked in!
    rem_act = sum(1 for u in own_on if not u.activated) + sum(1 for e in enemy_on if not e.activated)
    lock_mult = 1.25 if rem_act <= 3 else 1.0
    star_swing_jp = 0.0
    if ming_in_star7 > 0:
        star_swing_jp = (-28.0 if s.morale > 1 else -90.0) * lock_mult
        if ming_in_star7 >= 2:
            star_swing_jp -= 8.0
        if ming_formed_star7 >= 1:
            star_swing_jp -= 4.5  # Formed Ming unit in Star-7 is much harder to dislodge
    elif ming_in_star2 == 0:
        star_swing_jp = (26.0 if s.morale < 8 else 85.0) * lock_mult
    else:
        # Neutral (MING at distance 2): slight edge to JP holding Star-7,
        # but MING has a threat to step in if unactivated
        star_swing_jp = 2.5 * jp_in_star7 - 2.0 * ming_in_star2

    # Extra turn-8 exact end-of-turn morale projection!
    if s.turn == 8:
        proj_morale = s.morale + (-1 if ming_in_star7 > 0 else (1 if ming_in_star2 == 0 else 0))
        if proj_morale <= 4:
            star_swing_jp -= 55.0 * lock_mult
        else:
            star_swing_jp += 55.0 * lock_mult

    score += (star_swing_jp if pov_side == JP else -star_swing_jp) * w_star

    # 4. Flank-pinning, fortress cohesion, general safety, & decapitation pressure
    is_rain = (s.weather == RAIN)

    for u in own_on:
        adj_e = [e for e in enemy_on if H.distance(e.cell, u.cell) == 1]
        adj_f = [f for f in own_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1]
        retreats = 0 if is_rain else len(gm._retreat_cells(u))

        # Core fortress cohesion
        if H.distance(u.cell, STAR) <= 1 or u.cell in KEY_HILLS:
            score += (4.5 if u.face == FORMED else 1.5) * w_pin
            score += min(len(adj_f), 2) * 3.0 * w_pin

        # Flank-pinning: negating enemy flankers attacking our adjacent allies
        for f in adj_f:
            pinned = sum(1 for e in adj_e if H.distance(e.cell, f.cell) == 1)
            if pinned > 0:
                w_p = 5.0 if (f.uid in KEY_GENERALS or H.distance(f.cell, STAR) <= 1) else 2.2
                score += w_p * pinned * w_pin

        if u.uid in KEY_GENERALS:
            danger = 0.0
            unact_near = sum(
                1 for e in enemy_on
                if not e.activated and not gm._fear(e)
                and H.distance(e.cell, u.cell) <= (3 if (e.spec["cavalry"] and not is_rain) else 2)
            )
            if u.face == DISRUPTED:
                danger += 26.0 + len(adj_e) * 20.0 + unact_near * 12.0
                if retreats == 0:
                    danger += 50.0 + len(adj_e) * 40.0
                elif retreats == 1:
                    danger += 15.0
            else:
                danger += len(adj_e) * 7.0 + unact_near * 3.0
                if retreats == 0:
                    danger += 7.0
            danger = max(0.0, danger - len(adj_f) * 5.5)
            score -= danger * w_gsafe
        else:
            if u.face == DISRUPTED and retreats == 0 and adj_e:
                score -= (11.0 + 8.0 * len(adj_e)) * w_flank

    for e in enemy_on:
        adj_own = [u for u in own_on if H.distance(u.cell, e.cell) == 1]
        adj_ef = [f for f in enemy_on if f.uid != e.uid and H.distance(f.cell, e.cell) == 1]
        retreats = 0 if is_rain else len(gm._retreat_cells(e))

        if e.cell in KEY_HILLS:
            score -= 4.5 * w_pos

        if e.uid in KEY_GENERALS:
            hunt = 0.0
            if e.face == DISRUPTED:
                hunt += 26.0 + len(adj_own) * 22.0
                if retreats == 0:
                    hunt += 48.0 + len(adj_own) * 40.0
                elif retreats == 1:
                    hunt += 15.0
            else:
                hunt += len(adj_own) * 7.5
                if retreats == 0:
                    hunt += 7.5
            hunt = max(0.0, hunt - len(adj_ef) * 4.5)
            score += hunt * w_ghunt
        else:
            if len(adj_own) >= 2:
                score += (len(adj_own) - 1) * 6.0 * w_flank
            if e.face == DISRUPTED and retreats == 0 and adj_own:
                score += (11.0 + 8.0 * len(adj_own)) * w_flank

    return score


def score_actions_v2(
    gm,
    side: str,
    legal: list[Action],
    aw: dict[str, float] | None = None,
) -> list[tuple[float, Action]]:
    """Fast v2 tactical action scorer with asymmetric MING/JP Star & general priorities."""
    s = gm.state
    enemy_side = enemy_of(side)
    wt = aw or {}
    w_agg = wt.get("aggression", 1.05)
    w_star = wt.get("star_control", 1.45)
    w_pin = wt.get("pinning", 1.45)
    w_rblk = wt.get("retreat_block", 1.15)
    w_mcare = wt.get("morale_care", 1.35)

    if s.phase == PH_SETUP:
        out = [((10.5 if a.cell == (1, 1) else 9.0), a) for a in legal]
        out.sort(key=lambda t: t[0], reverse=True)
        return out

    if s.phase == PH_BOMBARD:
        out = []
        for a in legal:
            if a.kind == "bombard":
                t = s.units[a.target]
                val = (40.0 if t.uid in KEY_GENERALS else 17.0) * w_agg
                val += t.atk * 3.5 - H.distance(t.cell, STAR)
                out.append((val, a))
            else:
                out.append((-10.0, a))
        out.sort(key=lambda t: t[0], reverse=True)
        return out

    if s.phase == PH_COMBAT:
        d = s.units[s.combat["defender"]]
        margin = morale_margin(d.side, s.morale)
        is_key = d.uid in KEY_GENERALS
        enemy_on = gm.onboard(enemy_side)
        out = []
        for a in legal:
            if a.choice == "flip":
                val = 27.0 * w_mcare
                if is_key and margin >= 2:
                    adj_e = sum(1 for e in enemy_on if H.distance(e.cell, d.cell) == 1 and not e.activated)
                    val -= adj_e * 8.0
                if H.distance(d.cell, STAR) <= 1:
                    val += 7.0 * w_star
                out.append((val, a))
            elif a.choice == "retreat":
                cost = 2 if D.is_hill(a.cell) else 1
                if cost > margin:
                    out.append((-900.0, a))
                else:
                    val = 18.0 - cost * 7.5 * w_mcare
                    if d.face == DISRUPTED:
                        val += 48.0 if is_key else 17.0
                    if H.distance(a.cell, STAR) <= 1:
                        val += 7.0 * w_star
                    if a.cell in KEY_HILLS:
                        val += 4.0 * w_star
                    if margin - cost == 0:
                        val -= 15.0 * w_mcare
                    if d.side == JP and (s.morale - cost) in (2, 3):
                        val -= 8.0 * w_mcare
                    out.append((val, a))
            elif a.choice == "eliminate":
                if is_key:
                    out.append((-999.0, a))
                else:
                    out.append(((8.0 if margin <= 1 else -10.0) * w_mcare, a))
            else:
                out.append((0.0, a))
        out.sort(key=lambda t: t[0], reverse=True)
        return out

    if s.phase == PH_ADVANCE:
        target_cell = s.advance_cell
        margin = morale_margin(side, s.morale)
        enemy_on = gm.onboard(enemy_side)
        out = []
        for a in legal:
            if a.kind == "advance":
                u = s.units[a.unit]
                flipped, mcost = sim_hill_cost(u, [target_cell])
                if mcost > margin:
                    out.append((-800.0, a))
                    continue
                val = 7.5
                if H.distance(target_cell, STAR) <= 1:
                    val += 17.0 * w_star
                if target_cell in KEY_HILLS:
                    val += 10.0 * w_star
                if flipped:
                    val -= (18.0 if u.uid in KEY_GENERALS else 6.0) * w_mcare
                if mcost > 0:
                    val -= 16.0 * mcost * w_mcare
                if u.uid in KEY_GENERALS and (u.face == DISRUPTED or flipped):
                    adj_e = sum(1 for e in enemy_on if H.distance(e.cell, target_cell) == 1)
                    val -= adj_e * 15.0 * w_pin
                out.append((val, a))
            else:
                out.append((0.0, a))
        out.sort(key=lambda t: t[0], reverse=True)
        return out

    # ---------------- PH_ACT ----------------
    margin = morale_margin(side, s.morale)
    own_on = gm.onboard(side)
    enemy_on = gm.onboard(enemy_side)
    own_in_star7 = sum(1 for u in own_on if H.distance(u.cell, STAR) <= 1)
    enemy_in_star7 = [e for e in enemy_on if H.distance(e.cell, STAR) <= 1]
    is_rain = (s.weather == RAIN)
    enemy_retreats = {e.uid: (0 if is_rain else len(gm._retreat_cells(e))) for e in enemy_on}
    late_ming_push = (side == MING and s.turn >= 4 and s.morale >= 4)

    scored: list[tuple[float, Action]] = []
    for a in legal:
        if a.kind == "wait":
            u = s.units[a.unit]
            scored.append((-0.5 if u.status == ONBOARD else -5.5, a))
            continue

        u = s.units[a.unit]

        if a.kind == "rally":
            friends = sum(1 for f in own_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1)
            p_ok = rally_prob(u.df + friends)
            base_r = 34.0 if u.uid in KEY_GENERALS else 15.5
            if u.cell in KEY_HILLS or H.distance(u.cell, STAR) <= 1:
                base_r += 6.5 * w_star
            val = p_ok * base_r * w_pin
            if u.spec["f_atk"] > u.spec["d_atk"]:
                val += p_ok * 4.5
            scored.append((val, a))
            continue

        if a.kind in ("attack", "move_attack"):
            t = s.units[a.target]
            path = a.path if a.kind == "move_attack" else []
            frm = path[-1] if path else u.cell
            flipped, mcost = sim_hill_cost(u, path)
            if mcost > margin:
                scored.append((-800.0, a))
                continue

            eff_atk = u.spec["d_atk"] if (flipped or u.face == DISRUPTED) else u.spec["f_atk"]
            flank = estimate_flank(gm, u.uid, side, t)
            start = gm._move_start(u, path) if path else u.cell
            crossed = (gm._path_crossed_stream(start, path) if path else False) or (
                D.is_stream_edge(frm, t.cell) and not D.is_bridge_edge(frm, t.cell)
            )
            total = eff_atk + flank - (1 if crossed else 0)
            a_hill, d_hill = D.is_hill(frm), D.is_hill(t.cell)
            terrain = (
                "advantage" if (a_hill and not d_hill) else
                ("disadvantage" if (d_hill and not a_hill) else "none")
            )
            p_win = combat_win_prob(total, t.df, terrain)

            no_retreat = (enemy_retreats[t.uid] == 0)
            if t.uid in KEY_GENERALS and t.face == DISRUPTED:
                t_val = (170.0 if no_retreat else 110.0) * w_agg
            elif t.uid in KEY_GENERALS:
                t_val = 50.0 * w_agg
            elif t.face == DISRUPTED:
                t_val = (58.0 if no_retreat else 38.0) * w_agg
            else:
                t_val = 24.0 * w_agg

            if H.distance(t.cell, STAR) <= 1:
                t_val += (20.0 if side == JP else 14.0) * w_star
            if t.cell in KEY_HILLS:
                t_val += 8.0 * w_star

            val = p_win * t_val - (1.0 - p_win) * 4.5
            if p_win < 0.28 and not (t.uid in KEY_GENERALS and t.face == DISRUPTED):
                val -= 11.0
            if flipped:
                val -= (17.0 if u.uid in KEY_GENERALS else 6.0) * w_mcare
            if mcost > 0:
                fear_pen = 8.0 if (side == JP and (s.morale - mcost) in (2, 3)) else 0.0
                val -= (17.5 * mcost + fear_pen) * w_mcare
            if u.status == OFFBOARD:
                val += 9.5
            # Bonus if move_attack also lands MING inside Star-7!
            if side == MING and path and H.distance(frm, STAR) <= 1 and own_in_star7 == 0:
                val += 14.0 * w_star
            scored.append((val, a))
            continue

        if a.kind == "move":
            dst = a.path[-1]
            flipped, mcost = sim_hill_cost(u, a.path)
            if mcost > margin:
                scored.append((-800.0, a))
                continue

            val = 0.0
            if u.status == OFFBOARD:
                start = gm._move_start(u, a.path) or dst
                d0 = H.distance(start, STAR)
                d1 = H.distance(dst, STAR)
                val += 16.5 + 3.4 * (d0 - d1)
            else:
                d0 = H.distance(u.cell, STAR)
                d1 = H.distance(dst, STAR)
                val += 3.0 * (d0 - d1) * w_star

            in_star7_after = H.distance(dst, STAR) <= 1
            in_star7_before = (u.cell is not None and H.distance(u.cell, STAR) <= 1)
            if side == MING:
                star_mult = 1.35 if late_ming_push else 1.0
                if in_star7_after and not in_star7_before:
                    val += (26.0 if own_in_star7 == 0 else (11.0 if own_in_star7 == 1 else 3.0)) * w_star * star_mult
                elif in_star7_before and not in_star7_after and own_in_star7 <= 1:
                    val -= 26.0 * w_star * star_mult
            else:
                if in_star7_after and not in_star7_before:
                    val += 12.0 * w_star
                for e in enemy_in_star7:
                    if H.distance(dst, e.cell) == 1:
                        val += 9.5 * w_star

            for e in enemy_on:
                if H.distance(dst, e.cell) == 1:
                    has_friend_adj = any(
                        f.uid != u.uid and H.distance(f.cell, e.cell) == 1
                        for f in own_on
                    )
                    if has_friend_adj:
                        val += (15.0 if e.uid in KEY_GENERALS else 7.5) * w_agg
                    if e.face == DISRUPTED and H.neighbor_dir(e.cell, dst) in H.RETREAT_DIRS[enemy_side]:
                        val += (16.0 if e.uid in KEY_GENERALS else 6.5) * w_rblk

            for f in own_on:
                if f.uid == u.uid or H.distance(dst, f.cell) != 1:
                    continue
                neg_cnt = sum(
                    1 for e in enemy_on
                    if H.distance(e.cell, f.cell) == 1 and H.distance(e.cell, dst) == 1
                )
                if neg_cnt > 0:
                    w_prot = 11.0 if (f.uid in KEY_GENERALS or H.distance(f.cell, STAR) <= 1) else 5.0
                    val += w_prot * neg_cnt * w_pin

            if dst in XIAOWAN_HILLS:
                val += 10.5 * w_star
            elif dst in WANGKE_HILLS:
                val += 8.5 * w_star
            if flipped:
                val -= (4.5 if dst in KEY_HILLS else 9.5) * w_mcare
                if u.uid in KEY_GENERALS:
                    val -= 11.0 * w_mcare
            if mcost > 0:
                fear_pen = 8.0 if (side == JP and (s.morale - mcost) in (2, 3)) else 0.0
                val -= (17.0 * mcost + fear_pen) * w_mcare

            if (u.uid in KEY_GENERALS or is_rain) and (u.face == DISRUPTED or flipped):
                adj_threat = sum(
                    1 for e in enemy_on
                    if not e.activated and not gm._fear(e)
                    and H.distance(dst, e.cell) <= (3 if (e.spec["cavalry"] and not is_rain) else 2)
                )
                val -= adj_threat * (15.0 if u.uid in KEY_GENERALS else 6.5) * w_pin

            scored.append((val, a))

    scored.sort(key=lambda t: t[0], reverse=True)
    return scored
