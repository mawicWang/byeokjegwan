"""Shared tactical primitives, static evaluation, and base Bot class for rl/bots/.

Prefixed with '_' so tools/az_league.py ignores it when scanning bot plugins.
Strictly read-only with respect to core/ and rl/bjg_spiel.py.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "core") not in sys.path:
    sys.path.insert(0, str(_ROOT / "core"))

import pyspiel  # noqa: E402
from bjg_core import Action, data as D, hex as H  # noqa: E402
from bjg_core.state import (  # noqa: E402
    JP, MING, FORMED, DISRUPTED, ONBOARD, OFFBOARD, DEAD, CLEAR, RAIN,
    PH_SETUP, PH_BOMBARD, PH_ACT, PH_COMBAT, PH_ADVANCE, PH_OVER,
)
from rl.bjg_env import action_id  # noqa: E402

SIDE_OF_PLAYER = {0: JP, 1: MING}
PLAYER_OF_SIDE = {JP: 0, MING: 1}

KEY_GENERALS = frozenset({"lirusong", "takakage", "ukita"})
KEY_HILLS = frozenset({(1, 1), (1, 2), (3, 1), (3, 2), (4, 1), (4, 2)})  # 小丸山 & 望客岘
STAR = D.STAR
STAR_ZONE7 = frozenset(H.neighbors(STAR, D.ROWS, D.COLS)) | {STAR}
STAR_WITHIN2 = frozenset(H.cells_within(STAR, 2, D.ROWS, D.COLS))

# Precomputed exact 2d6 cumulative distribution for rally
_RALLY_PROB_TBL = [
    sum(1 for a in range(1, 7) for b in range(1, 7) if a + b <= need) / 36.0
    for need in range(16)
]


def enemy_of(side: str) -> str:
    return MING if side == JP else JP


def morale_margin(side: str, morale: int) -> int:
    """How many -1 morale hits `side` can absorb before immediately losing."""
    return (morale - 1) if side == JP else (8 - morale)


def combat_win_prob(total: int, defense: int, terrain: str) -> float:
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


def rally_prob(need: int) -> float:
    if need >= 12:
        return 1.0
    if need < 2:
        return 0.0
    return _RALLY_PROB_TBL[need]


def sim_hill_cost(u, path: list[tuple[int, int]]) -> tuple[bool, int]:
    """Return (flipped_to_disrupted, morale_cost) for moving `u` along `path`."""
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


def estimate_flank(gm, attacker_uid: str, attacker_side: str, defender) -> int:
    """Exact flank bonus for `attacker_uid` attacking `defender`."""
    dcell = defender.cell
    ring = set(H.neighbors_cached(dcell, D.ROWS, D.COLS))
    def_ring_friends = [
        g.cell for g in gm.onboard(defender.side)
        if g.uid != defender.uid and g.cell in ring
    ]
    bonus = 0
    for f in gm.onboard(attacker_side):
        if f.uid == attacker_uid or f.cell not in ring:
            continue
        if not any(H.distance(f.cell, gc) == 1 for gc in def_ring_friends):
            bonus += 1
    return bonus


def _unit_material_value(u) -> float:
    """Base strategic value of a unit (beyond key-general win condition)."""
    spec = u.spec
    base = 12.0 + spec["f_atk"] * 3.5 + (spec["f_def"] - 5) * 2.2
    if spec["cavalry"]:
        base += 3.5
    if u.uid in KEY_GENERALS:
        base += 14.0
    return base


# ---------------- Configurable Static Board Evaluator ----------------

DEFAULT_EVAL_WEIGHTS = {
    "morale": 1.0,
    "star_proj": 1.0,
    "general_safety": 1.0,
    "general_hunt": 1.0,
    "material": 1.0,
    "position": 1.0,
    "flank": 1.0,
    "tempo": 1.0,
}


def eval_state(gm, pov_side: str, w: dict[str, float] | None = None) -> float:
    """Evaluate `gm` (bjg_core.Game) from `pov_side`'s perspective.

    Terminal wins/losses return +/- 10000.0.
    Non-terminal scores typically lie in [-300, +300].
    """
    s = gm.state
    if s.phase == PH_OVER:
        if s.winner == pov_side:
            return 10000.0
        if s.winner is not None:
            return -10000.0
        return 0.0

    wt = w or DEFAULT_EVAL_WEIGHTS
    w_morale = wt.get("morale", 1.0)
    w_star = wt.get("star_proj", 1.0)
    w_gsafe = wt.get("general_safety", 1.0)
    w_ghunt = wt.get("general_hunt", 1.0)
    w_mat = wt.get("material", 1.0)
    w_pos = wt.get("position", 1.0)
    w_flank = wt.get("flank", 1.0)
    w_tempo = wt.get("tempo", 1.0)

    enemy = enemy_of(pov_side)
    score = 0.0

    # 1. Morale track evaluation (JP wants high morale >=5, MING wants low morale <=4)
    # Center is 4.5. As turn approaches 8, crossing 4.5 becomes decisive.
    turn_urgency = 1.0 + 0.14 * (s.turn - 1)  # 1.0 at T1 -> 1.98 at T8
    jp_adv = s.morale - 4.5  # in [-3.5, +3.5]
    morale_val = jp_adv * 28.0 * turn_urgency

    # Non-linear boundary danger (morale=1 JP almost dead; morale=8 MING almost dead)
    if s.morale <= 1:
        morale_val -= 65.0
    elif s.morale == 2:
        morale_val -= 24.0
    elif s.morale >= 8:
        morale_val += 65.0
    elif s.morale == 7:
        morale_val += 24.0

    # Turn-8 threshold bonus (at T7/T8 being on the right side of 4.5 is huge)
    if s.turn >= 6:
        threshold_bonus = 18.0 if s.turn == 6 else (35.0 if s.turn == 7 else 65.0)
        morale_val += threshold_bonus if s.morale >= 5 else -threshold_bonus

    # JP fear penalty: morale 2 freezes Kuroda & Takakage; morale 3 freezes Ishida & Ukita
    if s.morale in (2, 3):
        feared_cnt = sum(
            1 for u in s.units.values()
            if u.side == JP and u.status != DEAD and u.spec.get("fear") == s.morale
        )
        morale_val -= feared_cnt * 10.0

    score += (morale_val if pov_side == JP else -morale_val) * w_morale

    # 2. Units & spatial collections
    own_on = []
    enemy_on = []
    ming_in_star7 = 0
    ming_in_star2 = 0
    jp_in_star7 = 0

    for u in s.units.values():
        if u.status == DEAD:
            # Dead units hurt their side
            mv = _unit_material_value(u)
            if u.side == pov_side:
                score -= mv * 1.15 * w_mat
            else:
                score += mv * 1.15 * w_mat
            continue

        if u.status == OFFBOARD:
            # Offboard reinforcements: future ones are worth slightly less than onboard
            mv = _unit_material_value(u)
            ready = u.spec["entry"] <= s.turn
            factor = 0.78 if ready else 0.55
            if u.side == pov_side:
                score += mv * factor * w_mat
            else:
                score -= mv * factor * w_mat
            continue

        # ONBOARD
        c = u.cell
        if u.side == MING:
            d_star = H.distance(c, STAR)
            if d_star <= 1:
                ming_in_star7 += 1
                ming_in_star2 += 1
            elif d_star <= 2:
                ming_in_star2 += 1
        else:
            if H.distance(c, STAR) <= 1:
                jp_in_star7 += 1

        if u.side == pov_side:
            own_on.append(u)
        else:
            enemy_on.append(u)

        # Material & state (formed vs disrupted)
        mv = _unit_material_value(u)
        if u.face == DISRUPTED:
            # Disrupted reduces value (less for Tachibana/Yangyuan whose d_def=9)
            dis_pen = 5.0 if u.spec["d_def"] >= 9 else 11.0
            mv -= dis_pen
        if gm._fear(u):
            mv -= 7.0
        if u.side == pov_side:
            score += mv * w_mat
        else:
            score -= mv * w_mat

        # Positional control: Yellow Star 7-zone & key hills
        pos_v = 0.0
        d_star = H.distance(c, STAR)
        if d_star == 0:
            pos_v += 9.5
        elif d_star == 1:
            pos_v += 7.0
        elif d_star == 2:
            pos_v += 2.5
        else:
            pos_v -= d_star * 0.8

        if c in KEY_HILLS:
            pos_v += 7.5
        elif D.is_hill(c):
            pos_v += 2.0

        # Tempo: unactivated onboard units still have action potential this turn
        if not u.activated and not gm._fear(u):
            t_v = 3.2 if u.face == FORMED else 1.8
            if u.side == pov_side:
                score += t_v * w_tempo
            else:
                score -= t_v * w_tempo

        if u.side == pov_side:
            score += pos_v * w_pos
        else:
            score -= pos_v * w_pos

    # 3. Projected end-of-turn Yellow Star morale swing (HUGE strategic factor!)
    # End of turn: ming_in_star7 > 0 -> JP morale -1; ming_in_star2 == 0 -> JP morale +1
    star_swing_jp = 0.0
    if ming_in_star7 > 0:
        # Check if JP is at morale 1 -> imminent loss if not cleared!
        star_swing_jp = -24.0 if s.morale > 1 else -75.0
        if ming_in_star7 >= 2:
            star_swing_jp -= 6.0  # harder for JP to clear multiple Ming units
    elif ming_in_star2 == 0:
        star_swing_jp = 22.0 if s.morale < 8 else 70.0
    else:
        # Neutral (distance 2), slight edge to JP holding star7
        star_swing_jp = 2.0 * jp_in_star7
    score += (star_swing_jp if pov_side == JP else -star_swing_jp) * w_star

    # 4. General safety / decapitation threat & tactical encirclement
    is_rain = (s.weather == RAIN)
    for u in own_on:
        adj_e = [e for e in enemy_on if H.distance(e.cell, u.cell) == 1]
        adj_f = [f for f in own_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1]
        retreats = 0 if is_rain else len(gm._retreat_cells(u))

        if u.uid in KEY_GENERALS:
            # Danger to own general
            danger = 0.0
            unact_near = sum(
                1 for e in enemy_on
                if not e.activated and not gm._fear(e)
                and H.distance(e.cell, u.cell) <= (3 if (e.spec["cavalry"] and not is_rain) else 2)
            )
            if u.face == DISRUPTED:
                danger += 22.0 + len(adj_e) * 18.0 + unact_near * 10.0
                if retreats == 0:
                    danger += 42.0 + len(adj_e) * 35.0
                elif retreats == 1:
                    danger += 12.0
            else:
                danger += len(adj_e) * 6.0 + unact_near * 2.5
                if retreats == 0:
                    danger += 6.0
            # Friendly escorts reduce danger
            danger = max(0.0, danger - len(adj_f) * 5.0)
            score -= danger * w_gsafe
        else:
            # Non-general disrupted & trapped in rain or blocked retreats
            if u.face == DISRUPTED and retreats == 0 and adj_e:
                score -= (10.0 + 7.0 * len(adj_e)) * w_flank

    for e in enemy_on:
        adj_own = [u for u in own_on if H.distance(u.cell, e.cell) == 1]
        adj_ef = [f for f in enemy_on if f.uid != e.uid and H.distance(f.cell, e.cell) == 1]
        retreats = 0 if is_rain else len(gm._retreat_cells(e))

        if e.uid in KEY_GENERALS:
            hunt = 0.0
            if e.face == DISRUPTED:
                hunt += 24.0 + len(adj_own) * 20.0
                if retreats == 0:
                    hunt += 45.0 + len(adj_own) * 38.0
                elif retreats == 1:
                    hunt += 14.0
            else:
                hunt += len(adj_own) * 7.0
                if retreats == 0:
                    hunt += 7.0
            hunt = max(0.0, hunt - len(adj_ef) * 4.5)
            score += hunt * w_ghunt
        else:
            # Flank encirclement bonus on regular enemies
            if len(adj_own) >= 2:
                score += (len(adj_own) - 1) * 5.5 * w_flank
            if e.face == DISRUPTED and retreats == 0 and adj_own:
                score += (10.0 + 7.0 * len(adj_own)) * w_flank

    return score


# ---------------- Fast Tactical Action Pre-Scorer ----------------

DEFAULT_ACT_WEIGHTS = {
    "aggression": 1.0,      # attack / kill / decapitation drive
    "star_control": 1.0,    # Yellow Star 7-zone & hill focus
    "pinning": 1.0,         # flank-negation & general protection
    "retreat_block": 1.0,   # blocking disrupted enemy retreat hexes
    "morale_care": 1.0,     # avoiding hill morale cost / fear threshold
}


def score_actions_fast(
    gm,
    side: str,
    legal: list[Action],
    aw: dict[str, float] | None = None,
) -> list[tuple[float, Action]]:
    """Fast heuristic score for every legal Action (used for pruning & priors)."""
    s = gm.state
    enemy_side = enemy_of(side)
    wt = aw or DEFAULT_ACT_WEIGHTS
    w_agg = wt.get("aggression", 1.0)
    w_star = wt.get("star_control", 1.0)
    w_pin = wt.get("pinning", 1.0)
    w_rblk = wt.get("retreat_block", 1.0)
    w_mcare = wt.get("morale_care", 1.0)

    if s.phase == PH_SETUP:
        out = []
        for a in legal:
            # (1,1) is closer to bridge & Kuroda; (1,2) is closer to Star center
            sc = 10.0 if a.cell == (1, 1) else 9.0
            out.append((sc, a))
        out.sort(key=lambda t: t[0], reverse=True)
        return out

    if s.phase == PH_BOMBARD:
        out = []
        for a in legal:
            if a.kind == "bombard":
                t = s.units[a.target]
                val = (38.0 if t.uid in KEY_GENERALS else 16.0) * w_agg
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
                val = 26.0 * w_mcare
                if is_key and margin >= 2:
                    adj_e = sum(1 for e in enemy_on if H.distance(e.cell, d.cell) == 1 and not e.activated)
                    val -= adj_e * 7.5
                if H.distance(d.cell, STAR) <= 1:
                    val += 5.0 * w_star
                out.append((val, a))
            elif a.choice == "retreat":
                cost = 2 if D.is_hill(a.cell) else 1
                if cost > margin:
                    out.append((-900.0, a))
                else:
                    val = 18.0 - cost * 7.5 * w_mcare
                    if d.face == DISRUPTED:
                        val += 45.0 if is_key else 16.0
                    if H.distance(a.cell, STAR) <= 1:
                        val += 6.0 * w_star
                    if a.cell in KEY_HILLS:
                        val += 3.0 * w_star
                    if margin - cost == 0:
                        val -= 14.0 * w_mcare
                    if d.side == JP and (s.morale - cost) in (2, 3):
                        val -= 7.0 * w_mcare
                    out.append((val, a))
            elif a.choice == "eliminate":
                if is_key:
                    out.append((-999.0, a))
                else:
                    val = (7.0 if margin <= 1 else -10.0) * w_mcare
                    out.append((val, a))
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
                val = 7.0
                if H.distance(target_cell, STAR) <= 1:
                    val += 15.0 * w_star
                if target_cell in KEY_HILLS:
                    val += 9.0 * w_star
                if flipped:
                    val -= (16.0 if u.uid in KEY_GENERALS else 6.0) * w_mcare
                if mcost > 0:
                    val -= 15.0 * mcost * w_mcare
                if u.uid in KEY_GENERALS and (u.face == DISRUPTED or flipped):
                    adj_e = sum(1 for e in enemy_on if H.distance(e.cell, target_cell) == 1)
                    val -= adj_e * 14.0 * w_pin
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

    # Precompute enemy retreat counts once
    enemy_retreats = {
        e.uid: (0 if is_rain else len(gm._retreat_cells(e)))
        for e in enemy_on
    }

    scored: list[tuple[float, Action]] = []
    for a in legal:
        if a.kind == "wait":
            u = s.units[a.unit]
            base = -0.5 if u.status == ONBOARD else -5.0
            scored.append((base, a))
            continue

        u = s.units[a.unit]

        if a.kind == "rally":
            friends = sum(1 for f in own_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1)
            p_ok = rally_prob(u.df + friends)
            base_r = 32.0 if u.uid in KEY_GENERALS else 15.0
            if u.cell in KEY_HILLS or H.distance(u.cell, STAR) <= 1:
                base_r += 5.0 * w_star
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
                t_val = (165.0 if no_retreat else 105.0) * w_agg
            elif t.uid in KEY_GENERALS:
                t_val = 48.0 * w_agg
            elif t.face == DISRUPTED:
                t_val = (56.0 if no_retreat else 36.0) * w_agg
            else:
                t_val = 24.0 * w_agg

            if H.distance(t.cell, STAR) <= 1:
                t_val += 14.0 * w_star
            if t.cell in KEY_HILLS:
                t_val += 6.0 * w_star

            val = p_win * t_val - (1.0 - p_win) * 4.5
            if p_win < 0.28 and not (t.uid in KEY_GENERALS and t.face == DISRUPTED):
                val -= 11.0
            if flipped:
                val -= (16.0 if u.uid in KEY_GENERALS else 6.0) * w_mcare
            if mcost > 0:
                fear_pen = 7.0 if (side == JP and (s.morale - mcost) in (2, 3)) else 0.0
                val -= (17.0 * mcost + fear_pen) * w_mcare
            if u.status == OFFBOARD:
                val += 9.0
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
                val += 16.0 + 3.2 * (d0 - d1)
            else:
                d0 = H.distance(u.cell, STAR)
                d1 = H.distance(dst, STAR)
                val += 2.8 * (d0 - d1) * w_star

            # Yellow Star 7-hex contest
            in_star7_after = H.distance(dst, STAR) <= 1
            in_star7_before = (u.cell is not None and H.distance(u.cell, STAR) <= 1)
            if side == MING:
                if in_star7_after and not in_star7_before:
                    val += (22.0 if own_in_star7 == 0 else (9.0 if own_in_star7 == 1 else 2.5)) * w_star
                elif in_star7_before and not in_star7_after and own_in_star7 <= 1:
                    val -= 22.0 * w_star
            else:
                if in_star7_after and not in_star7_before:
                    val += 11.0 * w_star
                for e in enemy_in_star7:
                    if H.distance(dst, e.cell) == 1:
                        val += 8.0 * w_star

            # Flank setup & retreat blocking
            for e in enemy_on:
                if H.distance(dst, e.cell) == 1:
                    has_friend_adj = any(
                        f.uid != u.uid and H.distance(f.cell, e.cell) == 1
                        for f in own_on
                    )
                    if has_friend_adj:
                        val += (15.0 if e.uid in KEY_GENERALS else 7.0) * w_agg
                    if e.face == DISRUPTED and H.neighbor_dir(e.cell, dst) in H.RETREAT_DIRS[enemy_side]:
                        val += (16.0 if e.uid in KEY_GENERALS else 6.0) * w_rblk

            # Flank pinning / negation
            for f in own_on:
                if f.uid == u.uid or H.distance(dst, f.cell) != 1:
                    continue
                neg_cnt = sum(
                    1 for e in enemy_on
                    if H.distance(e.cell, f.cell) == 1 and H.distance(e.cell, dst) == 1
                )
                if neg_cnt > 0:
                    w_prot = 10.0 if (f.uid in KEY_GENERALS or H.distance(f.cell, STAR) <= 1) else 4.5
                    val += w_prot * neg_cnt * w_pin

            # Key hills
            if dst in KEY_HILLS:
                val += 8.0 * w_star
            if flipped:
                val -= (4.5 if dst in KEY_HILLS else 9.5) * w_mcare
                if u.uid in KEY_GENERALS:
                    val -= 10.0 * w_mcare
            if mcost > 0:
                fear_pen = 7.0 if (side == JP and (s.morale - mcost) in (2, 3)) else 0.0
                val -= (16.0 * mcost + fear_pen) * w_mcare

            # General / rain disrupted safety
            if (u.uid in KEY_GENERALS or is_rain) and (u.face == DISRUPTED or flipped):
                adj_threat = sum(
                    1 for e in enemy_on
                    if not e.activated and not gm._fear(e)
                    and H.distance(dst, e.cell) <= (3 if (e.spec["cavalry"] and not is_rain) else 2)
                )
                val -= adj_threat * (14.0 if u.uid in KEY_GENERALS else 6.0) * w_pin

            scored.append((val, a))

    scored.sort(key=lambda t: t[0], reverse=True)
    return scored


def select_diverse_candidates(
    scored: list[tuple[float, Action]],
    k: int,
    max_per_unit: int = 3,
) -> list[tuple[float, Action]]:
    """Keep top-K scored actions while preserving unit/kind diversity."""
    if len(scored) <= k:
        return scored
    chosen: list[tuple[float, Action]] = []
    unit_cnt: dict[str | None, int] = {}
    deferred: list[tuple[float, Action]] = []
    for item in scored:
        a = item[1]
        u = a.unit
        c = unit_cnt.get(u, 0)
        # Always allow top attacks/rallies; cap pure moves per unit
        if a.kind == "move" and c >= max_per_unit:
            deferred.append(item)
            continue
        chosen.append(item)
        unit_cnt[u] = c + 1
        if len(chosen) >= k:
            break
    if len(chosen) < k:
        for item in deferred:
            chosen.append(item)
            if len(chosen) >= k:
                break
    return chosen


def resolve_micro_and_chance(
    state,
    pov_player: int,
    eval_fn,
    max_micro: int = 6,
) -> float:
    """Resolve chance nodes and micro-phases (combat/advance/bombard) exactly.

    Stops and calls `eval_fn(state)` once reaching PH_ACT, PH_SETUP, terminal,
    or exceeding `max_micro` micro-steps.
    """
    if state.is_terminal():
        r = state.returns()[pov_player]
        return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)

    if state.is_chance_node():
        val = 0.0
        for outcome, prob in state.chance_outcomes():
            nxt = state.clone()
            nxt.apply_action(outcome)
            val += prob * resolve_micro_and_chance(nxt, pov_player, eval_fn, max_micro)
        return val

    ph = state.engine.state.phase
    if ph in (PH_ACT, PH_SETUP) or max_micro <= 0:
        return eval_fn(state)

    # Micro-phase (combat defender choice, advance queue, bombard):
    # Evaluate all legal choices (typically 1-4) with exact minimax!
    cur = state.current_player()
    legal = state.legal_action_objects()
    if len(legal) == 1:
        nxt = state.clone()
        nxt.apply_action(action_id(legal[0]))
        return resolve_micro_and_chance(nxt, pov_player, eval_fn, max_micro - 1)

    maximizing = (cur == pov_player)
    best = -1e9 if maximizing else 1e9
    for a in legal:
        nxt = state.clone()
        nxt.apply_action(action_id(a))
        v = resolve_micro_and_chance(nxt, pov_player, eval_fn, max_micro - 1)
        if maximizing:
            if v > best:
                best = v
        else:
            if v < best:
                best = v
    return best


class BaseBjgBot(pyspiel.Bot):
    """Minimal pyspiel.Bot wrapper for rl/bots plugins."""

    def __init__(self, player_id: int, seed: int = 0):
        pyspiel.Bot.__init__(self)
        self._player_id = int(player_id)
        self._side = SIDE_OF_PLAYER[self._player_id]
        self._rng = random.Random(int(seed))

    def player_id(self) -> int:
        return self._player_id

    def restart_at(self, state) -> None:
        pass

    def choose_action(self, state) -> Action:
        raise NotImplementedError

    def step(self, state) -> int:
        legal = state.legal_action_objects()
        if not legal:
            return pyspiel.INVALID_ACTION
        if len(legal) == 1:
            return action_id(legal[0])
        a = self.choose_action(state)
        return action_id(a)
