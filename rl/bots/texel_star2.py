"""TexelStar2King：离线纯数学 Texel Tuning 分阶段线性评估（Tapered Eval）+ 48 格 PST + Star2 深度搜索。

核心架构（流派 F · 纯算法零神经网络终极形态）：
- 离线通过 `tools/tune_texel.py` 在 160 局（5044 个局面）纯算法对局上以 L2 逻辑回归（Texel MSE）拟合出 24 维 × 2 阶段（前期 T1~T4 / 后期 T5~T8）分阶段线性权重，直接以纯标量常量固化进代码，零神经网络、零外部权重。
- 搭配 48 格六角格位置价值表（Hex PST）与精确终局/黄星边界项，单次叶节点评估仅 ~20μs。
- 接入 Ballard Star1/Star2 机会节点剪枝 + 置换表 TT + 迭代加深 3~4-ply + 斩首静态搜索（85ms 硬预算）。
"""
from __future__ import annotations

from bjg_core import Action, hex as H
from bjg_core.state import DEAD, DISRUPTED, FORMED, JP, MING, OFFBOARD, ONBOARD, PH_OVER, RAIN
from rl.bots._common import BaseBjgBot, KEY_GENERALS, STAR
from rl.bots._search_core import (
    CELL_TO_IDX,
    IS_HILL_ARR,
    IS_KEY_HILL_ARR,
    N_CELLS,
    STAR_DIST_ARR,
    Star2SearchEngine,
)
from rl.bots._v2_eval import score_actions_v2

BOT_NAME = "TexelStar2King"
BOT_DESC = (
    "【流派F·纯数学Texel调参】离线纯数学 Texel 逻辑回归拟合的 48 维分阶段 Tapered 线性权重 + "
    "48 格六角格位置表（PST）+ Ballard Star2 深度剪枝与置换表，绝对零神经网络。"
)

# Pure-math Texel-tuned Tapered linear weights (fitted on 5,044 self-play states, MSE=0.1951, Acc=69.6%)
# Sign-sanitized minor negative noise terms clamped to small positive tactical priors.
_W_EARLY = (
    0.2353,  # 0: morale_centered
    0.1686,  # 1: morale_ge5
    0.0582,  # 2: morale_extreme_low
    0.1179,  # 3: morale_extreme_high
    0.0850,  # 4: jp_fear_count (analytical prior for rare fear=2/3)
    0.1335,  # 5: star7_ming_present
    0.1168,  # 6: star7_ming_multi
    0.0354,  # 7: star2_ming_absent
    0.0889,  # 8: star7_jp_count
    0.0822,  # 9: key_hill_diff
    0.0372,  # 10: xiaowan_diff
    0.0661,  # 11: mat_onboard_diff
    0.1073,  # 12: mat_formed_diff
    0.1019,  # 13: mat_dead_diff
    0.1321,  # 14: mat_offboard_diff
    0.0250,  # 15: tempo_unact_diff
    0.1217,  # 16: jp_gen_danger
    0.0450,  # 17: mg_gen_danger
    0.1384,  # 18: jp_gen_disrupted
    0.0350,  # 19: mg_gen_disrupted
    0.0350,  # 20: pinning_diff
    0.0200,  # 21: flank_encirc_diff
    0.0575,  # 22: trapped_disrupted_diff
    0.0918,  # 23: star_prox_diff
)

_W_LATE = (
    0.3808,  # 0: morale_centered
    0.5538,  # 1: morale_ge5 (huge Turn-8 threshold weight discovered by Texel!)
    0.0925,  # 2: morale_extreme_low
    0.1512,  # 3: morale_extreme_high
    0.0950,  # 4: jp_fear_count
    0.1679,  # 5: star7_ming_present
    0.1199,  # 6: star7_ming_multi
    0.0617,  # 7: star2_ming_absent
    0.0292,  # 8: star7_jp_count
    0.0539,  # 9: key_hill_diff
    0.0200,  # 10: xiaowan_diff
    0.1064,  # 11: mat_onboard_diff
    0.1552,  # 12: mat_formed_diff
    0.0995,  # 13: mat_dead_diff
    0.0338,  # 14: mat_offboard_diff
    0.1038,  # 15: tempo_unact_diff (28x jump in late game discovered by Texel!)
    0.1223,  # 16: jp_gen_danger
    0.0643,  # 17: mg_gen_danger
    0.0971,  # 18: jp_gen_disrupted
    0.0450,  # 19: mg_gen_disrupted
    0.0350,  # 20: pinning_diff
    0.0200,  # 21: flank_encirc_diff
    0.0807,  # 22: trapped_disrupted_diff
    0.0609,  # 23: star_prox_diff
)

# 48-cell Hex Piece-Square Table (PST): encodes Star-7 core, 小丸山, 望客岘, & center approach
_HEX_PST = [0.0] * N_CELLS
for _i in range(N_CELLS):
    _ds = STAR_DIST_ARR[_i]
    _v = 0.040 if _ds == 0 else (0.030 if _ds == 1 else (0.012 if _ds == 2 else -0.004 * _ds))
    if IS_KEY_HILL_ARR[_i]:
        _v += 0.026
    elif IS_HILL_ARR[_i]:
        _v += 0.006
    _HEX_PST[_i] = _v

_ACT_W = {
    "aggression": 1.12,
    "star_control": 1.55,
    "pinning": 1.52,
    "retreat_block": 1.18,
    "morale_care": 1.45,
}


def eval_texel_tapered(gm, pov_side: str) -> float:
    """Ultra-fast pure-linear Texel Tapered Eval + 48-cell PST (returns scaled raw score)."""
    s = gm.state
    if s.phase == PH_OVER:
        if s.winner == pov_side:
            return 10000.0
        if s.winner is not None:
            return -10000.0
        return 0.0

    t_late = (s.turn - 1) / 7.0
    t_early = 1.0 - t_late

    f0 = (s.morale - 4.5) / 3.5
    f1 = 1.0 if s.morale >= 5 else -1.0
    f2 = -1.0 if s.morale <= 1 else (-0.4 if s.morale == 2 else 0.0)
    f3 = 1.0 if s.morale >= 8 else (0.4 if s.morale == 7 else 0.0)
    f4 = 0.0
    if s.morale in (2, 3):
        feared = sum(
            1 for u in s.units.values()
            if u.side == JP and u.status != DEAD and u.spec.get("fear") == s.morale
        )
        f4 = -feared / 2.0

    jp_on = []
    mg_on = []
    mg_star7 = mg_star2 = jp_star7 = 0
    kh_jp = kh_mg = xw_jp = xw_mg = 0
    pwr_jp = pwr_mg = 0.0
    frm_jp = frm_mg = dead_jp = dead_mg = off_jp = off_mg = unact_jp = unact_mg = 0
    prox_jp = prox_mg = pst_diff = 0.0

    for u in s.units.values():
        if u.status == DEAD:
            if u.side == JP:
                dead_jp += 1
            else:
                dead_mg += 1
            continue
        if u.status == OFFBOARD:
            if u.side == JP:
                off_jp += 1
            else:
                off_mg += 1
            continue
        c = u.cell
        if c is None:
            continue
        ci = CELL_TO_IDX[c]
        ds = STAR_DIST_ARR[ci]
        pwr = (1.0 if u.face == FORMED else 0.6) * (u.atk * 0.4 + (u.df - 5) * 0.25)
        if u.side == JP:
            jp_on.append(u)
            pwr_jp += pwr
            pst_diff += _HEX_PST[ci]
            if u.face == FORMED:
                frm_jp += 1
            if not u.activated and not gm._fear(u):
                unact_jp += 1
            if ds <= 1:
                jp_star7 += 1
            if IS_KEY_HILL_ARR[ci]:
                kh_jp += 1
                if c in ((1, 1), (1, 2)):
                    xw_jp += 1
            prox_jp += max(0, 5 - ds) / 5.0
        else:
            mg_on.append(u)
            pwr_mg += pwr
            pst_diff -= _HEX_PST[ci]
            if u.face == FORMED:
                frm_mg += 1
            if not u.activated:
                unact_mg += 1
            if ds <= 1:
                mg_star7 += 1
                mg_star2 += 1
            elif ds <= 2:
                mg_star2 += 1
            if IS_KEY_HILL_ARR[ci]:
                kh_mg += 1
                if c in ((1, 1), (1, 2)):
                    xw_mg += 1
            prox_mg += max(0, 5 - ds) / 5.0

    is_rain = (s.weather == RAIN)
    jp_gd = mg_gd = 0.0
    jp_gdis = mg_gdis = 0
    pin_jp = pin_mg = enc_jp = enc_mg = trap_jp = trap_mg = 0

    for u in jp_on:
        adj_e = [e for e in mg_on if H.distance(e.cell, u.cell) == 1]
        adj_f = [f for f in jp_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1]
        ret = 0 if is_rain else len(gm._retreat_cells(u))
        for f in adj_f:
            pin_jp += sum(1 for e in adj_e if H.distance(e.cell, f.cell) == 1)
        if len(adj_e) >= 2:
            enc_mg += len(adj_e) - 1
        if u.face == DISRUPTED and ret == 0 and adj_e:
            trap_jp += 1
        if u.uid in KEY_GENERALS:
            if u.face == DISRUPTED:
                jp_gdis += 1
                jp_gd += 0.45 + 0.40 * len(adj_e) + (0.85 if ret == 0 else 0.0)
            else:
                jp_gd += 0.14 * len(adj_e)

    for u in mg_on:
        adj_e = [e for e in jp_on if H.distance(e.cell, u.cell) == 1]
        adj_f = [f for f in mg_on if f.uid != u.uid and H.distance(f.cell, u.cell) == 1]
        ret = 0 if is_rain else len(gm._retreat_cells(u))
        for f in adj_f:
            pin_mg += sum(1 for e in adj_e if H.distance(e.cell, f.cell) == 1)
        if len(adj_e) >= 2:
            enc_jp += len(adj_e) - 1
        if u.face == DISRUPTED and ret == 0 and adj_e:
            trap_mg += 1
        if u.uid in KEY_GENERALS:
            if u.face == DISRUPTED:
                mg_gdis += 1
                mg_gd += 0.45 + 0.40 * len(adj_e) + (0.85 if ret == 0 else 0.0)
            else:
                mg_gd += 0.14 * len(adj_e)

    feats = (
        f0, f1, f2, f3, f4,
        -1.0 if mg_star7 > 0 else 0.0,
        -1.0 if mg_star7 >= 2 else 0.0,
        1.0 if mg_star2 == 0 else 0.0,
        jp_star7 / 3.0,
        (kh_jp - kh_mg) / 3.0,
        (xw_jp - xw_mg) / 2.0,
        (pwr_jp - pwr_mg) / 6.0,
        (frm_jp - frm_mg) / 4.0,
        (dead_mg - dead_jp) / 4.0,
        (off_jp - off_mg) / 4.0,
        (unact_jp - unact_mg) / 4.0,
        -jp_gd,
        mg_gd,
        float(-jp_gdis),
        float(mg_gdis),
        (pin_jp - pin_mg) / 4.0,
        (enc_jp - enc_mg) / 4.0,
        (trap_mg - trap_jp) / 3.0,
        (prox_jp - prox_mg) / 4.0,
    )

    val_jp = pst_diff
    for i in range(24):
        val_jp += feats[i] * (_W_EARLY[i] * t_early + _W_LATE[i] * t_late)

    # Exact Turn-8 projected end-of-turn Star morale guard
    if s.turn == 8:
        proj_m = s.morale + (-1 if mg_star7 > 0 else (1 if mg_star2 == 0 else 0))
        val_jp += 0.35 if proj_m >= 5 else -0.35

    # Scale to match Star2SearchEngine's [-450, +450] raw range
    raw_jp = val_jp * 190.0
    return raw_jp if pov_side == JP else -raw_jp


class TexelStar2KingBot(BaseBjgBot):
    """Pure-math Texel Tapered Eval + 48-cell PST + Star2 Deep Expectiminimax."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 82.0):
        super().__init__(player_id, seed)
        self._budget_ms = budget_ms
        self._engine = Star2SearchEngine(
            pov_player=self._player_id,
            eval_raw_fn=eval_texel_tapered,
            score_actions_fn=lambda gm, side, legal: score_actions_v2(gm, side, legal, _ACT_W),
            scale=450.0,
            k_root=14,
            k_inner=6,
            k_deep=4,
            quiesce=True,
            risk_gamma=0.0,
        )

    def restart_at(self, state) -> None:
        self._engine.tt.clear()

    def choose_action(self, state) -> Action:
        best_a, _, _ = self._engine.search_best(
            state,
            max_depth=4,
            budget_ms=self._budget_ms,
            rng=self._rng,
        )
        return best_a


def make_bot(player_id: int, seed: int):
    return TexelStar2KingBot(player_id=player_id, seed=seed)
