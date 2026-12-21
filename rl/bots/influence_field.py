"""InfluenceFieldAI：6 层模块化六角格空间影响力图 + 断退路/侧翼势场兵棋专家。

核心架构（流派 C · 商业兵棋空间推理，零神经网络）：
- 基于预计算 48 格全对距离与邻接矩阵，每步 <0.2ms 构建 6 张六角格空间势场：
  1) 己方兵力投射场  2) 敌方兵力投射场  3) 未激活敌军威胁杀伤场
  4) 黄星 7 格与双高地引力场  5) 侧翼协同与反牵制势场  6) 散乱主将断退路封锁场
- 将全图空间势场积分与精准战意/黄星投影融合，配合 1-ply 精确期望 + Top-4 轻量 2-ply 校验，走位极佳且耗时极低（单步均耗 ~25-40ms）。
"""
from __future__ import annotations

from bjg_core import Action
from bjg_core.state import DISRUPTED, FORMED, ONBOARD, RAIN
from rl.bots._common import BaseBjgBot, KEY_GENERALS, enemy_of
from rl.bots._search_core import (
    ALL_CELLS,
    CELL_TO_IDX,
    DIST_MAT,
    IS_HILL_ARR,
    IS_KEY_HILL_ARR,
    IS_STAR7_ARR,
    N_CELLS,
    NEIGHBORS_IDX,
    RETREAT_IDX,
    STAR_DIST_ARR,
    Star2SearchEngine,
)
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "InfluenceFieldAI"
BOT_DESC = (
    "【流派C·空间影响力图】6 层模块化六角格势场（兵力投射/未激活威胁/黄星高地引力/"
    "侧翼协同/断退路封锁），极速全局空间态势感知 + 2-ply 精确校验，零神经网络。"
)

# Precomputed static Objective Gravity Field (48 cells)
_OBJ_FIELD = [0.0] * N_CELLS
for _i in range(N_CELLS):
    _sd = STAR_DIST_ARR[_i]
    _v = 1.0 if _sd == 0 else (0.78 if _sd == 1 else (0.30 if _sd == 2 else 0.0))
    if IS_KEY_HILL_ARR[_i]:
        _v += 0.65
    elif IS_HILL_ARR[_i]:
        _v += 0.15
    _OBJ_FIELD[_i] = _v

_BASE_W = {
    "morale": 1.45,
    "star_proj": 1.70,
    "general_safety": 1.55,
    "general_hunt": 1.25,
    "material": 1.05,
    "position": 1.05,   # reduced because Influence Fields evaluate spatial geometry directly
    "pinning": 1.15,
    "flank": 1.05,
    "tempo": 1.05,
}

_ACT_W = {
    "aggression": 1.10,
    "star_control": 1.45,
    "pinning": 1.55,
    "retreat_block": 1.45,
    "morale_care": 1.35,
}


def compute_influence_bonus(gm, pov_side: str) -> float:
    """Compute 6-layer 48-cell hex influence map spatial advantage in <0.2ms."""
    s = gm.state
    enemy = enemy_of(pov_side)
    is_rain = (s.weather == RAIN)

    own_pres = [0.0] * N_CELLS
    enemy_pres = [0.0] * N_CELLS
    threat_unact = [0.0] * N_CELLS
    cutoff_field = [0.0] * N_CELLS

    own_units = []
    enemy_units = []
    occ = [0] * N_CELLS  # 1=own, -1=enemy

    for u in s.units.values():
        if u.status != ONBOARD or u.cell is None:
            continue
        ci = CELL_TO_IDX[u.cell]
        if u.side == pov_side:
            own_units.append((u, ci))
            occ[ci] = 1
            pwr = (1.0 if u.face == FORMED else 0.58) * (0.6 + 0.25 * u.atk)
            own_pres[ci] += pwr
            for nb in NEIGHBORS_IDX[ci]:
                own_pres[nb] += pwr * 0.55
        else:
            enemy_units.append((u, ci))
            occ[ci] = -1
            pwr = (1.0 if u.face == FORMED else 0.58) * (0.6 + 0.25 * u.atk)
            enemy_pres[ci] += pwr
            for nb in NEIGHBORS_IDX[ci]:
                enemy_pres[nb] += pwr * 0.55

            # Layer 3: Unactivated enemy threat field
            if not u.activated and not gm._fear(u):
                rad = 3 if (u.spec["cavalry"] and not is_rain) else 2
                drow = DIST_MAT[ci]
                t_w = pwr * (1.25 if u.spec["cavalry"] else 1.0)
                for j in range(N_CELLS):
                    dj = drow[j]
                    if 0 < dj <= rad:
                        threat_unact[j] += t_w / dj

            # Layer 6: Encirclement / Retreat-Cutoff field around enemy units
            if not is_rain:
                c_w = 2.6 if (u.uid in KEY_GENERALS and u.face == DISRUPTED) else (
                    1.1 if (u.uid in KEY_GENERALS or u.face == DISRUPTED) else 0.35
                )
                for r_idx in RETREAT_IDX[enemy][ci]:
                    cutoff_field[r_idx] += c_w

    spatial = 0.0

    # Integrate Layers 1, 2, 4: Objective-weighted spatial dominance (Star7 & Key Hills)
    for i in range(N_CELLS):
        obj = _OBJ_FIELD[i]
        if obj > 0.0:
            diff = own_pres[i] - enemy_pres[i]
            # Smooth saturation so stacking 4 units on one hex has diminishing returns
            if diff > 2.5:
                diff = 2.5
            elif diff < -2.5:
                diff = -2.5
            spatial += obj * diff * 2.2

    # Integrate Layers 3, 5, 6 at occupied own unit positions
    for u, ci in own_units:
        # Reward occupying enemy retreat cutoff hexes!
        if cutoff_field[ci] > 0.0:
            spatial += cutoff_field[ci] * 6.5

        # Penalize standing in heavy unactivated enemy threat when disrupted or key general
        th = threat_unact[ci]
        if th > 0.0:
            if u.uid in KEY_GENERALS:
                spatial -= th * (10.5 if u.face == DISRUPTED else 3.2)
            elif u.face == DISRUPTED:
                spatial -= th * (4.5 if is_rain else 2.2)

        # Layer 5: Frontline flank synergy & pinning density
        adj_e = 0
        adj_f = 0
        for nb in NEIGHBORS_IDX[ci]:
            if occ[nb] == -1:
                adj_e += 1
            elif occ[nb] == 1:
                adj_f += 1
        if adj_e > 0 and adj_f > 0:
            spatial += min(adj_e, 2) * min(adj_f, 2) * 2.4

    return spatial


def eval_influence(gm, pov_side: str) -> float:
    base = eval_state_v2(gm, pov_side, _BASE_W)
    if abs(base) >= 9000.0:
        return base
    return base + compute_influence_bonus(gm, pov_side)


class InfluenceFieldAIBot(BaseBjgBot):
    """6-layer Modular Hex Influence Map AI with 2-ply exact verification."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 52.0):
        super().__init__(player_id, seed)
        self._budget_ms = budget_ms
        self._engine = Star2SearchEngine(
            pov_player=self._player_id,
            eval_raw_fn=eval_influence,
            score_actions_fn=lambda gm, side, legal: score_actions_v2(gm, side, legal, _ACT_W),
            scale=450.0,
            k_root=11,
            k_inner=5,
            k_deep=4,
            quiesce=True,
            risk_gamma=0.0,
        )

    def restart_at(self, state) -> None:
        self._engine.tt.clear()

    def choose_action(self, state) -> Action:
        best_a, _, _ = self._engine.search_best(
            state,
            max_depth=2,
            budget_ms=self._budget_ms,
            rng=self._rng,
        )
        return best_a


def make_bot(player_id: int, seed: int):
    return InfluenceFieldAIBot(player_id=player_id, seed=seed)
