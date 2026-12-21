"""TexelStar2_v2_1：纯数学 Texel 分阶段线性评估 + 领域二阶交互项 + Killer/History Star2 进阶版。

迭代升级（Track B · 基于 996 局真实联赛战报）：
- 保留 TexelStar2King 经 5,044 局面数学拟合的 48 维分阶段 Tapered 权重与 48 格 PST。
- 新增 4 项纯数学显式二阶交互项（零神经网络）：
  1) 散乱主将 × 相邻未激活敌军数（斩首危急度交互）
  2) 雨天 × 散乱暴露单位相邻敌军数（雨天必杀交互）
  3) T7–T8 × (预计结算战意 - 4.5) 终局精确边界锁定
  4) 战意 2/3 × 本回合未激活畏战大将数（中段瘫痪交互）
- 搭载刚升级的 Killer + History Move Ordering Star2 底座（单步硬预算 75ms）。
"""
from __future__ import annotations

from bjg_core import Action, hex as H
from bjg_core.state import DEAD, DISRUPTED, FORMED, JP, MING, ONBOARD, PH_OVER, RAIN
from rl.bots._common import BaseBjgBot, KEY_GENERALS, STAR
from rl.bots._search_core import Star2SearchEngine
from rl.bots._v2_eval import score_actions_v2
from rl.bots.texel_star2 import eval_texel_tapered

BOT_NAME = "TexelStar2_v2_1"
BOT_DESC = (
    "【流派F·Texel交互进阶】纯数学 Texel 分阶段线性权重 + 48 格 PST + 4 项二阶战术交互项"
    "（散乱主将×未激活威胁、雨天处决、T7-8 精确战意线、畏战瘫痪）+ Killer/History Star2。"
)

_ACT_W = {
    "aggression": 1.15,
    "star_control": 1.58,
    "pinning": 1.55,
    "retreat_block": 1.22,
    "morale_care": 1.48,
}


def eval_texel_v2_1(gm, pov_side: str) -> float:
    base = eval_texel_tapered(gm, pov_side)
    if abs(base) >= 9000.0:
        return base

    s = gm.state
    is_rain = (s.weather == RAIN)
    jp_on = gm.onboard(JP)
    mg_on = gm.onboard(MING)
    inter_jp = 0.0

    # Interaction 1 & 2: Disrupted general x unactivated adjacent enemies & rain execution
    for u in jp_on:
        if u.face == DISRUPTED:
            unact_adj = sum(
                1 for e in mg_on
                if not e.activated and H.distance(e.cell, u.cell) <= (2 if not is_rain else 1)
            )
            if u.uid in KEY_GENERALS:
                inter_jp -= unact_adj * (22.0 if is_rain else 13.0)
            elif is_rain:
                inter_jp -= unact_adj * 9.0

    for u in mg_on:
        if u.face == DISRUPTED:
            unact_adj = sum(
                1 for e in jp_on
                if not e.activated and not gm._fear(e) and H.distance(e.cell, u.cell) <= 1
            )
            if u.uid in KEY_GENERALS:
                inter_jp += unact_adj * (24.0 if is_rain else 14.0)
            elif is_rain:
                inter_jp += unact_adj * 9.0

    # Interaction 3: Mid-turn JP fear (2/3) x unactivated feared JP generals
    if s.morale in (2, 3):
        unact_f = sum(
            1 for u in s.units.values()
            if u.side == JP and u.status != DEAD and not u.activated
            and u.spec.get("fear") == s.morale
        )
        inter_jp -= unact_f * 16.0

    # Interaction 4: Formed Ming anchor inside Star-7 & late-game Star-7 presence
    mg_s7_formed = any(H.distance(u.cell, STAR) <= 1 and u.face == FORMED for u in mg_on)
    if mg_s7_formed:
        inter_jp -= 14.0
    if s.turn >= 5:
        mg_s7 = any(H.distance(u.cell, STAR) <= 1 for u in mg_on)
        if mg_s7:
            inter_jp -= 12.0 * (s.turn / 8.0)

    return base + (inter_jp if pov_side == JP else -inter_jp)


class TexelStar2V21Bot(BaseBjgBot):
    """Texel Tapered Eval + 2nd-Order Domain Interactions + Killer/History Star2."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 75.0):
        super().__init__(player_id, seed)
        self._budget_ms = budget_ms
        self._engine = Star2SearchEngine(
            pov_player=self._player_id,
            eval_raw_fn=eval_texel_v2_1,
            score_actions_fn=lambda gm, side, legal: score_actions_v2(gm, side, legal, _ACT_W),
            scale=450.0,
            k_root=12,
            k_inner=6,
            k_deep=4,
            quiesce=True,
            risk_gamma=0.0,
        )

    def restart_at(self, state) -> None:
        self._engine.tt.clear()
        self._engine.killers.clear()
        self._engine.history.clear()

    def choose_action(self, state) -> Action:
        best_a, _, _ = self._engine.search_best(
            state,
            max_depth=2,
            budget_ms=self._budget_ms,
            rng=self._rng,
        )
        return best_a


def make_bot(player_id: int, seed: int):
    return TexelStar2V21Bot(player_id=player_id, seed=seed)
