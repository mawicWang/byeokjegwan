"""TempoFearMaster：战意 4↔5 先手线操控 + 日军 2/3 畏战精准锁死 + 激活节奏大师。

核心架构（流派 E · 《碧蹄馆》规则机制特化引擎，零神经网络）：
- 显式预测回合末黄星结算后的【下回合战意值】，精准计算下回合 4↔5 先手归属（≤4 日军先手，≥5 明军先手）与下回合日军畏战瘫痪单位数。
- 明军主动在回合中段把日军战意“卡”在 2（立即锁死未激活的黑田+隆景）或 3（锁死石田+宇喜多）；日军则把 2/3 视为雷区并主动规避。
- 引入激活序节奏评估（Activation Tempo）：评估未激活主力数差与合理待命（wait-stalling）迫使对手先暴露主力走位。
- 搭载 Star2 置换表与 2~3-ply 精确期望搜索底座（单步硬预算 70ms）。
"""
from __future__ import annotations

from bjg_core import Action, hex as H
from bjg_core.state import DEAD, JP, MING, ONBOARD
from rl.bots._common import BaseBjgBot, STAR
from rl.bots._search_core import Star2SearchEngine
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "TempoFearMaster"
BOT_DESC = (
    "【流派E·规则机制大师】精准操控 4↔5 先手翻转线、日军 2/3 畏战锁死陷阱与激活序节奏"
    "（Wait-Stalling），结合 Star2 深度期望搜索，专打不懂机制细节的通用 AI。"
)

_EVAL_W = {
    "morale": 1.55,
    "star_proj": 1.80,
    "general_safety": 1.60,
    "general_hunt": 1.30,
    "material": 1.05,
    "position": 1.40,
    "pinning": 1.45,
    "flank": 1.15,
    "tempo": 1.35,
}

_ACT_W = {
    "aggression": 1.12,
    "star_control": 1.55,
    "pinning": 1.48,
    "retreat_block": 1.20,
    "morale_care": 1.50,
}


def eval_tempo_fear(gm, pov_side: str) -> float:
    base = eval_state_v2(gm, pov_side, _EVAL_W)
    if abs(base) >= 9000.0:
        return base

    s = gm.state
    bonus_jp = 0.0

    # 1. Immediate mid-turn fear paralysis on UNACTIVATED JP units (huge tempo swing!)
    if s.morale in (2, 3):
        unact_feared = sum(
            1 for u in s.units.values()
            if u.side == JP and u.status != DEAD and not u.activated
            and u.spec.get("fear") == s.morale
        )
        # Locking Kuroda/Takakage or Ishida/Ukita before they even move this turn is devastating
        bonus_jp -= unact_feared * 18.0

    # 2. Projected next-turn morale after end-of-turn Yellow Star settlement
    if s.turn < 8:
        ming_star7 = False
        ming_star2 = False
        for u in s.units.values():
            if u.side == MING and u.status == ONBOARD and u.cell is not None:
                d = H.distance(u.cell, STAR)
                if d <= 1:
                    ming_star7 = True
                    ming_star2 = True
                    break
                if d <= 2:
                    ming_star2 = True
        delta = -1 if ming_star7 else (1 if not ming_star2 else 0)
        next_morale = s.morale + delta

        # 4 <-> 5 Initiative flip line: <=4 JP acts first next turn; >=5 MING acts first!
        if next_morale <= 4:
            bonus_jp += 11.0
        else:
            bonus_jp -= 11.0

        # Next-turn fear trap projection
        if next_morale in (2, 3):
            next_feared = sum(
                1 for u in s.units.values()
                if u.side == JP and u.status != DEAD and u.spec.get("fear") == next_morale
                and u.spec["entry"] <= s.turn + 1
            )
            bonus_jp -= next_feared * 11.5

    # 3. Activation Tempo: having more unactivated key/strong units left late in the turn
    # lets you react last to secure or clear the Yellow Star!
    jp_rem = sum(
        1 for u in s.units.values()
        if u.side == JP and u.status == ONBOARD and not u.activated and not gm._fear(u)
    )
    mg_rem = sum(
        1 for u in s.units.values()
        if u.side == MING and u.status == ONBOARD and not u.activated
    )
    bonus_jp += (jp_rem - mg_rem) * 3.8

    return base + (bonus_jp if pov_side == JP else -bonus_jp)


def score_actions_tempo(gm, side: str, legal: list[Action]):
    scored = score_actions_v2(gm, side, legal, _ACT_W)
    s = gm.state
    # Slight boost to peripheral wait-stalling when enemy still has multiple unactivated threats
    enemy = MING if side == JP else JP
    enemy_unact = sum(
        1 for u in s.units.values()
        if u.side == enemy and u.status == ONBOARD and not u.activated and not gm._fear(u)
    )
    if enemy_unact >= 2:
        out = []
        for sc, a in scored:
            if a.kind == "wait":
                u = s.units[a.unit]
                if u.status == ONBOARD and H.distance(u.cell, STAR) >= 2:
                    sc += 4.5
            out.append((sc, a))
        out.sort(key=lambda t: t[0], reverse=True)
        return out
    return scored


class TempoFearMasterBot(BaseBjgBot):
    """Morale 4<->5 Initiative, JP 2/3 Fear-Lock, & Activation Tempo Specialist."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 70.0):
        super().__init__(player_id, seed)
        self._budget_ms = budget_ms
        self._engine = Star2SearchEngine(
            pov_player=self._player_id,
            eval_raw_fn=eval_tempo_fear,
            score_actions_fn=score_actions_tempo,
            scale=125.0,
            k_root=12,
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
            max_depth=3,
            budget_ms=self._budget_ms,
            rng=self._rng,
        )
        return best_a


def make_bot(player_id: int, seed: int):
    return TempoFearMasterBot(player_id=player_id, seed=seed)
