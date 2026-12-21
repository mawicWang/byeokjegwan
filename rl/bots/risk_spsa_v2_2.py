"""RiskSPSA_v2_2：#1 动态 CVaR × #2 SPSAEvolvedKing (1450.6 Elo) 无污染宽幅 2-ply 修复版。

核心修复与升级（基于第 7 赛季 5,953 局深度复盘）：
- 此前 `RiskSPSA_v2` 因对手 MIN 层超时 break 污染而大跌；本版接入 `_clean_2ply.py` 彻底根除残缺 MIN 估值污染。
- 100% 保留纯算法 #2 `SPSAEvolvedKing`（247 局 1450.6 Elo）的 SPSA 进化权重与 `0.45 × compute_influence_bonus` 空间势场，叠加 #1 动态 CVaR 风险测度与零污染 Top-8×6 完整 2-ply（单步硬预算 82ms，零神经网络）。
"""
from __future__ import annotations

from bjg_core import Action
from rl.bots._clean_2ply import Clean2PlySearcher
from rl.bots._common import BaseBjgBot
from rl.bots._v2_eval import eval_state_v2, score_actions_v2
from rl.bots.influence_field import compute_influence_bonus
from rl.bots.spsa_king import _SPSA_ACT_W, _SPSA_EVAL_W

BOT_NAME = "RiskSPSA_v2_2"
BOT_DESC = (
    "【v2.2·无污染CVaR×SPSA】纯算法 #2 SPSAEvolvedKing (1451 Elo) 进化版："
    "修复 MIN 层截断污染，融合 SPSA 权重+空间势场+动态 CVaR+零污染 Top-8×6 2-ply，零神经网络。"
)


class RiskSPSAV22Bot(BaseBjgBot):
    """Zero-pollution wide Top-8x6 CVaR 2-ply fusion of #1 CVaR x #2 SPSAEvolvedKing."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 82.0):
        super().__init__(player_id, seed)
        self._searcher = Clean2PlySearcher(
            pov_player=self._player_id,
            eval_leaf_fn=self._eval_leaf,
            score_own_fn=lambda gm, sd, lg: score_actions_v2(gm, sd, lg, _SPSA_ACT_W),
            score_opp_fn=lambda gm, sd, lg: score_actions_v2(gm, sd, lg, _SPSA_ACT_W),
            k_ply1=12,
            k_ply2=7,
            k_opp=5,
            budget_ms=62.0,
            use_cvar=True,
        )

    def _eval_leaf(self, state) -> float:
        gm = state.engine
        base = eval_state_v2(gm, self._side, _SPSA_EVAL_W)
        if abs(base) >= 9000.0:
            return base
        return base + 0.45 * compute_influence_bonus(gm, self._side)

    def choose_action(self, state) -> Action:
        gm = state.engine
        if gm.state.phase != "setup":
            root_eval = eval_state_v2(gm, self._side, _SPSA_EVAL_W)
            turn = gm.state.turn
            if root_eval < -75.0 and turn >= 4:
                risk_mode = -1
            elif root_eval > 110.0:
                risk_mode = +1
            else:
                risk_mode = 0
        else:
            root_eval, risk_mode = 0.0, 0
        return self._searcher.search(state, root_eval, risk_mode)


def make_bot(player_id: int, seed: int):
    return RiskSPSAV22Bot(player_id=player_id, seed=seed)
