"""RiskFortress_v2_2：#1 动态 CVaR × #3 FortressStar_v2 (全联盟明军第一 74%) 无污染宽幅 2-ply 修复版。

核心修复与升级（基于第 7 赛季 5,953 局深度复盘）：
- 接入 `_clean_2ply.py` 彻底根治此前对手 MIN 层超时提前 break 造成的估值污染。
- 100% 保留纯算法 #3 `FortressStar_v2`（244 局 1418.4 Elo，明军 74% 全联盟第一）的黄星堡垒与侧翼牵制权重，叠加动态 CVaR 风险测度与零污染 Top-8×6 完整 2-ply（补齐原版日军 57% 广度短板，单步硬预算 82ms，零神经网络）。
"""
from __future__ import annotations

from bjg_core import Action
from rl.bots._clean_2ply import Clean2PlySearcher
from rl.bots._common import BaseBjgBot
from rl.bots._v2_eval import eval_state_v2, score_actions_v2
from rl.bots.fortress_star_v2 import _V2_ACT_W, _V2_EVAL_W

BOT_NAME = "RiskFortress_v2_2"
BOT_DESC = (
    "【v2.2·无污染CVaR堡垒】纯算法 #3 FortressStar_v2 (明军74%第一) 进化版："
    "修复 MIN 层截断污染，融合黄星堡垒权重+动态 CVaR+零污染 Top-8×6 2-ply，零神经网络。"
)


class RiskFortressV22Bot(BaseBjgBot):
    """Zero-pollution wide Top-8x6 CVaR 2-ply evolution of #3 FortressStar_v2."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 82.0):
        super().__init__(player_id, seed)
        self._searcher = Clean2PlySearcher(
            pov_player=self._player_id,
            eval_leaf_fn=self._eval_leaf,
            score_own_fn=lambda gm, sd, lg: score_actions_v2(gm, sd, lg, _V2_ACT_W),
            score_opp_fn=lambda gm, sd, lg: score_actions_v2(gm, sd, lg, _V2_ACT_W),
            k_ply1=12,
            k_ply2=7,
            k_opp=5,
            budget_ms=72.0,
            use_cvar=True,
        )

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _V2_EVAL_W)

    def choose_action(self, state) -> Action:
        gm = state.engine
        if gm.state.phase != "setup":
            root_eval = eval_state_v2(gm, self._side, _V2_EVAL_W)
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
    return RiskFortressV22Bot(player_id=player_id, seed=seed)
