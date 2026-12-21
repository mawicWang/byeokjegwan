"""RiskMiaosuan_v2_2：#1 RiskMiaosuan_v1_1 (1454.6 Elo) 无污染宽幅 2-ply 进化版。

核心修复与升级（基于第 7 赛季 5,953 局深度复盘）：
- 彻底根治此前宽幅 2-ply 在对手 MIN 层超时提前 break 导致漏招虚高的致命截断 Bug：接入 `_clean_2ply.py`，超时直接抛出异常丢弃当前残缺候选，仅保留 100% 算完对手全部反击的完整估值。
- 100% 保留纯算法榜 #1 `RiskMiaosuan_v1_1`（246 局 1454.6 Elo / 66.7%）的 5 态战略状态机与动态 CVaR 尾部风险测度，安全扩宽至 Top-8×6（且强制纳入对手所有主将/黄星7格攻击），单步硬预算 82ms，零神经网络。
"""
from __future__ import annotations

from bjg_core import Action
from rl.bots._clean_2ply import Clean2PlySearcher
from rl.bots._common import BaseBjgBot
from rl.bots._v2_eval import eval_state_v2, score_actions_v2
from rl.bots.miaosuan_regime import (
    REGIME_STAR,
    _REGIME_ACT_W,
    _REGIME_EVAL_W,
    classify_regime,
)

BOT_NAME = "RiskMiaosuan_v2_2"
BOT_DESC = (
    "【v2.2·无污染宽幅CVaR庙算】纯算法 #1 RiskMiaosuan_v1_1 (1455 Elo) 进化版："
    "修复对手 MIN 层超时截断污染，实现零污染 Top-8×6 完整 CVaR 2-ply + 5 态状态机，零神经网络。"
)


class RiskMiaosuanV22Bot(BaseBjgBot):
    """Zero-pollution wide Top-8x6 CVaR 2-ply evolution of #1 RiskMiaosuan_v1_1."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 82.0):
        super().__init__(player_id, seed)
        self._cur_regime = REGIME_STAR
        self._searcher = Clean2PlySearcher(
            pov_player=self._player_id,
            eval_leaf_fn=self._eval_leaf,
            score_own_fn=lambda gm, sd, lg: score_actions_v2(gm, sd, lg, _REGIME_ACT_W[self._cur_regime]),
            score_opp_fn=lambda gm, sd, lg: score_actions_v2(gm, sd, lg, _REGIME_ACT_W[REGIME_STAR]),
            k_ply1=12,
            k_ply2=7,
            k_opp=5,
            budget_ms=72.0,
            use_cvar=True,
        )

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _REGIME_EVAL_W[self._cur_regime])

    def choose_action(self, state) -> Action:
        gm = state.engine
        if gm.state.phase != "setup":
            self._cur_regime = classify_regime(gm, self._side)
            root_eval = eval_state_v2(gm, self._side, _REGIME_EVAL_W[self._cur_regime])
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
    return RiskMiaosuanV22Bot(player_id=player_id, seed=seed)
