"""RiskCVaRCommander：动态风险敏感（顺风 CVaR 防暴毙 / 逆风高方差搏命斩首）Expectimax 选手。

核心架构（流派 E · 动态风险敏感博弈，零神经网络）：
- 根据当前局面领先度 adv 与回合紧迫度 turn/8 动态调节指数风险厌恶系数 γ：
  - 顺风领先（γ > 0）：在机会节点用指数风险测度 -1/γ·ln(Σ p_i e^{-γ v_i}) 严厉惩罚尾部暴毙风险，绝不冒主将被秒或士气崩盘险。
  - 逆风落后（γ < 0）：切换为风险偏好模式，主动寻找高方差斩首/强攻翻盘线，拒绝“体面慢死”。
- 搭载 Star2 置换表与迭代加深搜索底座（单步硬预算 72ms）。
"""
from __future__ import annotations

from bjg_core import Action
from rl.bots._common import BaseBjgBot
from rl.bots._search_core import Star2SearchEngine, norm_eval
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "RiskCVaRCommander"
BOT_DESC = (
    "【流派E·风险敏感博弈】动态指数效用/CVaR 风险调节 Expectimax：顺风极度稳健防尾部暴毙，"
    "逆风自动切换风险偏好寻找高方差斩首翻盘线，搭载置换表与迭代加深。"
)

_EVAL_W = {
    "morale": 1.50,
    "star_proj": 1.75,
    "general_safety": 1.70,
    "general_hunt": 1.40,
    "material": 1.05,
    "position": 1.40,
    "pinning": 1.48,
    "flank": 1.20,
    "tempo": 1.05,
}

_ACT_W = {
    "aggression": 1.15,
    "star_control": 1.50,
    "pinning": 1.50,
    "retreat_block": 1.25,
    "morale_care": 1.40,
}


class RiskCVaRCommanderBot(BaseBjgBot):
    """Dynamic Risk-Sensitive Expectimax (Risk-Averse ahead, Risk-Seeking behind)."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 72.0):
        super().__init__(player_id, seed)
        self._budget_ms = budget_ms
        self._engine = Star2SearchEngine(
            pov_player=self._player_id,
            eval_raw_fn=lambda gm, side: eval_state_v2(gm, side, _EVAL_W),
            score_actions_fn=lambda gm, side, legal: score_actions_v2(gm, side, legal, _ACT_W),
            scale=120.0,
            k_root=12,
            k_inner=5,
            k_deep=4,
            quiesce=True,
            risk_gamma=0.0,
        )

    def restart_at(self, state) -> None:
        self._engine.tt.clear()

    def choose_action(self, state) -> Action:
        gm = state.engine
        raw_root = eval_state_v2(gm, self._side, _EVAL_W)
        adv = norm_eval(raw_root, 110.0)  # in [-1, 1]
        urgency = gm.state.turn / 8.0

        # Ahead -> gamma > 0 (risk-averse); Behind -> gamma < 0 (risk-seeking comeback!)
        gamma = 2.6 * adv * (0.5 + 0.5 * urgency)
        if abs(gamma) < 0.15:
            gamma = 0.0
        # Clear TT if gamma regime shifted meaningfully
        if abs(gamma - self._engine.risk_gamma) > 0.25:
            self._engine.tt.clear()
        self._engine.risk_gamma = gamma

        best_a, _, _ = self._engine.search_best(
            state,
            max_depth=3,
            budget_ms=self._budget_ms,
            rng=self._rng,
        )
        return best_a


def make_bot(player_id: int, seed: int):
    return RiskCVaRCommanderBot(player_id=player_id, seed=seed)
