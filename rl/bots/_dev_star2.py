"""Star2DeepExpecti：Ballard Star1/Star2 机会节点剪枝 + 置换表 + 迭代加深 3~4-ply + 斩首静态搜索。

核心架构（流派 A · 纯算法零神经网络）：
- 复用二值折叠机会节点（胜/负双分支）并按概率降序排列，在有界估值 [-1, +1] 上执行精确 Ballard Star1/Star2 截断。
- 轻量无碰撞局面置换表（TT）缓存精确/上下界与 Hash Move，大幅消除交替激活同形置换子树。
- 动作等价路径去重 + 迭代加深（Depth 1→2→3→4）+ 主将散乱斩首静态搜索（Quiescence），在 85ms 硬时间守卫内深度远超常规 2-ply Expectimax。
"""
from __future__ import annotations

from bjg_core import Action
from rl.bots._common import BaseBjgBot
from rl.bots._search_core import Star2SearchEngine
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "Star2DeepExpecti"
BOT_DESC = (
    "【流派A·深度随机树】Ballard Star1/Star2 机会节点剪枝 + 置换表 TT + 动作去重 + "
    "迭代加深 3~4-ply + 斩首静态搜索（Quiescence），85ms 硬时间守卫，纯算法深度搜索标杆。"
)

_EVAL_W = {
    "morale": 1.48,
    "star_proj": 1.75,
    "general_safety": 1.62,
    "general_hunt": 1.32,
    "material": 1.05,
    "position": 1.45,
    "pinning": 1.52,
    "flank": 1.15,
    "tempo": 1.05,
}

_ACT_W = {
    "aggression": 1.10,
    "star_control": 1.52,
    "pinning": 1.52,
    "retreat_block": 1.15,
    "morale_care": 1.42,
}


class Star2DeepExpectiBot(BaseBjgBot):
    """Ballard Star1/Star2 + TT + Iterative Deepening + Quiescence bot."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 82.0):
        super().__init__(player_id, seed)
        self._budget_ms = budget_ms
        self._engine = Star2SearchEngine(
            pov_player=self._player_id,
            eval_raw_fn=lambda gm, side: eval_state_v2(gm, side, _EVAL_W),
            score_actions_fn=lambda gm, side, legal: score_actions_v2(gm, side, legal, _ACT_W),
            scale=125.0,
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
    return Star2DeepExpectiBot(player_id=player_id, seed=seed)
