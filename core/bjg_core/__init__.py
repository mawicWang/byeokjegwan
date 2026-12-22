"""bjg_core —— 碧蹄馆兵棋规则适配层（底层规则由 C++17 单一核心 `bjg_fast` 驱动）。

UI 与 RL 均只通过本包公开 API 交互：
    Game(seed, opts).legal_actions() / .step(action) / .obs()
确定性：同 seed + 同动作序列 => 逐字节相同的状态与事件流。
"""
from .state import Action, Event, Game, UnitState, State, IllegalAction  # noqa: F401
from . import hex, data  # noqa: F401

__all__ = ["Game", "State", "UnitState", "Action", "Event", "IllegalAction",
           "hex", "data"]