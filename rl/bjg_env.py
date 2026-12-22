"""碧蹄馆 Gymnasium 风格环境（热座单环境，双方共用一个 env）。

设计要点
- 固定全局离散动作编码：动作表在 import 时一次性构建，语义不随状态漂移；
  非法动作用 action_mask 屏蔽（勿用"当前合法列表下标"做编码）。
- 决策点（setup/bombard/act/combat/advance）都映射到同一动作空间；
  进场=行动阶段候场单位的 move/move_attack（路径首格为进场线首格）。
- obs 为定长 float32 向量 + action_mask；info 带 side_to_move / phase / legal_ids。
- 终局奖励按"最后行动方"视角 ±1；中间步奖励 0。
- 核心引擎零依赖；本文件仅依赖 numpy（gymnasium 可选，用于 register）。

用法
    from rl.bjg_env import BjgEnv
    env = BjgEnv(seed=0)
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(int(masked_choice))
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:  # 允许无 numpy 的系统 Python 仅导入 ACTIONS / action_id
    np = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from bjg_core import Game, Action, hex as H, data as D          # noqa: E402
from bjg_core.state import (JP, MING, FORMED, DISRUPTED, ONBOARD,  # noqa: E402
                            PH_SETUP, PH_BOMBARD, PH_ACT,
                            PH_COMBAT, PH_ADVANCE, PH_OVER, CLEAR)

# ---------------- 固定全局动作表 ----------------
CELLS = [(r, c) for r in range(D.ROWS) for c in range(D.COLS)]
UNIT_IDS = list(D.UNIT_IDS)
PHASES = [PH_SETUP, PH_BOMBARD, PH_ACT, PH_COMBAT, PH_ADVANCE, PH_OVER]


def _build_action_table() -> list[Action]:
    acts: list[Action] = []
    # setup：立花统虎初始位置
    for c in D.INITIAL["tachibana_options"]:
        acts.append(Action("setup", cell=tuple(c)))
    # bombard
    for t in UNIT_IDS:
        if D.UNITS[t]["side"] == JP:
            acts.append(Action("bombard", target=t))
    acts.append(Action("bombard_skip"))
    # act（无整回合 pass，仅逐单位激活）
    for uid in UNIT_IDS:
        acts.append(Action("wait", unit=uid))
        acts.append(Action("rally", unit=uid))
        for t in UNIT_IDS:
            if D.UNITS[t]["side"] != D.UNITS[uid]["side"]:
                acts.append(Action("attack", unit=uid, target=t))
        # 移动：以该单位所有可能起始格锚定，1格 / 2格路径逐格枚举
        for start in CELLS:
            for n1 in H.neighbors(start, D.ROWS, D.COLS):
                acts.append(Action("move", unit=uid, path=[n1]))
                for t in UNIT_IDS:
                    if D.UNITS[t]["side"] != D.UNITS[uid]["side"]:
                        acts.append(Action("move_attack", unit=uid, path=[n1], target=t))
                for n2 in H.neighbors(n1, D.ROWS, D.COLS):
                    if n2 == start:
                        continue
                    acts.append(Action("move", unit=uid, path=[n1, n2]))
                    # 仅骑兵（明军除杨元外）可 2 格奔袭并攻击；步兵永不可 2 格 move_attack
                    if D.UNITS[uid]["cavalry"]:
                        for t in UNIT_IDS:
                            if D.UNITS[t]["side"] != D.UNITS[uid]["side"]:
                                acts.append(Action("move_attack", unit=uid,
                                                   path=[n1, n2], target=t))
    # combat：翻面/阵亡/撤退到任意格（合法性由 mask 过滤方向）
    acts.append(Action("combat", choice="flip"))
    acts.append(Action("combat", choice="eliminate"))
    for c in CELLS:
        acts.append(Action("combat", choice="retreat", cell=c))
    # advance
    for uid in UNIT_IDS:
        for c in CELLS:
            acts.append(Action("advance", unit=uid, cell=c))
        acts.append(Action("advance_skip", unit=uid))
    return acts


_raw = _build_action_table()
ACTIONS: list[Action] = []
ACTION_INDEX: dict[tuple, int] = {}
for _a in _raw:
    _key = (_a.kind, _a.unit, tuple(_a.path), _a.target, _a.cell, _a.choice)
    if _key not in ACTION_INDEX:
        ACTION_INDEX[_key] = len(ACTIONS)
        ACTIONS.append(_a)
N_ACTIONS = len(ACTIONS)


def action_id(a: Action) -> int:
    key = (a.kind, a.unit, tuple(a.path), a.target,
           tuple(a.cell) if a.cell is not None else None, a.choice)
    return ACTION_INDEX[key]


# ---------------- 观测编码 ----------------
# 全局 10（6相位独热）+ 每单位 12 + 上下文 4 + 进场上下文 4
# 进场上下文：advance队首单位归一化索引、双方候场可进场单位数、
#             日军空入口数/3、明军空入口数/1
N_OBS = 10 + 12 * len(UNIT_IDS) + 4 + 4


def encode_obs(g: Game) -> np.ndarray:
    s = g.state
    v = np.zeros(N_OBS, dtype=np.float32)
    v[0] = s.turn / 8.0
    v[1] = 1.0 if s.weather == CLEAR else 0.0
    v[2] = (s.morale - 1) / 7.0
    v[3 + PHASES.index(s.phase)] = 1.0
    v[9] = 1.0 if s.side_to_move == JP else 0.0
    off = 10
    for uid in UNIT_IDS:
        u = s.units[uid]
        b = off
        v[b + 0] = 1.0 if u.status == ONBOARD else 0.0
        v[b + 1] = 1.0 if u.status == "dead" else 0.0
        v[b + 2] = 1.0 if u.face == FORMED else 0.0
        v[b + 3] = 1.0 if u.activated else 0.0
        v[b + 4] = u.atk / 3.0
        v[b + 5] = u.df / 9.0
        if u.cell is not None:
            v[b + 6] = u.cell[0] / (D.ROWS - 1)
            v[b + 7] = u.cell[1] / (D.COLS - 1)
            v[b + 8] = 1.0 if D.is_hill(u.cell) else 0.0
            v[b + 9] = H.distance(u.cell, D.STAR) / 8.0
        v[b + 10] = 1.0 if u.side == JP else 0.0
        v[b + 11] = 1.0 if u.spec["cavalry"] else 0.0
        off += 12
    v[off + 0] = sum(1 for u in s.units.values()
                     if u.side == JP and u.status == "offboard"
                     and u.spec["entry"] <= s.turn) / 6.0
    v[off + 1] = sum(1 for u in s.units.values()
                     if u.side == MING and u.status == "offboard"
                     and u.spec["entry"] <= s.turn) / 6.0
    v[off + 2] = s.bombard_shots / 3.0
    v[off + 3] = 1.0 if s.winner else 0.0
    # 进场上下文：候场单位靠单位块(offboard+entry<=turn)区分；
    # 入口占用位帮助策略判断进场通道是否被堵
    v[off + 4] = (UNIT_IDS.index(s.advance_queue[0]) / (len(UNIT_IDS) - 1)
                  if s.advance_queue else 0.0)
    v[off + 5] = len(s.advance_queue) / 3.0
    v[off + 6] = sum(1 for c in D.ENTRY[JP] if g.unit_at(c) is None) / len(D.ENTRY[JP])
    v[off + 7] = sum(1 for c in D.ENTRY[MING] if g.unit_at(c) is None) / len(D.ENTRY[MING])
    return v


class BjgEnv:
    """单环境热座：每个 step 由 info['side_to_move'] 指定当前决策方。"""

    metadata = {"render_modes": []}

    def __init__(self, seed: int | None = None, opts: dict | None = None,
                 max_steps: int = 4000):
        self.opts = opts or {"bombard": False}
        self.max_steps = max_steps
        self._seed = seed
        self.game: Game | None = None
        self._last_side: str | None = None
        self._steps = 0
        self.action_space_n = N_ACTIONS
        self.observation_space_n = N_OBS

    # -- gymnasium 风格 API --
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._seed = seed
        self.game = Game(self._seed if self._seed is not None else 0,
                         opts=dict(self.opts))
        self._last_side = None
        self._steps = 0
        return self._observe()

    def _observe(self):
        g = self.game
        mask = np.zeros(N_ACTIONS, dtype=np.int8)
        legal_ids = []
        for a in g.legal_actions():
            i = action_id(a)
            mask[i] = 1
            legal_ids.append(i)
        info = {
            "side_to_move": g.state.side_to_move,
            "phase": g.state.phase,
            "legal_ids": legal_ids,
            "action_mask": mask,
        }
        return encode_obs(g), info

    def action_mask(self) -> np.ndarray:
        return self._observe()[1]["action_mask"]

    def step(self, action: int):
        g = self.game
        assert g is not None, "call reset() first"
        a = ACTIONS[int(action)]
        side_before = g.state.side_to_move
        g.step(a)                                   # 非法动作抛 IllegalAction
        self._last_side = side_before
        self._steps += 1
        terminated = g.state.phase == PH_OVER
        truncated = self._steps >= self.max_steps and not terminated
        reward = 0.0
        if terminated:
            reward = 1.0 if g.state.winner == self._last_side else -1.0
        obs, info = self._observe()
        info["winner"] = g.state.winner
        info["win_reason"] = g.state.win_reason
        return obs, reward, terminated, truncated, info

    def render(self):
        return None

    def close(self):
        self.game = None


# 可选：gymnasium 注册（安装 gymnasium 时）
try:
    import gymnasium as gym
    from gymnasium import spaces

    class _GymWrapper(BjgEnv, gym.Env):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.action_space = spaces.Discrete(N_ACTIONS)
            self.observation_space = spaces.Dict({
                "obs": spaces.Box(-1.0, 2.0, (N_OBS,), np.float32),
                "action_mask": spaces.MultiBinary(N_ACTIONS),
            })

        def _observe(self):
            obs, info = super()._observe()
            return {"obs": obs, "action_mask": info["action_mask"]}, info

        def step(self, action):
            obs, r, term, trunc, info = super().step(action)
            return obs, r, term, trunc, info

    gym.register(id="Bjg-v0", entry_point=_GymWrapper)
except ImportError:
    pass