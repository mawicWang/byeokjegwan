"""碧蹄馆规则引擎适配层：基于 C++17 单一核心（core/bjg_fast/）的 Python 薄封装。

设计要点
- 规则单一事实源（Single Source of Truth）：所有规则判定、合法动作枚举、状态转移与胜负
  逻辑均在 `core/bjg_fast/bjg_fast.cpp` 中实现；本模块仅负责：
  1. 维护 Python 侧状态视图（`State` / `UnitState` / `Action` / `Event`）以服务 Godot UI
     （`core/server.py`）、OpenSpiel 适配层与单元测试；
  2. 提供确定性 `random.Random(seed)` / 可选 `dice_hook` 掷骰回调；
  3. 组装 UI 所需 `obs()` 与完整 JSON `serialize()` / `deserialize()`。
- 懒加载 `bjg_fast` 以避免与 `rl/bjg_env.py`（依赖本模块常量与 `Action`）的循环导入。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, asdict
from typing import Any

from . import data as D

MING, JP = "MING", "JP"
FORMED, DISRUPTED = "formed", "disrupted"
OFFBOARD, ONBOARD, DEAD = "offboard", "onboard", "dead"
CLEAR, RAIN = "clear", "rain"

PH_SETUP, PH_BOMBARD, PH_ACT, PH_COMBAT, PH_ADVANCE, PH_OVER = (
    "setup", "bombard", "act", "combat", "advance", "gameover")

_FAST = None


def _fast():
    """懒加载 C++17 单一规则核心（避免与 rl.bjg_env 循环导入）。"""
    global _FAST
    if _FAST is None:
        import bjg_fast as _mod
        _FAST = _mod
    return _FAST


@dataclass
class UnitState:
    uid: str
    side: str
    face: str = FORMED
    status: str = OFFBOARD
    cell: tuple[int, int] | None = None
    activated: bool = False
    entered: bool = False

    @property
    def spec(self) -> dict:
        return D.UNITS[self.uid]

    @property
    def atk(self) -> int:
        s = self.spec
        return s["f_atk"] if self.face == FORMED else s["d_atk"]

    @property
    def df(self) -> int:
        s = self.spec
        return s["f_def"] if self.face == FORMED else s["d_def"]


@dataclass
class Action:
    """统一动作。kind 取值见各决策点 legal_actions。"""
    kind: str
    unit: str | None = None
    path: list[tuple[int, int]] = field(default_factory=list)
    target: str | None = None          # 攻击目标 uid / 炮击目标 uid
    cell: tuple[int, int] | None = None
    choice: str | None = None          # flip / retreat / eliminate / skip

    def to_dict(self) -> dict:
        # JSON 往返会把 int 变 float，输出时强制整数坐标保证 obs 稳定
        return {"kind": self.kind, "unit": self.unit,
                "path": [[int(c), int(r)] for c, r in self.path],
                "target": self.target,
                "cell": [int(self.cell[0]), int(self.cell[1])]
                        if self.cell is not None else None,
                "choice": self.choice}

    @staticmethod
    def from_dict(d: dict) -> "Action":
        return Action(
            kind=d["kind"], unit=d.get("unit"),
            path=[(int(p[0]), int(p[1])) for p in d.get("path", [])],
            target=d.get("target"),
            cell=(int(d["cell"][0]), int(d["cell"][1]))
                 if d.get("cell") is not None else None,
            choice=d.get("choice"))

    def normalized(self) -> "Action":
        return Action(kind=self.kind, unit=self.unit,
                      path=[(int(p[0]), int(p[1])) for p in self.path],
                      target=self.target,
                      cell=(int(self.cell[0]), int(self.cell[1]))
                           if self.cell is not None else None,
                      choice=self.choice)


@dataclass
class Event:
    kind: str
    payload: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"kind": self.kind, **self.payload}


@dataclass
class State:
    seed: int
    turn: int = 1
    weather: str = CLEAR
    morale: int = 5                     # 日军战意轨 1-8（越低明军越高）
    phase: str = PH_SETUP
    side_to_move: str = JP
    units: dict[str, UnitState] = field(default_factory=dict)
    activated: set[str] = field(default_factory=set)
    passed: set[str] = field(default_factory=set)
    winner: str | None = None
    win_reason: str | None = None
    # 决策点上下文
    combat: dict | None = None          # 待决战斗
    after_bombard: dict | None = None   # 炮击结束后恢复的行动上下文
    advance_queue: list[str] = field(default_factory=list)
    advance_cell: tuple[int, int] | None = None
    bombard_shots: int = 0
    opts: dict = field(default_factory=dict)


class Game:
    """一局游戏（底层规则全部委托给 C++17 单一核心 `bjg_fast`）。

    UI/RL 只调用 legal_actions / step / obs / serialize。
    """

    def __init__(self, seed: int = 0, opts: dict | None = None):
        self.rng = random.Random(seed)
        # RL 适配层可注入 hook(kind, n, info)->list[int]，把骰子外化为
        # OpenSpiel 机会节点；None 时走内置 RNG，行为与原版完全一致。
        self.dice_hook = None
        self.state = State(seed=seed, opts=dict(opts) if opts else {"bombard": False})
        self.state.opts.setdefault("bombard", False)
        for uid in D.UNIT_IDS:
            self.state.units[uid] = UnitState(uid=uid, side=D.UNITS[uid]["side"])
        fb = _fast()
        self._buf = fb.new_state_buf(bool(self.state.opts.get("bombard", False)))
        fb.sync_to_python(self._buf, self.state)
        self._occ = self._rebuild_occ()
        self._legal_cache = None
        self.events: list[Event] = []
        self._emit("game_start", seed=seed, opts=self.state.opts)

    # ---------- 内部同步与工具 ----------
    def _ensure_buf(self):
        buf = getattr(self, "_buf", None)
        if buf is None:
            buf = self._buf = _fast().new_state_buf(bool(self.state.opts.get("bombard", False)))
        return buf

    def _sync_in(self):
        fb = _fast()
        buf = self._ensure_buf()
        fb.sync_from_python(buf, self.state)
        return fb, buf

    def _sync_out(self, fb, buf) -> None:
        fb.sync_to_python(buf, self.state)
        self._occ = self._rebuild_occ()
        self._legal_cache = None

    def _emit(self, kind: str, **payload) -> None:
        self.events.append(Event(kind, payload))

    def _roll(self, kind: str, n: int, **info) -> list[int]:
        """掷 n 颗 d6。dice_hook 注入时由外部（OpenSpiel 机会节点）供骰。"""
        if self.dice_hook is not None:
            dice = list(self.dice_hook(kind, n, info))
            if len(dice) != n or any(not 1 <= d <= 6 for d in dice):
                raise IllegalAction(f"bad dice hook result for {kind}: {dice}")
            return dice
        return [self.rng.randint(1, 6) for _ in range(n)]

    def unit_at(self, cell) -> UnitState | None:
        occ = getattr(self, "_occ", None)
        if occ is None:
            occ = self._occ = self._rebuild_occ()
        return occ.get(tuple(cell))

    def _rebuild_occ(self) -> dict:
        return {u.cell: u for u in self.state.units.values()
                if u.status == ONBOARD and u.cell is not None}

    def _set_cell(self, u: UnitState, cell) -> None:
        occ = getattr(self, "_occ", None)
        if occ is not None:
            if u.cell is not None and occ.get(u.cell) is u:
                del occ[u.cell]
            if cell is not None:
                occ[tuple(cell)] = u
        u.cell = cell

    def onboard(self, side: str | None = None) -> list[UnitState]:
        return [u for u in self.state.units.values()
                if u.status == ONBOARD and (side is None or u.side == side)]

    # ---------- 规则委托接口（全走 C++ 单一核心） ----------
    def legal_actions(self) -> list[Action]:
        fb, buf = self._sync_in()
        acts = fb.native_legal_actions(buf)
        self._legal_cache = acts
        return acts

    def step(self, action: Action | dict) -> list[Event]:
        if isinstance(action, dict):
            action = Action.from_dict(action)
        action = action.normalized()
        fb, buf = self._sync_in()
        evs = fb.native_step(buf, action, self._roll)
        if evs is None:
            raise IllegalAction(f"illegal action in phase {self.state.phase}: {action.to_dict()}")
        self._sync_out(fb, buf)
        start = len(self.events)
        self.events.extend(evs)
        return self.events[start:]

    # ---------- 原子规则辅助（全部委托 C++，保持既有测试与工具兼容） ----------
    def _fear(self, u: UnitState) -> bool:
        return _fast().native_is_fear(self.state.morale, u.uid)

    def _first_player(self) -> str:
        fb, buf = self._sync_in()
        return fb.native_first_player(buf)

    def _flank_bonus(self, attacker: UnitState, defender: UnitState) -> tuple[int, list[str]]:
        fb, buf = self._sync_in()
        return fb.native_flank_bonus(buf, attacker.uid, defender.uid)

    def _retreat_cells(self, u: UnitState) -> list[tuple[int, int]]:
        fb, buf = self._sync_in()
        return fb.native_retreat_cells(buf, u.uid)

    def _apply_move(self, u: UnitState, path: list[tuple[int, int]]) -> None:
        fb, buf = self._sync_in()
        evs = fb.native_apply_move(buf, u.uid, path)
        self._sync_out(fb, buf)
        self.events.extend(evs)

    def _resolve_attack(self, attacker: UnitState, defender: UnitState,
                        attack_from, move_crossed_stream: bool = False) -> dict:
        fb, buf = self._sync_in()
        cb, evs = fb.native_resolve_attack(
            buf, attacker.uid, defender.uid, tuple(attack_from),
            move_crossed_stream, self._roll,
        )
        cb["defender_cell"] = defender.cell
        self.events.extend(evs)
        return cb

    def _begin_turn(self) -> None:
        fb, buf = self._sync_in()
        evs = fb.native_begin_turn(buf, self._roll)
        self._sync_out(fb, buf)
        self.events.extend(evs)

    def _end_action(self) -> None:
        fb, buf = self._sync_in()
        evs = fb.native_end_action(buf, self._roll)
        self._sync_out(fb, buf)
        self.events.extend(evs)

    def _prune_advance(self) -> None:
        fb, buf = self._sync_in()
        evs = fb.native_prune_advance(buf, self._roll)
        self._sync_out(fb, buf)
        self.events.extend(evs)

    def _morale_shift(self, delta: int, reason: str) -> None:
        fb, buf = self._sync_in()
        evs = fb.native_morale_shift(buf, delta, reason)
        self._sync_out(fb, buf)
        self.events.extend(evs)

    def _eliminate(self, u: UnitState, reason: str) -> None:
        fb, buf = self._sync_in()
        evs = fb.native_eliminate(buf, u.uid, reason)
        self._sync_out(fb, buf)
        self.events.extend(evs)

    # ---------- 观测 / 序列化 ----------
    def obs(self) -> dict:
        s = self.state
        return {
            "turn": s.turn, "weather": s.weather, "morale": s.morale,
            "phase": s.phase, "side_to_move": s.side_to_move,
            "winner": s.winner, "win_reason": s.win_reason,
            "units": {
                uid: {"side": u.side, "face": u.face, "status": u.status,
                      "cell": [int(u.cell[0]), int(u.cell[1])] if u.cell else None,
                      "activated": u.activated, "atk": u.atk, "def": u.df,
                      "entry": u.spec["entry"]}
                for uid, u in s.units.items()},
            "advance_queue": list(s.advance_queue),
            "bombard_shots": s.bombard_shots,
            "legal": [a.to_dict() for a in self.legal_actions()],
        }

    def serialize(self) -> dict:
        s = self.state
        return {
            "seed": s.seed, "turn": s.turn, "weather": s.weather,
            "morale": s.morale, "phase": s.phase, "side_to_move": s.side_to_move,
            "units": {uid: asdict(u) for uid, u in s.units.items()},
            "activated": sorted(s.activated), "passed": sorted(s.passed),
            "winner": s.winner, "win_reason": s.win_reason,
            "combat": s.combat, "after_bombard": s.after_bombard,
            "advance_queue": list(s.advance_queue),
            "advance_cell": list(s.advance_cell) if s.advance_cell else None,
            "bombard_shots": s.bombard_shots, "opts": s.opts,
            "rng_state": self.rng.getstate(),
            "events": [e.to_dict() for e in self.events],
        }

    @classmethod
    def deserialize(cls, d: dict) -> "Game":
        g = cls.__new__(cls)
        g.rng = random.Random()
        rs = d["rng_state"]
        # JSON 会把内部 state 的 int 键变成字符串，必须显式重建
        g.rng.setstate((rs[0], tuple(int(x) for x in rs[1]), rs[2]))
        cb = d["combat"]
        if cb and cb.get("defender_cell") is not None:
            cb = dict(cb, defender_cell=(int(cb["defender_cell"][0]),
                                         int(cb["defender_cell"][1])))
        s = State(seed=d["seed"], turn=d["turn"], weather=d["weather"],
                  morale=d["morale"], phase=d["phase"], side_to_move=d["side_to_move"],
                  winner=d["winner"], win_reason=d["win_reason"],
                  combat=cb, after_bombard=d.get("after_bombard"),
                  advance_queue=list(d["advance_queue"]),
                  advance_cell=(int(d["advance_cell"][0]), int(d["advance_cell"][1]))
                               if d["advance_cell"] else None,
                  bombard_shots=d["bombard_shots"], opts=d["opts"])
        s.activated = set(d["activated"])
        s.passed = set(d["passed"])
        # 按 UNIT_IDS 固定顺序重建（存档经 Godot Dictionary 往返键序会被打乱）
        for uid in D.UNIT_IDS:
            ud = d["units"][uid]
            u = UnitState(uid=uid, side=ud["side"], face=ud["face"],
                          status=ud["status"],
                          cell=(int(ud["cell"][0]), int(ud["cell"][1]))
                               if ud["cell"] else None,
                          activated=ud["activated"], entered=ud["entered"])
            s.units[uid] = u
        g.state = s
        g._buf = None
        g._occ = g._rebuild_occ()
        g._legal_cache = None
        g.dice_hook = None
        g.events = [Event(e["kind"], {k: v for k, v in e.items() if k != "kind"})
                    for e in d["events"]]
        return g


class IllegalAction(ValueError):
    pass
