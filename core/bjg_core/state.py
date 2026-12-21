"""碧蹄馆规则引擎：状态 dataclass + 纯逻辑 step / legal_actions。

设计要点
- 零第三方依赖；随机数仅来自内置 seeded random.Random，保证同种子可重放。
- 决策点 FSM：SETUP / BOMBARD / ACT / COMBAT / ADVANCE / GAMEOVER。
  撤退/翻面、进占、炮击目标都是独立 step，归属当前 side_to_move。
- 进场语义：增援阶段仅标记可进场；入场=行动阶段候场单位的一次正常移动
  （≤2格，从本方进场线首格移入战场），未进场单位后续回合仍可进场。
- 每个 step 返回事件列表；事件流可完整重放对局。
- 规则依据：docs/规则规格.md（含两条勘误）。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, asdict
from typing import Any

from . import data as D
from . import hex as H

MING, JP = "MING", "JP"
FORMED, DISRUPTED = "formed", "disrupted"
OFFBOARD, ONBOARD, DEAD = "offboard", "onboard", "dead"
CLEAR, RAIN = "clear", "rain"

PH_SETUP, PH_BOMBARD, PH_ACT, PH_COMBAT, PH_ADVANCE, PH_OVER = (
    "setup", "bombard", "act", "combat", "advance", "gameover")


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
    """一局游戏。UI/RL 只调用 legal_actions / step / obs / serialize。"""

    def __init__(self, seed: int = 0, opts: dict | None = None):
        self.rng = random.Random(seed)
        # RL 适配层可注入 hook(kind, n, info)->list[int]，把骰子外化为
        # OpenSpiel 机会节点；None 时走内置 RNG，行为与原版完全一致。
        self.dice_hook = None
        self.state = State(seed=seed, opts=dict(opts) if opts else {"bombard": False})
        self.state.opts.setdefault("bombard", False)
        for uid in D.UNIT_IDS:
            self.state.units[uid] = UnitState(uid=uid, side=D.UNITS[uid]["side"])
        u = self.state.units["zhadashou"]
        u.status, u.cell, u.entered = ONBOARD, tuple(D.INITIAL["zhadashou"]), True
        u = self.state.units["tachibana"]
        u.status, u.entered = ONBOARD, True   # cell 由 setup 决策点选择
        self.events: list[Event] = []
        self._emit("game_start", seed=seed, opts=self.state.opts)

    # ---------- 基础工具 ----------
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
        # 占位索引 O(1) 查询（原线性扫描是 MCTS 热点）；一格最多一个在场单位
        occ = getattr(self, "_occ", None)
        if occ is None:
            occ = self._occ = self._rebuild_occ()
        return occ.get(tuple(cell))

    def _rebuild_occ(self) -> dict:
        return {u.cell: u for u in self.state.units.values()
                if u.status == ONBOARD and u.cell is not None}

    def _set_cell(self, u: UnitState, cell) -> None:
        """统一改格入口，同步维护占位索引。"""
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

    def _morale_shift(self, delta: int, reason: str) -> None:
        """delta>0 = 日军士气+1（右移）；delta<0 = 左移。"""
        s = self.state
        s.morale += delta
        self._emit("morale", value=s.morale, delta=delta, reason=reason)
        self._check_victory()

    def _eliminate(self, u: UnitState, reason: str) -> None:
        u.status = DEAD
        self._set_cell(u, None)
        self._emit("eliminate", unit=u.uid, reason=reason)
        self._check_victory()

    def _check_victory(self) -> None:
        s = self.state
        if s.winner:
            return
        dead = {u.uid for u in s.units.values() if u.status == DEAD}
        if s.morale < 1:
            s.winner, s.win_reason = MING, "morale_below_1"
        elif "takakage" in dead:
            s.winner, s.win_reason = MING, "takakage_dead"
        elif "ukita" in dead:
            s.winner, s.win_reason = MING, "ukita_dead"
        elif s.morale > 8:
            s.winner, s.win_reason = JP, "morale_above_8"
        elif "lirusong" in dead:
            s.winner, s.win_reason = JP, "lirusong_dead"
        if s.winner:
            s.phase = PH_OVER
            self._emit("game_over", winner=s.winner, reason=s.win_reason)

    def _fear(self, u: UnitState) -> bool:
        """4.52 日军畏战：战意二/三且动摇值==战意 → 只能放弃。"""
        s = self.state
        return (u.side == JP and s.morale in (2, 3)
                and u.spec["shake"] == s.morale)

    # ---------- 移动路径 ----------
    def _paths(self, u: UnitState, max_steps: int) -> list[list[tuple[int, int]]]:
        """DFS 枚举简单路径（可穿越友军、不可穿越敌军、终点须空格）。"""
        s = self.state
        results: list[list[tuple[int, int]]] = []
        occupied = {x.cell for x in self.onboard() if x.uid != u.uid}
        enemy = {x.cell for x in self.onboard() if x.side != u.side}

        def dfs(cur, path, visited):
            if len(path) >= 1 and cur not in occupied:
                results.append(list(path))
            if len(path) == max_steps:
                return
            for nb in H.neighbors_cached(cur, D.ROWS, D.COLS):
                if nb in visited or nb in enemy:
                    continue
                # 可穿越友军（occupied 含友军），但不能停（上面已判）
                visited.add(nb)
                path.append(nb)
                dfs(nb, path, visited)
                path.pop()
                visited.remove(nb)

        dfs(u.cell, [], {u.cell})
        return results

    def _entry_paths(self, u: UnitState, max_steps: int) -> list[list[tuple[int, int]]]:
        """候场单位进场路径：进场线首格为隐式起点（不计步数，等同增援阶段
        已摆到进场线），path 为其后 1..max_steps 步正常移动。
        规则书示例：黑田 (2,0)→(2,1)→(2,2)，path=[(2,1),(2,2)]。
        起点被敌军占用则该线不可用；被友军占用可穿越（不能停）。"""
        results: list[list[tuple[int, int]]] = []
        seen: set[tuple] = set()
        occupied = {x.cell for x in self.onboard() if x.uid != u.uid}
        enemy = {x.cell for x in self.onboard() if x.side != u.side}

        def dfs(cur, path, visited):
            if path and cur not in occupied:
                key = tuple(path)
                if key not in seen:
                    seen.add(key)
                    results.append(list(path))
            if len(path) == max_steps:
                return
            for nb in H.neighbors_cached(cur, D.ROWS, D.COLS):
                if nb in visited or nb in enemy:
                    continue
                visited.add(nb)
                path.append(nb)
                dfs(nb, path, visited)
                path.pop()
                visited.remove(nb)

        for c in D.ENTRY[u.side]:
            if c in enemy:
                continue
            # 场内入场格（如日军上线 (2,0)）允许直接停留在首格本身（前提未被占据）
            if 0 <= c[0] < D.ROWS and 0 <= c[1] < D.COLS and c not in occupied:
                key = (c,)
                if key not in seen:
                    seen.add(key)
                    results.append([c])
            dfs(c, [], {c})
        return results

    def _hill_effect(self, u: UnitState, frm, to) -> str | None:
        """返回 'flip' / 'morale' / None。"""
        if D.is_hill(to) and (frm is None or not D.is_hill(frm)):
            return "flip" if u.face == FORMED else "morale"
        return None

    def _apply_move(self, u: UnitState, path: list[tuple[int, int]]) -> None:
        frm = u.cell
        if u.status == OFFBOARD:
            u.status, u.entered = ONBOARD, True
            self._emit("enter", unit=u.uid, cell=list(path[0]))
        self._set_cell(u, path[-1])
        self._emit("move", unit=u.uid, path=[list(p) for p in path])
        for step in path:
            eff = self._hill_effect(u, frm, step)
            if eff == "flip":
                u.face = DISRUPTED
                self._emit("flip", unit=u.uid, reason="hill")
            elif eff == "morale":
                self._morale_shift(1 if u.side == MING else -1, "hill_move")
                if self.state.winner:
                    return
            frm = step

    # ---------- 战斗 ----------
    def _flank_bonus(self, attacker: UnitState, defender: UnitState) -> tuple[int, list[str]]:
        """侧翼加成与提供侧翼的单位（含抵消判定）。"""
        dcell = defender.cell
        ring = set(H.neighbors_cached(dcell, D.ROWS, D.COLS))
        contributors = []
        for f in self.onboard(attacker.side):
            if f.uid == attacker.uid or f.cell not in ring:
                continue
            # 抵消：f 相邻某守方友军 g，且 g 也在守方格环内
            negated = any(
                g.uid != defender.uid and g.cell in ring
                and H.distance(f.cell, g.cell) == 1
                for g in self.onboard(defender.side))
            if not negated:
                contributors.append(f.uid)
        return len(contributors), contributors

    def _move_start(self, u: UnitState, path: list[tuple[int, int]]) -> tuple[int, int] | None:
        if u.status != OFFBOARD:
            return u.cell
        if not path:
            return None
        for c in D.ENTRY[u.side]:
            if path[0] == c:
                return None
            if path[0] in H.neighbors_cached(c, D.ROWS, D.COLS):
                return c
        return None

    @staticmethod
    def _path_crossed_stream(start: tuple[int, int] | None, path: list[tuple[int, int]]) -> bool:
        prev = start
        for step in path:
            if prev is not None and D.is_stream_edge(prev, step) and not D.is_bridge_edge(prev, step):
                return True
            prev = step
        return False

    def _resolve_attack(self, attacker: UnitState, defender: UnitState,
                        attack_from, move_crossed_stream: bool = False) -> dict:
        s = self.state
        bonus, contributors = self._flank_bonus(attacker, defender)
        crossed = move_crossed_stream or (
            D.is_stream_edge(attack_from, defender.cell)
            and not D.is_bridge_edge(attack_from, defender.cell)
        )
        total = attacker.atk + bonus - (1 if crossed else 0)
        a_hill, d_hill = D.is_hill(attack_from), D.is_hill(defender.cell)
        if a_hill and not d_hill:
            dice = self._roll("combat", 2, terrain="advantage",
                              attacker=attacker.uid, defender=defender.uid,
                              total=total, defense=defender.df)
            die = max(dice)
            terrain = "advantage"
        elif d_hill and not a_hill:
            dice = self._roll("combat", 2, terrain="disadvantage",
                              attacker=attacker.uid, defender=defender.uid,
                              total=total, defense=defender.df)
            die = min(dice)
            terrain = "disadvantage"
        else:
            dice = self._roll("combat", 1, terrain="none",
                              attacker=attacker.uid, defender=defender.uid,
                              total=total, defense=defender.df)
            die = dice[0]
            terrain = "none"
        win = total + die >= defender.df
        self._emit("combat", attacker=attacker.uid, defender=defender.uid,
                   base=attacker.atk, flank=bonus, stream=crossed, total=total,
                   dice=dice, die=die, terrain=terrain, defense=defender.df,
                   attacker_win=win)
        return {"attacker": attacker.uid, "defender": defender.uid,
                "win": win, "contributors": contributors,
                "defender_cell": defender.cell}

    def _retreat_cells(self, u: UnitState) -> list[tuple[int, int]]:
        dirs = H.RETREAT_DIRS[u.side]
        out = []
        for d, nb in H.neighbors_with_dirs(u.cell, D.ROWS, D.COLS):
            if d in dirs and self.unit_at(nb) is None:
                out.append(nb)
        return out

    # ---------- 回合流程 ----------
    def _begin_turn(self) -> None:
        s = self.state
        s.activated.clear()
        s.passed.clear()
        for u in s.units.values():
            u.activated = False
        # 天气
        if s.turn == 1:
            s.weather = CLEAR
            self._emit("weather", turn=1, weather=CLEAR, dice=[])
        else:
            dice = self._roll("weather", 2, turn=s.turn)
            s.weather = RAIN if dice[0] == dice[1] else CLEAR
            self._emit("weather", turn=s.turn, weather=s.weather, dice=dice)
        # 增援阶段：仅把本回合到达的单位标记为可进场（摆到候场区），
        # 实际入场发生在行动阶段，作为该单位的一次正常移动。
        queue = [uid for uid in D.UNIT_IDS if D.UNITS[uid]["entry"] == s.turn]
        if queue:
            self._emit("reinforce", turn=s.turn, units=queue)
        self._begin_action()

    def _first_player(self) -> str:
        s = self.state
        if s.turn == 1:
            return JP                      # 勘误1：第一回合日军强制先手
        return JP if s.morale <= 4 else MING

    def _begin_action(self) -> None:
        s = self.state
        s.phase = PH_ACT
        s.side_to_move = self._first_player()
        self._emit("action_phase", turn=s.turn, first=s.side_to_move)
        self._auto_skip_if_needed()

    def _auto_skip_if_needed(self) -> None:
        """当前方无可用单位时自动让过；双方皆无则结束行动阶段。"""
        s = self.state
        for _ in range(2):
            if s.winner or s.phase != PH_ACT:
                return
            if s.side_to_move in s.passed:
                s.side_to_move = self._other(s.side_to_move)
            elif not self._has_active_options(s.side_to_move):
                s.passed.add(s.side_to_move)
                self._emit("pass", side=s.side_to_move, reason="no_options")
                s.side_to_move = self._other(s.side_to_move)
            else:
                return
        self._end_action()

    def _other(self, side: str) -> str:
        return MING if side == JP else JP

    def _has_active_options(self, side: str) -> bool:
        s = self.state
        return any(not u.activated and u.side == side and (
            u.status == ONBOARD
            or (u.status == OFFBOARD and u.spec["entry"] <= s.turn))
            for u in s.units.values())

    def _end_action(self) -> None:
        s = self.state
        # 结束阶段：勘误2 黄星检查（黄星本体及周边 6 格）
        ring6 = set(H.neighbors_cached(D.STAR, D.ROWS, D.COLS)) | {D.STAR}
        ming_near = any(u.cell in ring6 for u in self.onboard(MING))
        within2 = H.cells_within(D.STAR, 2, D.ROWS, D.COLS)
        ming_far = any(u.cell in within2 for u in self.onboard(MING))
        self._emit("end_phase", turn=s.turn)
        if ming_near:
            self._morale_shift(-1, "star_ring6")
        elif not ming_far:
            self._morale_shift(1, "star_empty2")
        if s.winner:
            return
        if s.turn >= 8:
            s.winner = MING if s.morale <= 4 else JP
            s.win_reason = "turn8_track"
            s.phase = PH_OVER
            self._emit("game_over", winner=s.winner, reason=s.win_reason)
            return
        s.turn += 1
        self._emit("turn", turn=s.turn)
        self._begin_turn()

    def _finish_activation(self, u: UnitState) -> None:
        s = self.state
        u.activated = True
        s.activated.add(u.uid)
        s.side_to_move = self._other(u.side)
        self._auto_skip_if_needed()

    # ---------- 合法行动 ----------
    def legal_actions(self) -> list[Action]:
        # 状态级缓存：同一决策点内重复查询（step 校验、MCTS 展开）直接命中。
        # 仅引擎内部 step/_apply 会改状态并失效缓存；外部直改 state 的测试
        # 代码不受影响（缓存只在 step 后建立）。调用方不得修改返回列表。
        cached = getattr(self, "_legal_cache", None)
        if cached is not None:
            return cached
        acts = self._legal_actions_uncached()
        self._legal_cache = acts
        return acts

    def _legal_actions_uncached(self) -> list[Action]:
        s = self.state
        if s.phase == PH_OVER:
            return []
        if s.phase == PH_SETUP:
            return [Action("setup", cell=c) for c in D.INITIAL["tachibana_options"]]
        if s.phase == PH_BOMBARD:
            acts = [Action("bombard", target=t.uid)
                    for t in self.onboard(JP) if t.face == FORMED]
            acts.append(Action("bombard_skip"))
            return acts
        if s.phase == PH_COMBAT:
            return self._combat_actions()
        if s.phase == PH_ADVANCE:
            uid = s.advance_queue[0]
            acts = []
            # 堆叠校验：目标格可能已被队列中前一个进占单位占用
            if self.unit_at(s.advance_cell) is None:
                acts.append(Action("advance", unit=uid, cell=s.advance_cell))
            acts.append(Action("advance_skip", unit=uid))
            return acts
        # PH_ACT：按原版规则 4.35，无「整回合放弃 pass」，每轮必须激活 1 支部队（可待命 wait）
        acts: list[Action] = []
        side = s.side_to_move
        occ = self._occ if getattr(self, "_occ", None) is not None else self._rebuild_occ()
        for u in s.units.values():
            if u.side != side or u.activated or u.status == DEAD:
                continue
            if u.status == OFFBOARD:
                # 候场单位：entry<=turn 可进场，进场=一次正常移动（≤2格）
                if u.spec["entry"] > s.turn:
                    continue
                acts.append(Action("wait", unit=u.uid))
                if self._fear(u):
                    continue
                for path in self._entry_paths(u, 2):
                    acts.append(Action("move", unit=u.uid, path=path))
                    can_attack_after = len(path) == 1 or (
                        len(path) == 2 and u.spec["cavalry"] and s.weather == CLEAR)
                    if can_attack_after:
                        for nb in H.neighbors_cached(path[-1], D.ROWS, D.COLS):
                            t = occ.get(nb)
                            if t and t.side != u.side:
                                acts.append(Action("move_attack", unit=u.uid,
                                                   path=path, target=t.uid))
                continue
            if self._fear(u):
                acts.append(Action("wait", unit=u.uid))
                continue
            acts.append(Action("wait", unit=u.uid))
            if u.face == DISRUPTED:
                acts.append(Action("rally", unit=u.uid))
            for path in self._paths(u, 2):
                acts.append(Action("move", unit=u.uid, path=path))
                # 移动并攻击：1格任意；2格仅骑兵且晴天（奔袭）
                can_attack_after = len(path) == 1 or (
                    len(path) == 2 and u.spec["cavalry"] and s.weather == CLEAR)
                if can_attack_after:
                    for nb in H.neighbors_cached(path[-1], D.ROWS, D.COLS):
                        t = occ.get(nb)
                        if t and t.side != u.side:
                            acts.append(Action("move_attack", unit=u.uid,
                                               path=path, target=t.uid))
            for nb in H.neighbors_cached(u.cell, D.ROWS, D.COLS):
                t = occ.get(nb)
                if t and t.side != u.side:
                    acts.append(Action("attack", unit=u.uid, target=t.uid))
        return acts

    def _combat_actions(self) -> list[Action]:
        s = self.state
        cb = s.combat
        d = s.units[cb["defender"]]
        acts = []
        if d.face == FORMED:
            acts.append(Action("combat", choice="flip"))
        else:
            acts.append(Action("combat", choice="eliminate"))
        if s.weather == CLEAR:
            for c in self._retreat_cells(d):
                acts.append(Action("combat", choice="retreat", cell=c))
        return acts

    # ---------- step ----------
    def step(self, action: Action | dict) -> list[Event]:
        if isinstance(action, dict):
            action = Action.from_dict(action)
        action = action.normalized()
        legal = self.legal_actions()
        if not any(self._same_action(action, a) for a in legal):
            raise IllegalAction(f"illegal action in phase {self.state.phase}: {action.to_dict()}")
        start = len(self.events)
        self._legal_cache = None
        self._apply(action)
        if self.state.winner:
            self.state.phase = PH_OVER
        return self.events[start:]

    @staticmethod
    def _same_action(a: Action, b: Action) -> bool:
        return (a.kind == b.kind and a.unit == b.unit and a.path == b.path
                and a.target == b.target and a.cell == b.cell
                and a.choice == b.choice)

    def _apply(self, a: Action) -> None:
        s = self.state
        if s.phase == PH_SETUP:
            u = s.units["tachibana"]
            self._set_cell(u, a.cell)
            self._emit("setup", unit=u.uid, cell=list(a.cell))
            self._emit("turn", turn=1)
            self._begin_turn()
            return
        if s.phase == PH_BOMBARD:
            if a.kind == "bombard":
                t = s.units[a.target]
                t.face = DISRUPTED
                s.bombard_shots -= 1
                self._emit("bombard", target=t.uid, shots_left=s.bombard_shots)
            else:
                s.bombard_shots = 0
                self._emit("bombard_skip")
            if s.bombard_shots <= 0:
                ctx = s.after_bombard
                s.after_bombard = None
                s.phase = PH_ACT
                u = s.units[ctx["unit"]]
                if ctx.get("attack_target"):
                    self._do_attack(u, s.units[ctx["attack_target"]], u.cell,
                                    move_crossed_stream=bool(ctx.get("crossed_stream", False)))
                else:
                    self._finish_activation(u)
            return
        if s.phase == PH_COMBAT:
            self._apply_combat_choice(a)
            return
        if s.phase == PH_ADVANCE:
            if a.kind == "advance":
                u = s.units[a.unit]
                self._emit("advance", unit=u.uid, cell=list(s.advance_cell))
                self._apply_move(u, [s.advance_cell])
                if s.winner:
                    return
            else:
                self._emit("advance_skip", unit=a.unit)
            s.advance_queue.pop(0)
            self._prune_advance()
            return
        # PH_ACT
        u = s.units[a.unit]
        if a.kind == "wait":
            self._emit("wait", unit=u.uid)
            self._finish_activation(u)
            return
        if a.kind == "rally":
            friends = sum(1 for f in self.onboard(u.side)
                          if f.uid != u.uid and H.distance(f.cell, u.cell) == 1)
            dice = self._roll("rally", 2, unit=u.uid,
                              need=u.df + friends, df=u.df, friends=friends)
            ok = sum(dice) <= u.df + friends
            self._emit("rally", unit=u.uid, dice=dice, friends=friends,
                       need=u.df + friends, success=ok)
            if ok:
                u.face = FORMED
                self._emit("flip", unit=u.uid, reason="rally")
            self._finish_activation(u)
            return
        if a.kind == "move":
            entering = u.status == OFFBOARD
            self._apply_move(u, a.path)
            if s.winner:
                return
            if entering and self._maybe_bombard(u, None):
                return
            self._finish_activation(u)
            return
        if a.kind == "attack":
            self._do_attack(u, s.units[a.target], u.cell)
            return
        if a.kind == "move_attack":
            entering = u.status == OFFBOARD
            start = self._move_start(u, a.path)
            crossed = self._path_crossed_stream(start, a.path)
            self._apply_move(u, a.path)
            if s.winner:
                return
            if entering and self._maybe_bombard(u, a.target, crossed):
                return
            self._do_attack(u, s.units[a.target], u.cell,
                            move_crossed_stream=crossed)
            return
        raise IllegalAction(f"unknown kind {a.kind}")

    def _maybe_bombard(self, u: UnitState, attack_target: str | None,
                       crossed_stream: bool = False) -> bool:
        """杨元进场落地触发车营炮击（可选规则）。返回 True 表示进入炮击决策点。"""
        s = self.state
        if u.uid != "yangyuan" or not s.opts.get("bombard"):
            return False
        die = self._roll("bombard", 1, unit=u.uid)[0]
        s.bombard_shots = die // 2
        self._emit("bombard_roll", die=die, shots=s.bombard_shots)
        if s.bombard_shots <= 0:
            return False
        s.after_bombard = {"unit": u.uid, "attack_target": attack_target,
                           "crossed_stream": crossed_stream}
        s.phase = PH_BOMBARD
        s.side_to_move = MING
        return True

    def _do_attack(self, attacker: UnitState, defender: UnitState, frm,
                   move_crossed_stream: bool = False) -> None:
        s = self.state
        cb = self._resolve_attack(attacker, defender, frm,
                                  move_crossed_stream=move_crossed_stream)
        if s.winner:
            return
        if cb["win"]:
            s.combat = cb
            s.phase = PH_COMBAT
            s.side_to_move = defender.side
        else:
            self._finish_activation(attacker)

    def _apply_combat_choice(self, a: Action) -> None:
        s = self.state
        cb = s.combat
        d = s.units[cb["defender"]]
        att = s.units[cb["attacker"]]
        if a.choice == "flip":
            d.face = DISRUPTED
            self._emit("flip", unit=d.uid, reason="combat")
            s.combat = None
            if not s.winner:
                s.phase = PH_ACT
                self._finish_activation(att)
            return
        if a.choice == "eliminate":
            old = d.cell
            self._eliminate(d, "combat_disrupted")
            if s.winner:
                s.combat = None
                return
            # 守方阵亡后，攻方本次攻击者 + 未抵消侧翼友军可依次选择进占守方原格
            queue = [att.uid] + [c for c in cb["contributors"]]
            s.advance_queue = queue
            s.advance_cell = old
            s.phase = PH_ADVANCE
            s.side_to_move = att.side
            self._prune_advance()
            return
        if a.choice == "retreat":
            old = d.cell
            extra = D.is_hill(a.cell)
            self._set_cell(d, a.cell)
            self._emit("retreat", unit=d.uid, frm=list(old), to=list(a.cell))
            self._morale_shift(1 if d.side == MING else -1, "retreat")
            if extra and not s.winner:
                self._morale_shift(1 if d.side == MING else -1, "retreat_hill")
            if s.winner:
                s.combat = None
                return
            # 进占队列：进攻者 + 未抵消侧翼友军
            queue = [att.uid] + [c for c in cb["contributors"]]
            s.advance_queue = queue
            s.advance_cell = old
            s.phase = PH_ADVANCE
            s.side_to_move = att.side
            self._prune_advance()
            return
        raise IllegalAction(f"bad combat choice {a.choice}")

    def _prune_advance(self) -> None:
        """进占自动修剪：一格只能容一个单位，目标格被占（或已被前一个进占单位
        进入）后，队列里其余单位不可能再进占，引擎自动替它们跳过，不再逐个询问
        玩家；队列清空则结束进占阶段。"""
        s = self.state
        while s.phase == PH_ADVANCE and not s.winner and s.advance_queue:
            if self.unit_at(s.advance_cell) is None:
                s.side_to_move = s.units[s.advance_queue[0]].side
                return
            uid = s.advance_queue.pop(0)
            self._emit("advance_skip", unit=uid, reason="cell_occupied")
        if s.phase == PH_ADVANCE:
            att = s.units[s.combat["attacker"]]
            s.combat = None
            s.phase = PH_ACT
            self._finish_activation(att)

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
        # 按 UNIT_IDS 固定顺序重建（存档经 Godot Dictionary 往返键序会被打乱，
        # 而 legal_actions 依赖 units 插入序，必须规范化保证 obs 稳定）
        for uid in D.UNIT_IDS:
            ud = d["units"][uid]
            u = UnitState(uid=uid, side=ud["side"], face=ud["face"],
                          status=ud["status"],
                          cell=(int(ud["cell"][0]), int(ud["cell"][1]))
                               if ud["cell"] else None,
                          activated=ud["activated"], entered=ud["entered"])
            s.units[uid] = u
        g.state = s
        g._occ = g._rebuild_occ()
        g._legal_cache = None
        g.dice_hook = None
        g.events = [Event(e["kind"], {k: v for k, v in e.items() if k != "kind"})
                    for e in d["events"]]
        return g


class IllegalAction(ValueError):
    pass