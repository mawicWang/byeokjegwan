"""碧蹄馆 OpenSpiel 适配层：把规则引擎包装为 pyspiel 游戏 "python_bjg"。

设计要点
- 玩家映射：0=日军(JP)，1=明军(MING)；机会玩家=pyspiel.PlayerId.CHANCE。
- 显式机会节点：引擎全部掷骰经 dice_hook 外化。骰点只触发二元状态跳变，
  故聚合为精确概率的二值机会节点（天气 晴5/6雨1/6；战斗 胜p负1-p，p 按
  1d6 / 2d6取大 / 2d6取小 解析计算；重整 成功p失败1-p 按 2d6 和精确计数；
  炮击按弹数 0..3 聚合为 4 结果）。零概率结果直接过滤。
- 单个玩家动作可能链式触发多次掷骰（如杨元进场：炮击骰→战斗骰；重整→
  回合切换天气骰）。实现为"机会计数链"：先用探针骰试运行收集请求序列，
  每确认一个机会结果就重放一次，直到全部骰子落实才提交引擎状态。
- 动作空间：复用 rl/bjg_env.py 的固定全局动作表（N_ACTIONS=40392），
  非法动作由 legal_actions 掩码过滤，语义不随状态漂移。
- 观测：视角旋转（敌我互换+战意方向翻转），双方共用一个网络。
  board [30,6,9]（静态地形19 + 动态单位11）+ global [92]。
  终局状态不可取观测（OpenSpiel 约束），调用方须先判 is_terminal()。
- clone() 手动浅拷贝核心字段（不 deepcopy 事件流），供 MCTS 高频模拟。

用法
    import rl.bjg_spiel  # 注册游戏
    import pyspiel
    game = pyspiel.load_game("python_bjg")
    state = game.new_initial_state()
"""
from __future__ import annotations

import copy
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

import pyspiel  # noqa: E402

from bjg_core import Game, Action, data as D, hex as H  # noqa: E402
from bjg_core.state import (  # noqa: E402
    JP, MING, FORMED, DISRUPTED, ONBOARD, OFFBOARD, DEAD, CLEAR, RAIN,
    PH_SETUP, PH_BOMBARD, PH_ACT, PH_COMBAT, PH_ADVANCE, PH_OVER)

from rl.bjg_env import ACTIONS, ACTION_INDEX, N_ACTIONS, action_id  # noqa: E402

JsonDict = dict[str, Any]

_ROWS, _COLS = D.ROWS, D.COLS
_CELLS = [(r, c) for r in range(_ROWS) for c in range(_COLS)]
_CELL_IDX = {cell: i for i, cell in enumerate(_CELLS)}
_UNIT_IDS = list(D.UNIT_IDS)
_N_UNITS = len(_UNIT_IDS)
_PHASES = [PH_SETUP, PH_BOMBARD, PH_ACT, PH_COMBAT, PH_ADVANCE, PH_OVER]
_KEY_TARGETS = {"lirusong", "takakage", "ukita"}
_SIDES = (JP, MING)                    # player 0=JP, 1=MING
_SIDE_OF_PLAYER = {0: JP, 1: MING}
_PLAYER_OF_SIDE = {JP: 0, MING: 1}

# ---------------- 静态棋盘平面（预计算） ----------------
# 19 静态: hill, star, star_zone7, within2, bridge_cell,
#         stream_dir×6, bridge_dir×6, own_entry, enemy_entry
# 11 动态: own_formed, own_disrupted, enemy_formed, enemy_disrupted,
#         atk/3, df/9, activated, cavalry, fear, key_target, enemy_threat
#  3 后续决策(follow-up): combat_defender, advance_unit, advance_target
N_PLANES = 33
BOARD_SHAPE = (N_PLANES, _ROWS, _COLS)
# 全局 19 + 单位表 15×5(offboard_ready, dead, fear, onboard, formed)
N_GLOBAL = 19 + 5 * _N_UNITS
OBS_SHAPE = (N_PLANES * _ROWS * _COLS + N_GLOBAL,)

_STAR_RING6 = set(H.neighbors(D.STAR, _ROWS, _COLS)) | {D.STAR}

# board[29] 敌方威胁图预计算：
# 普通未激活敌军 = 原地攻击(邻1) ∪ 移动1格后攻击(邻2) → 半径2；
# 晴天骑兵奔袭 = 移动2格后攻击 → 半径3（雨天失去奔袭，退回半径2）。
# 保守上界：不模拟地形/路径阻挡，宁多标不漏标。
_THREAT_R2 = {cell: H.cells_within(cell, 2, _ROWS, _COLS) for cell in _CELLS}
_THREAT_R3 = {cell: H.cells_within(cell, 3, _ROWS, _COLS) for cell in _CELLS}
_STAR_WITHIN2 = set(H.cells_within(D.STAR, 2, _ROWS, _COLS))


def _build_static_planes() -> np.ndarray:
    """前 17 个静态平面（entry 两平面按视角在 set_from 时填）。"""
    p = np.zeros((19, _ROWS, _COLS), np.float32)
    for cell in _CELLS:
        r, c = cell
        if D.is_hill(cell):
            p[0, r, c] = 1.0
        if cell == D.STAR:
            p[1, r, c] = 1.0
        if cell in _STAR_RING6:
            p[2, r, c] = 1.0
        if cell in _STAR_WITHIN2:
            p[3, r, c] = 1.0
        has_bridge = False
        for nb in H.neighbors(cell, _ROWS, _COLS):
            d = H.neighbor_dir(cell, nb)   # 规范方向索引，与 HexConv gather 严格对齐
            if D.is_stream_edge(cell, nb):
                p[5 + d, r, c] = 1.0
            if D.is_bridge_edge(cell, nb):
                p[11 + d, r, c] = 1.0
                has_bridge = True
        if has_bridge:
            p[4, r, c] = 1.0
    return p


_STATIC = _build_static_planes()


def _verify_static_edge_planes():
    """H1 回归断言：溪流/桥方向平面必须落在 neighbor_dir 规范槽位。"""
    for cell in _CELLS:
        r, c = cell
        exp_s = np.zeros(6, np.float32)
        exp_b = np.zeros(6, np.float32)
        for nb in H.neighbors(cell, _ROWS, _COLS):
            d = H.neighbor_dir(cell, nb)
            exp_s[d] = float(bool(D.is_stream_edge(cell, nb)))
            exp_b[d] = float(bool(D.is_bridge_edge(cell, nb)))
        assert np.array_equal(_STATIC[5:11, r, c], exp_s), cell
        assert np.array_equal(_STATIC[11:17, r, c], exp_b), cell
    # 审计案例定点：(2,0)-(2,1) 溪流+石桥在 E(1)
    assert H.neighbor_dir((2, 0), (2, 1)) == 1
    assert _STATIC[5 + 1, 2, 0] == 1.0 and _STATIC[11 + 1, 2, 0] == 1.0


_verify_static_edge_planes()


def _entry_target_indices(side: str) -> list[int]:
    """入场可达首格索引：场内入场格标自身，场外半格（如 (5,-1)/(2,8)）标其场内邻格。"""
    idxs: set[int] = set()
    for c in D.ENTRY[side]:
        if c in _CELL_IDX:
            idxs.add(_CELL_IDX[c])
        else:
            for nb in H.neighbors(c, _ROWS, _COLS):
                if nb in _CELL_IDX:
                    idxs.add(_CELL_IDX[nb])
    return sorted(idxs)


_ENTRY_IDX = {side: _entry_target_indices(side) for side in _SIDES}

# 2d6 和的精确分布计数（sum -> 组合数 / 36）
_SUM2_COUNT = {s: sum(1 for a in range(1, 7) for b in range(1, 7)
                      if a + b == s) for s in range(2, 13)}
_RALLY_REP = {}   # need -> (success_dice, fail_dice) 代表骰（可为 None）
for _need in range(0, 16):
    _ok = next(((a, b) for a in range(1, 7) for b in range(1, 7)
                if a + b <= _need), None)
    _bad = next(((a, b) for a in range(1, 7) for b in range(1, 7)
                 if a + b > _need), None)
    _RALLY_REP[_need] = (_ok, _bad)


def _combat_win_prob(total: int, defense: int, terrain: str) -> float:
    """攻方获胜精确概率：die >= defense - total。"""
    need = defense - total
    if need <= 1:
        return 1.0
    if terrain == "advantage":          # 2d6 取大
        if need > 6:
            return 0.0
        return 1.0 - ((need - 1) / 6.0) ** 2
    if terrain == "disadvantage":       # 2d6 取小
        if need > 6:
            return 0.0
        return ((7 - need) / 6.0) ** 2
    if need > 6:                        # 1d6
        return 0.0
    return (7 - need) / 6.0


def _rally_success_prob(need: int) -> float:
    return sum(n for s, n in _SUM2_COUNT.items() if s <= need) / 36.0


def _chance_outcomes_for(kind: str, info: dict) -> list[tuple[int, float]]:
    """二值（炮击四值）机会结果，过滤零概率项，概率和=1。"""
    if kind == "weather":
        outs = [(0, 5.0 / 6.0), (1, 1.0 / 6.0)]      # 0=晴 1=雨
    elif kind == "combat":
        p = _combat_win_prob(info["total"], info["defense"], info["terrain"])
        outs = [(0, 1.0 - p), (1, p)]                 # 0=攻方败 1=攻方胜
    elif kind == "rally":
        p = _rally_success_prob(info["need"])
        outs = [(0, 1.0 - p), (1, p)]                 # 0=失败 1=成功
    elif kind == "bombard":
        outs = [(0, 1.0 / 6.0), (1, 2.0 / 6.0),
                (2, 2.0 / 6.0), (3, 1.0 / 6.0)]       # id=弹数
    else:
        raise ValueError(f"unknown dice kind {kind}")
    return [(a, float(p)) for a, p in outs if p > 0.0]


def _outcome_dice(kind: str, info: dict, outcome: int) -> list[int]:
    """机会结果 -> 一组满足该结果的代表骰值（引擎复算必然一致）。"""
    if kind == "weather":
        return [1, 1] if outcome == 1 else [1, 2]
    if kind == "combat":
        need = info["defense"] - info["total"]
        die = max(1, min(6, need if outcome == 1 else need - 1))
        return [die, die] if info["terrain"] != "none" else [die]
    if kind == "rally":
        ok, bad = _RALLY_REP[info["need"]]
        pair = ok if outcome == 1 else bad
        if pair is None:
            raise ValueError(f"impossible rally outcome {outcome}")
        return list(pair)
    if kind == "bombard":
        return [{0: 1, 1: 2, 2: 4, 3: 6}[outcome]]
    raise ValueError(f"unknown dice kind {kind}")


def _clone_engine(gm: Game) -> Game:
    """快速克隆引擎：浅拷贝核心可变字段；事件日志不拷贝（克隆仅供 MCTS）。"""
    g = Game.__new__(Game)
    g.rng = random.Random()
    g.rng.setstate(gm.rng.getstate())
    g.dice_hook = None
    s = gm.state
    ns = copy.copy(s)
    ns.units = {uid: copy.copy(u) for uid, u in s.units.items()}
    ns.activated = set(s.activated)
    ns.passed = set(s.passed)
    ns.advance_queue = list(s.advance_queue)
    ns.combat = dict(s.combat) if s.combat else None
    ns.after_bombard = dict(s.after_bombard) if s.after_bombard else None
    g.state = ns
    g.events = []   # M5：搜索不消费事件日志，置空省去随局增长的拷贝
    return g


_GAME_TYPE = pyspiel.GameType(
    short_name="python_bjg",
    long_name="Python Byeokjegwan (碧蹄馆 1593)",
    dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
    chance_mode=pyspiel.GameType.ChanceMode.EXPLICIT_STOCHASTIC,
    information=pyspiel.GameType.Information.PERFECT_INFORMATION,
    utility=pyspiel.GameType.Utility.ZERO_SUM,
    reward_model=pyspiel.GameType.RewardModel.TERMINAL,
    max_num_players=2,
    min_num_players=2,
    provides_information_state_string=True,
    provides_information_state_tensor=True,
    provides_observation_string=True,
    provides_observation_tensor=True,
    parameter_specification={"bombard": False})

_GAME_INFO = pyspiel.GameInfo(
    num_distinct_actions=N_ACTIONS,
    max_chance_outcomes=6,
    num_players=2,
    min_utility=-1.0,
    max_utility=1.0,
    utility_sum=0.0,
    max_game_length=2000)


class BjgGame(pyspiel.Game):
    """碧蹄馆 pyspiel 游戏。params: bombard(bool, 默认 False)。"""

    def __init__(self, params=None):
        super().__init__(_GAME_TYPE, _GAME_INFO, params or dict())
        self._opts = {"bombard": bool(self.get_parameters().get("bombard", False))}

    def new_initial_state(self, state=None):
        return BjgState(self, state=state)

    def make_py_observer(self, iig_obs_type=None, params=None):
        # 完美信息：任何观测类型都返回完整状态（视角旋转）
        return BjgObserver(params)

    def max_chance_outcomes(self):
        return 6


class BjgState(pyspiel.State):
    """内部持有规则引擎；掷骰全部外化为机会节点。"""

    def __init__(self, game: BjgGame, state: pyspiel.StateStruct | JsonDict | None = None):
        super().__init__(game)
        self._opts = game._opts
        self._pending = None        # {"action_id": int, "dice": [[int,...]]}
        self._chance_req = None     # (kind, n, info) 待决机会请求
        self._chance_cache = None
        self._legal_cache = None
        if state is None:
            self._gm = Game(0, opts=dict(self._opts))
        else:
            if isinstance(state, pyspiel.StateStruct):
                state = state.to_dict()
            self._gm = Game.deserialize(state["engine"])
            self._gm.dice_hook = None
            aid = state.get("pending_action", -1)
            if aid is not None and aid >= 0:
                self._pending = {"action_id": int(aid),
                                 "dice": [list(d) for d in state.get("pending_dice", [])]}
                self._resolve_pending()

    # ---------- 机会链核心 ----------
    def _resolve_pending(self):
        """用已确认骰+探针骰重放待决动作；遇到新骰请求则停为机会节点。"""
        trial = _clone_engine(self._gm)
        reqs: list[tuple[str, int, dict]] = []
        confirmed = self._pending["dice"]

        def hook(kind, n, info):
            i = len(reqs)
            reqs.append((kind, n, info))
            if i < len(confirmed):
                return list(confirmed[i])
            return [1] * n                      # 探针骰

        trial.dice_hook = hook
        trial.step(ACTIONS[self._pending["action_id"]])
        if len(reqs) > len(confirmed):
            self._chance_req = reqs[len(confirmed)]
            self._chance_cache = None
        else:
            trial.dice_hook = None
            self._gm = trial
            self._pending = None
            self._chance_req = None
        self._legal_cache = None

    # ---------- pyspiel.State API ----------
    def current_player(self):
        if self._gm.state.phase == PH_OVER:
            return pyspiel.PlayerId.TERMINAL
        if self._chance_req is not None:
            return pyspiel.PlayerId.CHANCE
        return _PLAYER_OF_SIDE[self._gm.state.side_to_move]

    def is_terminal(self):
        return self._gm.state.phase == PH_OVER

    def returns(self):
        w = self._gm.state.winner
        if w == JP:
            return [1.0, -1.0]
        if w == MING:
            return [-1.0, 1.0]
        return [0.0, 0.0]

    def _legal_actions(self, player):
        if self._legal_cache is None:
            self._legal_cache = sorted(action_id(a) for a in self._gm.legal_actions())
        return self._legal_cache

    def chance_outcomes(self):
        if self._chance_cache is None:
            kind, _n, info = self._chance_req
            self._chance_cache = _chance_outcomes_for(kind, info)
        return self._chance_cache

    def _apply_action(self, action):
        if self._chance_req is not None:
            kind, _n, info = self._chance_req
            valid = {a for a, _ in self.chance_outcomes()}
            if action not in valid:
                raise ValueError(f"illegal chance outcome {action}")
            self._pending["dice"].append(_outcome_dice(kind, info, action))
            self._resolve_pending()
        else:
            self._pending = {"action_id": int(action), "dice": []}
            self._resolve_pending()

    def clone(self):
        new = BjgState.__new__(BjgState)
        pyspiel.State.__init__(new, self.get_game())
        new._opts = self._opts
        new._gm = _clone_engine(self._gm)
        new._pending = ({"action_id": self._pending["action_id"],
                         "dice": [list(d) for d in self._pending["dice"]]}
                        if self._pending else None)
        new._chance_req = self._chance_req
        new._chance_cache = self._chance_cache
        new._legal_cache = self._legal_cache
        return new

    def _action_to_string(self, player, action):
        if player == pyspiel.PlayerId.CHANCE:
            kind = self._chance_req[0] if self._chance_req else "?"
            return f"chance({kind}={action})"
        a = ACTIONS[action]
        return (f"{a.kind}:{a.unit or ''}:{a.path or ''}:"
                f"{a.target or ''}:{a.cell or ''}:{a.choice or ''}")

    def __str__(self):
        s = self._gm.state
        lines = [f"turn={s.turn} weather={s.weather} morale={s.morale} "
                 f"phase={s.phase} side={s.side_to_move}"]
        if self._chance_req is not None:
            lines.append(f"chance pending: {self._chance_req[0]} "
                         f"outcomes={self.chance_outcomes()}")
        grid = [["." for _ in range(_COLS)] for _ in range(_ROWS)]
        for u in s.units.values():
            if u.status == ONBOARD and u.cell:
                ch = u.uid[0].upper()
                grid[u.cell[0]][u.cell[1]] = ch if u.side == JP else ch.lower()
        lines.extend("".join(row) for row in grid)
        return "\n".join(lines)

    # ---------- StateStruct / 序列化 ----------
    def _to_struct(self):
        return {
            "engine": self._gm.serialize(),
            "pending_action": self._pending["action_id"] if self._pending else -1,
            "pending_dice": self._pending["dice"] if self._pending else [],
        }

    def _action_to_struct(self, player, action):
        if player == pyspiel.PlayerId.CHANCE:
            return {"chance": int(action)}
        return ACTIONS[action].to_dict()

    def _struct_to_actions(self, action_dict):
        if "chance" in action_dict:
            return [int(action_dict["chance"])]
        return [action_id(Action.from_dict(action_dict))]

    def _to_observation_struct(self, player):
        obs = self.observation_tensor(player)
        return {"tensor": list(obs)}

    # ---------- 便捷访问（训练器/评估用） ----------
    @property
    def engine(self) -> Game:
        return self._gm

    def legal_action_objects(self) -> list[Action]:
        return self._gm.legal_actions()


class BjgObserver:
    """视角旋转观测器：board[30,6,9] + global[92]，双方共用一套特征语义。"""

    def __init__(self, params=None):
        if params:
            raise ValueError(f"Observation parameters not supported; passed {params}")
        self.tensor = np.zeros(OBS_SHAPE[0], np.float32)
        n_board = N_PLANES * _ROWS * _COLS
        self.dict = {
            "board": self.tensor[:n_board].reshape(BOARD_SHAPE),
            "global": self.tensor[n_board:],
        }

    def set_from(self, state, player):
        pov = _SIDE_OF_PLAYER.get(player, JP)   # chance/未知视角默认 JP
        enemy = MING if pov == JP else JP
        gm = state.engine
        s = gm.state
        board = self.dict["board"]
        board.fill(0.0)
        board[:17] = _STATIC[:17]
        for idx in _ENTRY_IDX[pov]:
            board[17].flat[idx] = 1.0
        for idx in _ENTRY_IDX[enemy]:
            board[18].flat[idx] = 1.0
        # 动态单位平面
        for u in s.units.values():
            if u.status != ONBOARD or u.cell is None:
                continue
            r, c = u.cell
            own = u.side == pov
            formed = u.face == FORMED
            if own:
                board[19 if formed else 20, r, c] = 1.0
            else:
                board[21 if formed else 22, r, c] = 1.0
            board[23, r, c] = u.atk / 3.0
            board[24, r, c] = u.df / 9.0
            board[25, r, c] = 1.0 if u.activated else 0.0
            board[26, r, c] = 1.0 if u.spec["cavalry"] else 0.0
            board[27, r, c] = 1.0 if gm._fear(u) else 0.0
            board[28, r, c] = 1.0 if u.uid in _KEY_TARGETS else 0.0
        # board[29]：敌方下回合可攻击威胁图。未激活且无畏战锁定的敌军，
        # 普通半径2（移动1+攻击1），晴天骑兵半径3（奔袭2+攻击1）。
        for u in s.units.values():
            if (u.side != enemy or u.status != ONBOARD or u.cell is None
                    or u.activated or gm._fear(u)):
                continue
            raid = u.spec["cavalry"] and s.weather == CLEAR
            for cell in (_THREAT_R3 if raid else _THREAT_R2)[u.cell]:
                board[29, cell[0], cell[1]] = 1.0
        # 后续决策(follow-up)空间平面：让网络精确看到 combat 守方与 advance 单位/目标格
        if s.phase == PH_COMBAT and s.combat is not None:
            du = s.units.get(s.combat["defender"])
            if du is not None and du.cell is not None:
                board[30, du.cell[0], du.cell[1]] = 1.0
        if s.phase == PH_ADVANCE:
            if s.advance_queue:
                au = s.units.get(s.advance_queue[0])
                if au is not None and au.cell is not None:
                    board[31, au.cell[0], au.cell[1]] = 1.0
            if s.advance_cell is not None:
                board[32, s.advance_cell[0], s.advance_cell[1]] = 1.0
        # 全局向量（按 pov 视角旋转）
        g = self.dict["global"]
        g.fill(0.0)
        g[0] = s.turn / 8.0
        g[1] = 1.0 if s.weather == CLEAR else 0.0
        g[2] = ((s.morale - 1) / 7.0 if pov == JP else (8 - s.morale) / 7.0)
        g[3 + _PHASES.index(s.phase)] = 1.0
        g[9] = 1.0 if pov == JP else 0.0
        g[10] = ((_UNIT_IDS.index(s.advance_queue[0]) + 1) / _N_UNITS
                 if s.advance_queue else 0.0)
        g[11] = len(s.advance_queue) / 3.0
        g[12] = sum(1 for u in s.units.values()
                    if u.side == pov and u.status == OFFBOARD
                    and u.spec["entry"] <= s.turn) / 6.0
        g[13] = sum(1 for u in s.units.values()
                    if u.side == enemy and u.status == OFFBOARD
                    and u.spec["entry"] <= s.turn) / 6.0
        g[14] = sum(1 for c in D.ENTRY[pov] if gm.unit_at(c) is None) / len(D.ENTRY[pov])
        g[15] = sum(1 for c in D.ENTRY[enemy] if gm.unit_at(c) is None) / len(D.ENTRY[enemy])
        g[16] = s.bombard_shots / 3.0
        g[17] = 1.0 if pov in s.passed else 0.0
        g[18] = 1.0 if enemy in s.passed else 0.0
        off = 19
        for uid in _UNIT_IDS:
            u = s.units[uid]
            g[off + 0] = 1.0 if (u.status == OFFBOARD
                                 and u.spec["entry"] <= s.turn) else 0.0
            g[off + 1] = 1.0 if u.status == DEAD else 0.0
            g[off + 2] = 1.0 if gm._fear(u) else 0.0
            g[off + 3] = 1.0 if u.status == ONBOARD else 0.0
            g[off + 4] = 1.0 if u.face == FORMED else 0.0
            off += 5

    def string_from(self, state, player):
        return f"[pov={_SIDE_OF_PLAYER.get(player, JP)}]\n{state}"


# ---------------- 基线 Bot ----------------
class BjgRandomBot(pyspiel.Bot):
    """均匀随机基线。"""

    def __init__(self, player_id, rng=None):
        pyspiel.Bot.__init__(self)
        self._player_id = player_id
        self._rng = rng or np.random.RandomState()

    def restart_at(self, state):
        pass

    def player_id(self):
        return self._player_id

    def step(self, state):
        legal = state.legal_actions(self._player_id)
        if not legal:
            return pyspiel.INVALID_ACTION
        return int(self._rng.choice(legal))


class BjgHeuristicBot(pyspiel.Bot):
    """启发式基线：包装 rl/agents.py 的 HeuristicAgent。"""

    def __init__(self, player_id, seed=None):
        pyspiel.Bot.__init__(self)
        from rl.agents import HeuristicAgent
        self._player_id = player_id
        self._agent = HeuristicAgent(seed)

    def restart_at(self, state):
        pass

    def player_id(self):
        return self._player_id

    def step(self, state):
        legal = state.legal_action_objects()
        if not legal:
            return pyspiel.INVALID_ACTION
        side = _SIDE_OF_PLAYER[self._player_id]
        a = self._agent.choose(legal, side, state.engine)
        return action_id(a)


def load_game(bombard: bool = False):
    """便捷加载（自动完成注册）。"""
    return pyspiel.load_game("python_bjg", {"bombard": bombard})


# 注册游戏
pyspiel.register_game(_GAME_TYPE, BjgGame)