"""碧蹄馆核心引擎全面规则校验与不变量测试。

严格对照 docs/规则规格.md 逐条验证。
运行：python3.13 -m pytest core/tests -v
"""
from __future__ import annotations

import json
import random
import sys
from collections import deque
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bjg_core import Game, Action, IllegalAction, hex as H, data as D
from bjg_core.state import (
    PH_ACT, PH_ADVANCE, PH_BOMBARD, PH_COMBAT, PH_OVER, PH_SETUP,
    FORMED, DISRUPTED, OFFBOARD, ONBOARD, DEAD, MING, JP, CLEAR, RAIN,
)


# ---------- 辅助工具 ----------
def make_game(turn=1, morale=5, weather=CLEAR, phase=PH_ACT, side=JP,
              opts=None, dice_seq=None) -> Game:
    g = Game(0, opts=opts)
    s = g.state
    s.turn, s.morale, s.weather, s.phase, s.side_to_move = turn, morale, weather, phase, side
    s.activated = set()
    s.passed = set()
    for u in s.units.values():
        u.status, u.cell, u.face, u.activated, u.entered = OFFBOARD, None, FORMED, False, False
    g._occ = None
    g._legal_cache = None
    if dice_seq is not None:
        it = iter(dice_seq)
        def hook(kind, n, info):
            return [next(it) for _ in range(n)]
        g.dice_hook = hook
    return g


def put(g: Game, uid: str, cell: tuple[int, int], face: str = FORMED,
        activated: bool = False):
    u = g.state.units[uid]
    u.status = ONBOARD
    u.face = face
    u.activated = activated
    u.entered = True
    g._set_cell(u, tuple(cell))
    g._legal_cache = None
    return u


# ======================================================================
# 1. 附录：全部 15 枚部队算子属性表校验
# ======================================================================
def test_unit_specs_match_rules_spec():
    expected = {
        # uid: (side, entry, cavalry, f_atk, f_def, d_atk, d_def, shake)
        "zhadashou":   (MING, 0, True,  2, 8, 2, 7, None),
        "lirubai":     (MING, 1, True,  3, 8, 2, 7, None),
        "lirumei":     (MING, 1, True,  2, 7, 1, 6, None),
        "zhangshijue": (MING, 1, True,  2, 7, 1, 6, None),
        "lirusong":    (MING, 2, True,  3, 8, 2, 8, None),
        "yangyuan":    (MING, 5, False, 3, 8, 2, 9, None),
        "tachibana":   (JP,   0, False, 3, 8, 1, 9, None),
        "kuroda":      (JP,   1, False, 3, 7, 2, 7, 2),
        "takakage":    (JP,   2, False, 2, 7, 1, 6, 2),
        "hidekane":    (JP,   2, False, 2, 7, 1, 6, None),
        "inoue":       (JP,   2, False, 2, 6, 1, 6, None),
        "awaya":       (JP,   2, False, 2, 6, 1, 5, None),
        "kikkawa":     (JP,   3, False, 2, 7, 2, 6, None),
        "ishida":      (JP,   4, False, 1, 7, 1, 6, 3),
        "ukita":       (JP,   5, False, 2, 8, 1, 7, 3),
    }
    assert set(D.UNITS.keys()) == set(expected.keys())
    assert len(D.UNIT_IDS) == 15
    for uid, (side, entry, cav, fa, fd, da, dd, shake) in expected.items():
        u = D.UNITS[uid]
        assert (u["side"], u["entry"], u["cavalry"],
                u["f_atk"], u["f_def"], u["d_atk"], u["d_def"], u["shake"]) == (
            side, entry, cav, fa, fd, da, dd, shake
        ), f"mismatch on {uid}"


def test_initial_setup_and_opts_not_mutated():
    opts = {"bombard": True}
    g = Game(seed=123, opts=opts)
    g.state.opts["extra"] = 1
    assert "extra" not in opts  # 外部 dict 不应被修改
    assert g.state.phase == PH_SETUP
    assert g.state.morale == 5
    assert g.state.turn == 1
    assert g.state.weather == CLEAR
    assert g.state.side_to_move == JP
    assert g.state.units["zhadashou"].status == ONBOARD
    assert g.state.units["zhadashou"].cell == (2, 2)
    assert g.state.units["zhadashou"].face == FORMED
    assert g.state.units["tachibana"].status == ONBOARD
    assert g.state.units["tachibana"].cell is None
    for uid, u in g.state.units.items():
        if uid not in ("zhadashou", "tachibana"):
            assert u.status == OFFBOARD and u.cell is None and u.face == FORMED
    setup_acts = g.legal_actions()
    assert {a.cell for a in setup_acts} == {(1, 1), (1, 2)}
    assert all(a.kind == "setup" for a in setup_acts)


# ======================================================================
# 2. 六角格几何与距离穷举不变量
# ======================================================================
def test_hex_geometry_exhaustive():
    cells = D.ALL_CELLS
    assert len(cells) == D.ROWS * D.COLS == 48
    pixel_center = H.make_pixel_fn(D.TERRAIN["pixel"])

    for a in cells:
        nbs = H.neighbors(a, D.ROWS, D.COLS)
        assert list(H.neighbors_cached(a, D.ROWS, D.COLS)) == nbs
        assert len(nbs) == len(set(nbs))
        for b in nbs:
            assert a in H.neighbors(b, D.ROWS, D.COLS), f"asymmetric {a} <-> {b}"
            assert H.distance(a, b) == 1
            d = H.neighbor_dir(a, b)
            assert d is not None
        assert [(d, nb) for d, nb in H.neighbors_with_dirs(a, D.ROWS, D.COLS)] == [
            (H.neighbor_dir(a, nb), nb) for nb in nbs
        ]
        # 撤退方向几何校验：日军严格向左(x减小)，明军严格向右(x增大)
        ax, _ = pixel_center(a)
        for d, nb in H.neighbors_with_dirs(a, D.ROWS, D.COLS):
            bx, _ = pixel_center(nb)
            if d in H.RETREAT_DIRS[JP]:
                assert bx < ax, f"JP retreat {a}->{nb} not left"
            else:
                assert d in H.RETREAT_DIRS[MING]
                assert bx > ax, f"MING retreat {a}->{nb} not right"

    # BFS 最短路 == hex.distance（全部 54x54 对）
    for src in cells:
        dist_bfs = {src: 0}
        q = deque([src])
        while q:
            cur = q.popleft()
            for nb in H.neighbors(cur, D.ROWS, D.COLS):
                if nb not in dist_bfs:
                    dist_bfs[nb] = dist_bfs[cur] + 1
                    q.append(nb)
        for dst in cells:
            assert H.distance(src, dst) == dist_bfs[dst], f"dist mismatch {src}->{dst}"


# ======================================================================
# 3. 回合流程：天气判定、先手判定（含勘误1）、增援表
# ======================================================================
def test_weather_and_first_player_rules():
    # 第 1 回合固定晴天且日军强制先手（即使战意=5）
    g = Game(0)
    g.step(Action("setup", cell=(1, 2)))
    assert g.state.turn == 1
    assert g.state.weather == CLEAR
    assert g.state.side_to_move == JP

    # 第 2 回合起：双骰同点 -> 雨天，不同点 -> 晴天
    g_rain = make_game(turn=2, morale=5, dice_seq=[4, 4])
    put(g_rain, "zhadashou", (2, 2))
    put(g_rain, "tachibana", (1, 2))
    g_rain._begin_turn()
    assert g_rain.state.weather == RAIN
    assert g_rain.state.side_to_move == MING  # morale=5 -> 明军先手

    g_clear = make_game(turn=2, morale=4, dice_seq=[2, 5])
    put(g_clear, "zhadashou", (2, 2))
    put(g_clear, "tachibana", (1, 2))
    g_clear._begin_turn()
    assert g_clear.state.weather == CLEAR
    assert g_clear.state.side_to_move == JP  # morale=4 -> 日军先手

    # 边界测试 morale=1..8 的先手归属（第2回合起）
    for m in range(1, 9):
        gm = make_game(turn=3, morale=m)
        assert gm._first_player() == (JP if m <= 4 else MING)


def test_reinforcement_schedule_all_8_turns():
    expected = {
        1: {"lirubai", "lirumei", "zhangshijue", "kuroda"},
        2: {"lirusong", "takakage", "hidekane", "inoue", "awaya"},
        3: {"kikkawa"},
        4: {"ishida"},
        5: {"yangyuan", "ukita"},
        6: set(),
        7: set(),
        8: set(),
    }
    for t, want in expected.items():
        g = make_game(turn=t, dice_seq=[1, 2])
        put(g, "zhadashou", (2, 2))
        put(g, "tachibana", (1, 2))
        g._begin_turn()
        evs = [e for e in g.events if e.kind == "reinforce" and e.payload["turn"] == t]
        got = set(evs[-1].payload["units"]) if evs else set()
        assert got == want, f"turn {t} reinforcement mismatch"


# ======================================================================
# 4. 移动与山丘地形效果（含 2 步多地形组合 & 扣士气致胜立即终局）
# ======================================================================
def test_hill_movement_two_step_combinations():
    # 平地 -> 山丘 -> 平地：列阵翻散乱
    g = make_game(side=MING)
    u = put(g, "lirumei", (2, 1), FORMED)
    g._apply_move(u, [(1, 1), (2, 2)])
    assert u.cell == (2, 2) and u.face == DISRUPTED and g.state.morale == 5

    # 山丘 -> 平地 -> 山丘：散乱上山扣士气
    g2 = make_game(side=JP, morale=5)
    u2 = put(g2, "kuroda", (1, 1), DISRUPTED)
    g2._apply_move(u2, [(2, 2), (3, 1)])  # 小丸山 -> 黄星平地 -> 望客岘山丘
    assert u2.cell == (3, 1) and u2.face == DISRUPTED and g2.state.morale == 4

    # 平地 -> 山丘 -> 相邻山丘：散乱只扣 1 次士气（山丘->山丘无效果）
    g3 = make_game(side=JP, morale=5)
    u3 = put(g3, "kuroda", (2, 2), DISRUPTED)
    g3._apply_move(u3, [(1, 1), (1, 2)])
    assert u3.cell == (1, 2) and g3.state.morale == 4

    # 平地 -> 山丘 -> 相邻山丘：列阵只在第 1 步翻面，第 2 步不扣士气
    g4 = make_game(side=JP, morale=5)
    u4 = put(g4, "kuroda", (2, 2), FORMED)
    g4._apply_move(u4, [(1, 1), (1, 2)])
    assert u4.cell == (1, 2) and u4.face == DISRUPTED and g4.state.morale == 5


def test_hill_move_morale_triggers_immediate_victory_no_attack_after():
    # BUG #4 回归：散乱单位 move_attack 上山扣士气直接触发立即胜利，不得继续掷骰攻击
    g = make_game(turn=2, morale=1, side=JP, dice_seq=[6])
    put(g, "kuroda", (2, 2), DISRUPTED)
    put(g, "zhadashou", (1, 2), FORMED)
    evs = g.step(Action("move_attack", unit="kuroda", path=[(1, 1)], target="zhadashou"))
    assert g.state.winner == MING
    assert g.state.win_reason == "morale_below_1"
    assert g.state.phase == PH_OVER
    assert not any(e.kind == "combat" for e in evs)
    assert evs[-1].kind == "game_over"


def test_pure_move_across_stream_no_penalty():
    # (2,0) -> (3,0) 均为平地且跨越非石桥溪流：纯移动无惩罚
    g = make_game(side=JP, morale=5)
    u = put(g, "kuroda", (2, 0), FORMED)
    put(g, "zhadashou", (5, 7))
    g.step(Action("move", unit="kuroda", path=[(3, 0)]))
    assert u.cell == (3, 0) and u.face == FORMED and g.state.morale == 5


# ======================================================================
# 5. 溪流与石桥惩罚（含官方示例1 完整 move_attack 流程 — BUG #6 回归）
# ======================================================================
def test_official_example_1_full_move_attack_stream_and_hill():
    # 规则书第 11 页官方示例 1：
    # 黑田列阵在溪流对岸 (0,1) -> 行军登小丸山 (1,1) 并翻面 (d_atk=2)，
    # 过溪流 (0,1)-(1,1) 发动攻击 (-1 -> 1)，立花在 (1,2) 提供侧翼 (+1 -> 总攻2)，
    # 山上打山下地形优势掷 2 骰 [5, 1] 取大 5，2+5=7 >= 查大受散乱防 7 -> 守方败！
    g = make_game(turn=2, morale=5, side=JP, dice_seq=[5, 1])
    put(g, "kuroda", (0, 1), FORMED)
    put(g, "tachibana", (1, 2), FORMED)
    put(g, "zhadashou", (2, 2), DISRUPTED)

    evs = g.step(Action("move_attack", unit="kuroda", path=[(1, 1)], target="zhadashou"))
    assert g.state.units["kuroda"].face == DISRUPTED
    cb_ev = [e for e in evs if e.kind == "combat"][0]
    assert cb_ev.payload["base"] == 2
    assert cb_ev.payload["flank"] == 1
    assert cb_ev.payload["stream"] is True
    assert cb_ev.payload["total"] == 2
    assert cb_ev.payload["terrain"] == "advantage"
    assert cb_ev.payload["die"] == 5
    assert cb_ev.payload["attacker_win"] is True
    assert g.state.phase == PH_COMBAT
    assert g.state.side_to_move == MING


def test_move_attack_across_bridge_ignores_stream():
    # (2,0) -> (2,1) 是大石桥，无视溪流惩罚
    g = make_game(turn=2, morale=5, side=JP, dice_seq=[4])
    put(g, "kuroda", (2, 0), FORMED)
    put(g, "zhadashou", (2, 2), FORMED)
    evs = g.step(Action("move_attack", unit="kuroda", path=[(2, 1)], target="zhadashou"))
    cb_ev = [e for e in evs if e.kind == "combat"][0]
    assert cb_ev.payload["stream"] is False
    assert cb_ev.payload["total"] == 3


def test_cavalry_2step_move_attack_stream_penalty():
    # 明军骑兵晴天 2 格奔袭跨溪：(2,2) -> (1,1) -> (0,1) 跨溪，攻 (0,0)
    g = make_game(turn=2, morale=5, weather=CLEAR, side=MING, dice_seq=[6])
    put(g, "lirubai", (2, 2), FORMED)  # 上 (1,1) 翻散乱 d_atk=2，再跨溪 (1,1)-(0,1) -> -1 -> total=1
    put(g, "kuroda", (0, 0), FORMED)
    evs = g.step(Action("move_attack", unit="lirubai", path=[(1, 1), (0, 1)], target="kuroda"))
    cb_ev = [e for e in evs if e.kind == "combat"][0]
    assert cb_ev.payload["base"] == 2
    assert cb_ev.payload["stream"] is True
    assert cb_ev.payload["total"] == 1


def test_stream_penalty_capped_at_1_even_if_move_and_attack_both_cross():
    # (0,1) -> (0,2) 跨溪，再攻 (0,3) 也跨溪，均为平地：只扣 1 点，不扣 2 点
    g = make_game(turn=2, morale=5, side=JP, dice_seq=[6])
    put(g, "kuroda", (0, 1), FORMED)  # f_atk=3
    put(g, "zhadashou", (0, 3), FORMED)
    evs = g.step(Action("move_attack", unit="kuroda", path=[(0, 2)], target="zhadashou"))
    cb_ev = [e for e in evs if e.kind == "combat"][0]
    assert cb_ev.payload["stream"] is True
    assert cb_ev.payload["total"] == 2


# ======================================================================
# 6. 战斗结算：地形优势/劣势、平局归攻方、侧翼与抵消
# ======================================================================
def test_combat_terrain_disadvantage_and_exact_tie():
    # 平地攻山丘：掷 2 取小
    g = make_game(turn=2, side=MING, dice_seq=[6, 2])
    put(g, "lirubai", (2, 2), FORMED)        # 平地 f_atk=3
    put(g, "tachibana", (1, 2), FORMED)      # 山丘 f_def=8
    evs = g.step(Action("attack", unit="lirubai", target="tachibana"))
    cb_ev = [e for e in evs if e.kind == "combat"][0]
    assert cb_ev.payload["terrain"] == "disadvantage"
    assert cb_ev.payload["die"] == 2
    assert cb_ev.payload["attacker_win"] is False  # 3+2=5 < 8
    assert g.state.phase == PH_ACT
    assert g.state.units["lirubai"].activated is True

    # 精确相等 total + die == df -> 攻方胜
    g2 = make_game(turn=2, side=MING, dice_seq=[5, 6])
    put(g2, "lirubai", (2, 2), FORMED)       # 平地 f_atk=3
    put(g2, "tachibana", (1, 2), FORMED)     # 山丘 f_def=8; 取小 5 -> 3+5=8 >= 8
    evs2 = g2.step(Action("attack", unit="lirubai", target="tachibana"))
    assert [e for e in evs2 if e.kind == "combat"][0].payload["attacker_win"] is True
    assert g2.state.phase == PH_COMBAT


def test_flank_multiple_and_outside_ring_does_not_negate():
    # odd-r 下守方在 (2,4)，环6 = {(2,3),(2,5),(1,3),(1,4),(3,3),(3,4)}
    g = make_game(side=MING)
    put(g, "zhangshijue", (2, 3))  # 攻方
    put(g, "lirubai", (1, 3))      # 攻方友军1（环内 NW）
    put(g, "lirumei", (3, 3))      # 攻方友军2（环内 SW）
    put(g, "tachibana", (2, 4))    # 守方
    put(g, "kuroda", (0, 3))       # 守方友军邻 (1,3)，但不在 (2,4) 环内 -> 不得抵消！
    bonus, contrib = g._flank_bonus(g.state.units["zhangshijue"], g.state.units["tachibana"])
    assert bonus == 2 and set(contrib) == {"lirubai", "lirumei"}

    # 将黑田移入环内 (2,5)，与 (1,4)/(3,4) 相邻但与 (1,3)/(3,3) 不相邻 -> 仍不抵消
    put(g, "kuroda", (2, 5))
    bonus2, contrib2 = g._flank_bonus(g.state.units["zhangshijue"], g.state.units["tachibana"])
    assert bonus2 == 2 and set(contrib2) == {"lirubai", "lirumei"}

    # 单个环内守方友军 (2,5) 可同时抵消其两侧的两个环内攻方友军 (1,4)/(3,4)
    put(g, "zhadashou", (1, 4))    # 环内，邻 (2,5)
    put(g, "lirusong", (3, 4))     # 环内，邻 (2,5)
    bonus3, contrib3 = g._flank_bonus(g.state.units["zhangshijue"], g.state.units["tachibana"])
    assert bonus3 == 2 and set(contrib3) == {"lirubai", "lirumei"}


# ======================================================================
# 7. 败方决策 & 撤退 & 阵亡后进占（BUG #1 & BUG #2 回归）
# ======================================================================
def test_formed_defender_cannot_choose_eliminate():
    # BUG #2 回归：列阵面守方只能翻面或撤退，不得直接阵亡
    g = make_game(turn=2, weather=CLEAR, side=MING, dice_seq=[6])
    put(g, "lirubai", (2, 3), FORMED)
    put(g, "takakage", (2, 4), FORMED)  # 列阵防7；3+6=9 >= 7
    g.step(Action("attack", unit="lirubai", target="takakage"))
    assert g.state.phase == PH_COMBAT
    choices = {a.choice for a in g.legal_actions()}
    assert "flip" in choices
    assert "retreat" in choices
    assert "eliminate" not in choices
    with pytest.raises(IllegalAction):
        g.step(Action("combat", choice="eliminate"))

    # 雨天列阵面守方：只能 flip
    g2 = make_game(turn=2, weather=RAIN, side=MING, dice_seq=[6])
    put(g2, "lirubai", (2, 3), FORMED)
    put(g2, "takakage", (2, 4), FORMED)
    g2.step(Action("attack", unit="lirubai", target="takakage"))
    assert g2.legal_actions() == [Action("combat", choice="flip")]


def test_disrupted_defender_cannot_flip_only_eliminate_or_retreat():
    g = make_game(turn=2, weather=RAIN, side=MING, dice_seq=[6])
    put(g, "lirubai", (2, 3), FORMED)
    put(g, "kuroda", (2, 4), DISRUPTED)
    g.step(Action("attack", unit="lirubai", target="kuroda"))
    assert g.legal_actions() == [Action("combat", choice="eliminate")]


def test_official_example_2_eliminate_allows_advance_only_unnegated():
    # BUG #1 回归 & 官方示例 2 完整流程：
    # odd-r 下张世爵 (2,3) 攻散乱立花 (2,4)，李如柏 (1,3) 侧翼，查大受 (3,3) 被环内黑田 (3,4) 牵制。
    # 立花阵亡后进入 PH_ADVANCE，仅张世爵和李如柏可进占，查大受不得进占！
    g = make_game(turn=2, weather=RAIN, side=MING, dice_seq=[6])
    put(g, "zhangshijue", (2, 3), FORMED)   # f_atk=2
    put(g, "lirubai", (1, 3), FORMED)       # 侧翼 +1 -> total=3
    put(g, "zhadashou", (3, 3), FORMED)     # 被 (3,4) 黑田牵制
    put(g, "kuroda", (3, 4), FORMED)
    put(g, "tachibana", (2, 4), DISRUPTED)  # d_def=9; 3+6=9 >= 9

    g.step(Action("attack", unit="zhangshijue", target="tachibana"))
    assert g.state.phase == PH_COMBAT
    g.step(Action("combat", choice="eliminate"))
    assert g.state.units["tachibana"].status == DEAD
    assert g.state.phase == PH_ADVANCE
    assert g.state.side_to_move == MING
    assert g.state.advance_cell == (2, 4)
    assert g.state.advance_queue == ["zhangshijue", "lirubai"]

    # 张世爵放弃进占 -> 轮到李如柏进占
    g.step(Action("advance_skip", unit="zhangshijue"))
    assert g.state.phase == PH_ADVANCE
    assert g.state.advance_queue == ["lirubai"]
    g.step(Action("advance", unit="lirubai", cell=(2, 4)))
    assert g.state.units["lirubai"].cell == (2, 4)
    assert g.state.phase == PH_ACT
    assert g.state.units["zhangshijue"].activated is True


def test_eliminate_key_general_ends_game_without_advance():
    g = make_game(turn=2, weather=RAIN, side=MING, dice_seq=[6])
    put(g, "lirubai", (2, 3), FORMED)
    put(g, "takakage", (2, 4), DISRUPTED)
    g.step(Action("attack", unit="lirubai", target="takakage"))
    evs = g.step(Action("combat", choice="eliminate"))
    assert g.state.winner == MING and g.state.win_reason == "takakage_dead"
    assert g.state.phase == PH_OVER
    assert evs[-1].kind == "game_over"


def test_flip_does_not_trigger_advance():
    g = make_game(turn=2, weather=RAIN, side=MING, dice_seq=[6])
    put(g, "lirubai", (2, 3), FORMED)
    put(g, "kuroda", (2, 4), FORMED)
    g.step(Action("attack", unit="lirubai", target="kuroda"))
    g.step(Action("combat", choice="flip"))
    assert g.state.units["kuroda"].face == DISRUPTED
    assert g.state.units["kuroda"].cell == (2, 4)
    assert g.state.phase == PH_ACT


def test_retreat_hill_double_morale_and_event_order():
    # odd-r 下日军从 (2,2) 向 NW 退入小丸山 (1,1)：总计士气 -2（先 -1 再 -1）
    g = make_game(turn=2, morale=5, weather=CLEAR, side=MING, dice_seq=[6])
    put(g, "lirubai", (2, 3), FORMED)
    put(g, "kuroda", (2, 2), FORMED)
    g.step(Action("attack", unit="lirubai", target="kuroda"))
    evs = g.step(Action("combat", choice="retreat", cell=(1, 1)))
    assert g.state.units["kuroda"].cell == (1, 1)
    assert g.state.units["kuroda"].face == FORMED  # 撤退上山不翻面，改扣额外士气
    assert g.state.morale == 3
    kinds = [e.kind for e in evs]
    assert kinds.index("retreat") < kinds.index("morale")

    # 撤退扣士气触发终局时，game_over 必须是最后一个事件
    g2 = make_game(turn=2, morale=1, weather=CLEAR, side=MING, dice_seq=[6])
    put(g2, "lirubai", (2, 3), FORMED)
    put(g2, "kuroda", (2, 2), FORMED)
    g2.step(Action("attack", unit="lirubai", target="kuroda"))
    evs2 = g2.step(Action("combat", choice="retreat", cell=(1, 1)))
    assert g2.state.winner == MING and g2.state.phase == PH_OVER
    assert evs2[-1].kind == "game_over"


def test_advance_onto_hill_flips_or_drops_morale():
    # 列阵单位进占山丘 -> 翻散乱
    g = make_game(turn=2, morale=5, weather=RAIN, side=MING, dice_seq=[6, 6])
    put(g, "lirubai", (2, 2), FORMED)
    put(g, "kuroda", (1, 2), DISRUPTED)
    g.step(Action("attack", unit="lirubai", target="kuroda"))
    g.step(Action("combat", choice="eliminate"))
    g.step(Action("advance", unit="lirubai", cell=(1, 2)))
    assert g.state.units["lirubai"].cell == (1, 2)
    assert g.state.units["lirubai"].face == DISRUPTED
    assert g.state.morale == 5

    # 散乱单位进占山丘 -> 士气 -1（明军 -> morale+1），若超 8 立即终局
    g2 = make_game(turn=2, morale=8, weather=RAIN, side=MING, dice_seq=[6, 6])
    put(g2, "lirubai", (2, 2), DISRUPTED)
    put(g2, "kuroda", (1, 2), DISRUPTED)
    g2.step(Action("attack", unit="lirubai", target="kuroda"))
    g2.step(Action("combat", choice="eliminate"))
    evs = g2.step(Action("advance", unit="lirubai", cell=(1, 2)))
    assert g2.state.winner == JP and g2.state.win_reason == "morale_above_8"
    assert g2.state.phase == PH_OVER
    assert evs[-1].kind == "game_over"


# ======================================================================
# 8. 重整（官方示例 + 相邻敌军无影响）
# ======================================================================
def test_rally_official_example_and_enemy_no_effect():
    # 李如柏散乱防 7 + 2 友军 = 9；相邻敌军不影响
    g = make_game(turn=2, side=MING, dice_seq=[4, 5])  # 4+5=9 <= 9 成功
    u = put(g, "lirubai", (2, 4), DISRUPTED)
    put(g, "zhangshijue", (2, 3))
    put(g, "zhadashou", (1, 4))
    put(g, "kuroda", (2, 5))  # 相邻敌军，不影响
    g.step(Action("rally", unit="lirubai"))
    assert u.face == FORMED

    g2 = make_game(turn=2, side=MING, dice_seq=[5, 5])  # 5+5=10 > 9 失败
    u2 = put(g2, "lirubai", (2, 4), DISRUPTED)
    put(g2, "zhangshijue", (2, 3))
    put(g2, "zhadashou", (1, 4))
    put(g2, "kuroda", (2, 5))
    g2.step(Action("rally", unit="lirubai"))
    assert u2.face == DISRUPTED


# ======================================================================
# 9. 结束阶段（勘误2 黄星检查）& 第 8 回合终局判定
# ======================================================================
def test_end_phase_star_errata_and_cap_at_1():
    # 多支明军在黄星环 6 内，最多 -1
    g = make_game(turn=3, morale=5, side=JP, dice_seq=[1, 2])
    put(g, "lirumei", (2, 1))
    put(g, "lirubai", (2, 3))
    put(g, "zhangshijue", (1, 2))
    put(g, "kuroda", (5, 0))
    g.state.passed = {JP, MING}
    g._end_action()
    assert g.state.morale == 4

    # 黄星格本身 (2,2) 有明军（属于胜利分区域 7 格）-> 日军士气 -1
    g2 = make_game(turn=3, morale=5, side=JP, dice_seq=[1, 2])
    put(g2, "zhadashou", (2, 2))
    put(g2, "kuroda", (5, 0))
    g2.state.passed = {JP, MING}
    g2._end_action()
    assert g2.state.morale == 4

    # 距离=2 处有明军 -> 无变化
    g3 = make_game(turn=3, morale=5, side=JP, dice_seq=[1, 2])
    put(g3, "zhadashou", (2, 4))  # distance((2,2),(2,4)) == 2
    put(g3, "kuroda", (5, 0))
    g3.state.passed = {JP, MING}
    g3._end_action()
    assert g3.state.morale == 5

    # 2 格内无任何明军 -> 日军士气 +1
    g4 = make_game(turn=3, morale=5, side=JP, dice_seq=[1, 2])
    put(g4, "zhadashou", (2, 5))  # distance == 3
    put(g4, "kuroda", (5, 0))
    g4.state.passed = {JP, MING}
    g4._end_action()
    assert g4.state.morale == 6

    # 第 8 回合结束：morale=5 日军胜，morale=4 明军胜
    g5 = make_game(turn=8, morale=5, side=JP)
    put(g5, "zhadashou", (2, 4))
    put(g5, "kuroda", (5, 0))
    g5._end_action()
    assert g5.state.winner == JP and g5.state.win_reason == "turn8_track"

    # 结束阶段扣士气跌破 1 -> 立即胜且 game_over 为最后事件
    g6 = make_game(turn=8, morale=1, side=JP)
    put(g6, "zhadashou", (2, 1))
    put(g6, "kuroda", (5, 0))
    g6._end_action()
    assert g6.state.winner == MING and g6.state.win_reason == "morale_below_1"
    assert g6.events[-1].kind == "game_over"


# ======================================================================
# 10. 特殊规则：车营炮击 (4.51) & 日军畏战 (4.52)
# ======================================================================
def test_bombard_shots_and_flip_before_move_attack():
    # die=1 -> 0 发，不进入 PH_BOMBARD（明军入场点 (2,8)，1步到 (2,7)）
    g0 = make_game(turn=5, side=MING, opts={"bombard": True}, dice_seq=[1])
    put(g0, "kuroda", (0, 0), FORMED)
    g0.step(Action("move", unit="yangyuan", path=[(2, 7)]))
    assert g0.state.phase == PH_ACT
    assert g0.state.units["kuroda"].face == FORMED

    # die=4 -> 2 发；杨元进场到 (2,7) 并攻击西山岭 (1,7) 宇喜多（列阵防8 / 散乱防7）
    # 炮击先把宇喜多翻散乱(防7)，再结算攻击（平地攻山丘，掷2取小[4,5]->4，3+4=7 >= 7 胜！）
    g = make_game(turn=5, morale=5, side=MING, opts={"bombard": True},
                  dice_seq=[4, 4, 5])
    put(g, "ukita", (1, 7), FORMED)     # 西山岭山丘，列阵防8 / 散乱防7
    put(g, "kuroda", (0, 0), FORMED)
    g.step(Action("move_attack", unit="yangyuan", path=[(2, 7)], target="ukita"))
    assert g.state.phase == PH_BOMBARD
    assert g.state.bombard_shots == 2
    g.step(Action("bombard", target="ukita"))
    assert g.state.units["ukita"].face == DISRUPTED
    assert g.state.morale == 5  # 车营炮击不减日军士气
    assert g.state.bombard_shots == 1
    g.step(Action("bombard", target="kuroda"))
    assert g.state.units["kuroda"].face == DISRUPTED
    # 炮击完毕，自动结算对宇喜多的攻击：3 + min(4,5) = 7 >= 7 -> 守方败！
    assert g.state.phase == PH_COMBAT
    assert g.state.side_to_move == JP


def test_fear_exact_morale_matching():
    # morale=2: 黑田(2), 小早川隆景(2) 畏战；石田(3), 宇喜多(3), 立花(None) 不畏战
    g2 = make_game(turn=5, morale=2, side=JP)
    for uid, cell in [("kuroda", (2, 1)), ("takakage", (2, 2)),
                      ("ishida", (2, 3)), ("ukita", (2, 4)), ("tachibana", (2, 5))]:
        put(g2, uid, cell)
    acts2 = g2.legal_actions()
    for uid in ("kuroda", "takakage"):
        u_acts = [a for a in acts2 if a.unit == uid]
        assert u_acts == [Action("wait", unit=uid)]
    for uid in ("ishida", "ukita", "tachibana"):
        assert any(a.unit == uid and a.kind == "move" for a in acts2)

    # morale=3: 石田(3), 宇喜多(3) 畏战；黑田(2), 小早川隆景(2) 不畏战
    g3 = make_game(turn=5, morale=3, side=JP)
    for uid, cell in [("kuroda", (2, 1)), ("takakage", (2, 2)),
                      ("ishida", (2, 3)), ("ukita", (2, 4))]:
        put(g3, uid, cell)
    acts3 = g3.legal_actions()
    for uid in ("ishida", "ukita"):
        assert [a for a in acts3 if a.unit == uid] == [Action("wait", unit=uid)]
    for uid in ("kuroda", "takakage"):
        assert any(a.unit == uid and a.kind == "move" for a in acts3)

    # morale=1 或 4：无畏战
    for m in (1, 4):
        gm = make_game(turn=5, morale=m, side=JP)
        put(gm, "kuroda", (2, 1))
        put(gm, "ishida", (2, 3))
        acts_m = gm.legal_actions()
        assert any(a.unit == "kuroda" and a.kind == "move" for a in acts_m)
        assert any(a.unit == "ishida" and a.kind == "move" for a in acts_m)


# ======================================================================
# 11. 严格遵循规则 4.35：无整回合 pass，仅逐单位激活 wait
# ======================================================================
def test_no_voluntary_pass_only_unit_wait():
    g = make_game(turn=2, morale=5, side=MING)
    put(g, "lirubai", (2, 5))
    put(g, "lirumei", (2, 6))
    put(g, "kuroda", (2, 1))
    acts = g.legal_actions()
    assert not any(a.kind == "pass" for a in acts)
    with pytest.raises(IllegalAction):
        g.step(Action("pass"))
    # 明军激活李如柏待命 -> 轮到日军黑田 -> 再轮回明军李如梅（未被永久跳过！）
    g.step(Action("wait", unit="lirubai"))
    assert g.state.side_to_move == JP
    g.step(Action("wait", unit="kuroda"))
    assert g.state.side_to_move == MING
    assert any(a.unit == "lirumei" and a.kind == "wait" for a in g.legal_actions())


# ======================================================================
# 12. 胜利条件全覆盖（含宇喜多阵亡）
# ======================================================================
def test_ukita_death_ming_immediate_win():
    g = make_game(turn=5, weather=RAIN, side=MING, dice_seq=[6])
    put(g, "lirubai", (2, 3), FORMED)
    put(g, "ukita", (2, 4), DISRUPTED)
    g.step(Action("attack", unit="lirubai", target="ukita"))
    g.step(Action("combat", choice="eliminate"))
    assert g.state.winner == MING and g.state.win_reason == "ukita_dead"
    assert g.state.phase == PH_OVER


# ======================================================================
# 13. 全局状态机不变量（200 局随机对局，覆盖炮击关/开 & 序列化往返）
# ======================================================================
def _assert_invariants(g: Game):
    s = g.state
    onboard_cells = []
    for uid, u in s.units.items():
        assert uid == u.uid
        if u.status == ONBOARD:
            if s.phase == PH_SETUP and uid == "tachibana":
                assert u.cell is None
            else:
                assert u.cell is not None
                r, c = u.cell
                assert 0 <= r < D.ROWS and 0 <= c < D.COLS
                onboard_cells.append(u.cell)
        else:
            assert u.cell is None
    # 无堆叠
    assert len(onboard_cells) == len(set(onboard_cells)), f"stacking violation: {onboard_cells}"
    # 占位索引一致
    if getattr(g, "_occ", None) is not None:
        expected_occ = {u.cell: u for u in s.units.values()
                        if u.status == ONBOARD and u.cell is not None}
        assert g._occ == expected_occ

    if s.phase == PH_OVER:
        assert s.winner in (MING, JP)
        assert g.legal_actions() == []
        # game_over 必须是最后一个事件
        go_indices = [i for i, e in enumerate(g.events) if e.kind == "game_over"]
        assert len(go_indices) == 1
        assert go_indices[0] == len(g.events) - 1
    else:
        assert s.winner is None
        assert 1 <= s.morale <= 8
        assert 1 <= s.turn <= 8
        assert s.units["takakage"].status != DEAD
        assert s.units["ukita"].status != DEAD
        assert s.units["lirusong"].status != DEAD
        acts = g.legal_actions()
        assert len(acts) > 0


@pytest.mark.parametrize("bombard", [False, True])
def test_random_games_strict_invariants(bombard):
    for seed in range(100):
        g = Game(seed=seed, opts={"bombard": bombard})
        rng = random.Random(seed * 31 + (7 if bombard else 3))
        _assert_invariants(g)
        steps = 0
        while g.state.phase != PH_OVER and steps < 2000:
            acts = g.legal_actions()
            a = rng.choice(acts)
            g.step(a)
            _assert_invariants(g)
            steps += 1
        assert g.state.phase == PH_OVER
        # 随机抽检序列化往返一致性
        if seed % 20 == 0:
            raw = json.dumps(g.serialize())
            g2 = Game.deserialize(json.loads(raw))
            assert g2.obs() == g.obs()


# ======================================================================
# 14. 地形数据完整性与热重载校验
# ======================================================================
def test_terrain_integrity_and_edge_normalization():
    warnings = D.reload_terrain()
    assert warnings == [], f"terrain.json warnings: {warnings}"
    # 所有溪流/石桥边无论正反序查询均一致
    for a, b in D.TERRAIN["stream_edges"]:
        assert D.is_stream_edge(a, b) and D.is_stream_edge(b, a)
    for a, b in D.TERRAIN["bridge_edges"]:
        assert D.is_bridge_edge(a, b) and D.is_bridge_edge(b, a)
        assert D.is_stream_edge(a, b)


def test_inboard_entry_cell_stop_and_attack():
    # 日军上线 (2,0) 为场内首格：允许直接停留在 (2,0)，也允许在 (2,0) 就地进场攻击相邻敌军
    g = make_game(turn=1, side=JP, dice_seq=[6])
    put(g, "zhadashou", (2, 1), FORMED)  # 大石桥对面
    acts = g.legal_actions()
    assert any(a.kind == "move" and a.unit == "kuroda" and a.path == [(2, 0)] for a in acts)
    assert any(a.kind == "move_attack" and a.unit == "kuroda"
               and a.path == [(2, 0)] and a.target == "zhadashou" for a in acts)
    # 场外半格 (5,-1) 和 (2,8) 绝不允许停留
    assert not any(a.unit == "kuroda" and (5, -1) in a.path for a in acts)
    # 执行在 (2,0) 停下并跨石桥攻击 (2,1)：无溪流惩罚
    evs = g.step(Action("move_attack", unit="kuroda", path=[(2, 0)], target="zhadashou"))
    assert g.state.units["kuroda"].cell == (2, 0)
    cb_ev = [e for e in evs if e.kind == "combat"][0]
    assert cb_ev.payload["stream"] is False and cb_ev.payload["total"] == 3
