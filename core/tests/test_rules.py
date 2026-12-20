"""碧蹄馆规则单元测试。运行：python3.13 -m pytest core/tests -q"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bjg_core import Game, Action, IllegalAction, hex as H, data as D
from bjg_core.state import (PH_ACT, PH_COMBAT, PH_SETUP, PH_BOMBARD, FORMED,
                            DISRUPTED, ONBOARD, DEAD, MING, JP, CLEAR, RAIN)


def fresh(turn=1, morale=5, weather=CLEAR, phase=PH_ACT, side=JP):
    g = Game(0)
    s = g.state
    s.turn, s.morale, s.weather, s.phase, s.side_to_move = turn, morale, weather, phase, side
    s.activated = set()
    s.passed = set()
    for u in s.units.values():
        u.status, u.cell, u.activated = "offboard", None, False
    s.units["zhadashou"].status = "offboard"
    s.units["tachibana"].status = "offboard"
    return g


def put(g, uid, cell, face=FORMED):
    u = g.state.units[uid]
    u.status, u.cell, u.face, u.entered = ONBOARD, tuple(cell), face, True
    return u


# ---------- 官方示例（第11页） ----------
def test_official_example_1():
    g = fresh()
    put(g, "kuroda", (1, 2))                 # 黑田 列阵 攻3 在小丸山(山丘)
    put(g, "zhadashou", (2, 2), DISRUPTED)   # 查大受 散乱 防7 黄星(平地)
    put(g, "tachibana", (1, 3))              # 侧翼+1（even-r (1,3)邻守格(2,2)，格边无溪流）
    g.rng.seed(5)                            # 骰(5,3) 山地优势取大5
    cb = g._resolve_attack(g.state.units["kuroda"], g.state.units["zhadashou"], (1, 2))
    assert cb["win"] is True
    ev = [e for e in g.events if e.kind == "combat"][-1]
    assert ev.payload["total"] == 4 and ev.payload["die"] == 5
    assert ev.payload["terrain"] == "advantage" and ev.payload["flank"] == 1


def test_official_example_2():
    g = fresh()
    put(g, "zhangshijue", (2, 3))
    put(g, "lirubai", (1, 4))                # 侧翼+1（even-r 下与守格(2,4)相邻）
    put(g, "tachibana", (2, 4), DISRUPTED)   # 散乱防9
    g.rng.seed(19)                           # 下一骰 6
    cb = g._resolve_attack(g.state.units["zhangshijue"], g.state.units["tachibana"], (2, 3))
    assert cb["win"] is True
    ev = [e for e in g.events if e.kind == "combat"][-1]
    assert ev.payload["total"] == 3 and ev.payload["die"] == 6


# ---------- 地形 ----------
def test_hill_move_flip_and_morale():
    g = fresh(side=MING)
    u = put(g, "lirumei", (2, 1))            # 列阵 平地
    g._apply_move(u, [(1, 2)])               # 上小丸山
    assert u.face == DISRUPTED
    g2 = fresh(side=MING)
    u2 = put(g2, "lirumei", (2, 1), DISRUPTED)
    m0 = g2.state.morale
    g2._apply_move(u2, [(1, 2)])
    assert u2.face == DISRUPTED and g2.state.morale == m0 + 1
    # 山丘→山丘 无效果
    g3 = fresh(side=MING)
    u3 = put(g3, "lirumei", (1, 2), DISRUPTED)
    m1 = g3.state.morale
    g3._apply_move(u3, [(1, 3)])
    assert g3.state.morale == m1 and u3.face == DISRUPTED


def test_bridge_ignores_stream():
    assert D.is_stream_edge((2, 0), (2, 1))
    assert D.is_bridge_edge((2, 0), (2, 1))
    g = fresh()
    put(g, "kuroda", (2, 0))
    put(g, "zhadashou", (2, 1), DISRUPTED)
    g._resolve_attack(g.state.units["kuroda"], g.state.units["zhadashou"], (2, 0))
    ev = [e for e in g.events if e.kind == "combat"][-1]
    assert ev.payload["stream"] is False and ev.payload["total"] == 3
    # 非桥溪流边攻击 -1：(3,0)-(3,1) 有溪流无桥，同地形 → total=3-1=2
    g2 = fresh()
    put(g2, "kuroda", (3, 0))
    put(g2, "zhadashou", (3, 1), DISRUPTED)
    g2._resolve_attack(g2.state.units["kuroda"], g2.state.units["zhadashou"], (3, 0))
    ev2 = [e for e in g2.events if e.kind == "combat"][-1]
    assert ev2.payload["stream"] is True and ev2.payload["total"] == 2


def test_retreat_directions():
    g = fresh()
    u = put(g, "kuroda", (2, 4))
    cells = g._retreat_cells(u)
    for c in cells:
        assert H.neighbor_dir((2, 4), c) in H.RETREAT_DIRS[JP]
    m = put(g, "lirumei", (2, 4))
    g.state.units["kuroda"].status = "offboard"
    for c in g._retreat_cells(m):
        assert H.neighbor_dir((2, 4), c) in H.RETREAT_DIRS[MING]


def test_rain_blocks_retreat_and_charge():
    g = fresh(weather=RAIN, side=MING)
    put(g, "lirumei", (2, 4))
    put(g, "kuroda", (2, 6))
    acts = g.legal_actions()
    assert not any(a.kind == "move_attack" and len(a.path) == 2 for a in acts)
    g2 = fresh(weather=RAIN)
    put(g2, "kuroda", (2, 4))
    put(g2, "lirumei", (2, 5))
    g2.state.combat = {"attacker": "kuroda", "defender": "lirumei", "win": True,
                       "contributors": [], "defender_cell": (2, 5)}
    g2.state.phase = PH_COMBAT
    g2.state.side_to_move = MING
    assert not any(a.choice == "retreat" for a in g2.legal_actions())


def test_cavalry_charge_clear_weather():
    g = fresh(weather=CLEAR, side=MING)
    put(g, "lirumei", (2, 4))
    put(g, "kuroda", (2, 6))
    acts = g.legal_actions()
    assert any(a.kind == "move_attack" and len(a.path) == 2 for a in acts)
    # 步兵杨元无奔袭（含进场奔袭；其他候场骑兵不受此限）
    g2 = fresh(weather=CLEAR, side=MING)
    put(g2, "yangyuan", (2, 4))
    put(g2, "kuroda", (2, 6))
    assert not any(a.kind == "move_attack" and len(a.path) == 2
                   and a.unit == "yangyuan" for a in g2.legal_actions())


# ---------- 堆叠 / 路径 ----------
def test_cannot_stop_on_friend_can_pass():
    g = fresh(side=MING)
    put(g, "lirumei", (2, 4))
    put(g, "lirubai", (2, 5))
    acts = g.legal_actions()
    moves = [a for a in acts if a.kind == "move" and a.unit == "lirumei"]
    assert all(a.path[-1] != (2, 5) for a in moves)
    assert any(a.path == [(2, 5), (2, 6)] for a in moves)


def test_cannot_pass_enemy():
    g = fresh(side=MING)
    put(g, "lirumei", (2, 4))
    put(g, "kuroda", (2, 5))
    moves = [a for a in g.legal_actions() if a.kind == "move" and a.unit == "lirumei"]
    assert all((2, 5) not in a.path and (2, 6) not in a.path for a in moves)


# ---------- 侧翼抵消 ----------
def test_flank_negation():
    g = fresh()
    put(g, "zhangshijue", (2, 3))            # 攻方
    put(g, "lirubai", (1, 4))                # 攻方友军 邻守格(even-r)
    put(g, "tachibana", (2, 4), DISRUPTED)   # 守方
    put(g, "kuroda", (1, 5))                 # 守方友军 邻 lirubai 且在守格环内
    bonus, contrib = g._flank_bonus(g.state.units["zhangshijue"], g.state.units["tachibana"])
    assert bonus == 0 and contrib == []


# ---------- 重整 ----------
def test_rally():
    g = fresh(side=MING)
    u = put(g, "lirumei", (2, 4), DISRUPTED)  # 散乱防6
    put(g, "lirubai", (2, 5))                # 友军+1 → 需<=7
    put(g, "zhangshijue", (5, 5))            # 未激活友军，阻断自动让过连锁
    put(g, "kuroda", (0, 0))
    g.rng.seed(0)                            # (4,4)=8 失败
    g.step(Action("rally", unit="lirumei"))
    assert u.face == DISRUPTED
    g2 = fresh(side=MING)
    u2 = put(g2, "lirumei", (2, 4), DISRUPTED)
    put(g2, "lirubai", (2, 5))
    put(g2, "zhangshijue", (5, 5))
    put(g2, "kuroda", (0, 0))
    g2.rng.seed(1)                           # (2,5)=7 成功
    g2.step(Action("rally", unit="lirumei"))
    assert u2.face == FORMED


# ---------- 畏战 ----------
def test_fear_only_wait():
    g = fresh(morale=2)
    put(g, "kuroda", (2, 4))                 # 动摇2
    put(g, "ishida", (4, 4))                 # 动摇3 不受影响
    acts = [a for a in g.legal_actions() if a.unit == "kuroda"]
    assert all(a.kind == "wait" for a in acts)
    assert any(a.kind == "move" for a in g.legal_actions() if a.unit == "ishida")


# ---------- 勘误 ----------
def test_errata_initial_and_first():
    g = Game(0)
    assert g.state.morale == 5
    g.step(Action("setup", cell=(1, 2)))
    assert g.state.side_to_move == JP        # 第一回合日军强制先手


def test_errata_star_end_phase():
    g = fresh(turn=3, morale=5, side=JP)
    put(g, "lirumei", (2, 1))                # 黄星环6内 → -1
    put(g, "kuroda", (0, 0))
    put(g, "zhangshijue", (5, 5))
    g.state.passed = {JP, MING}
    g._end_action()
    assert g.state.morale == 4 or g.state.winner
    g2 = fresh(turn=3, morale=5, side=JP)
    put(g2, "lirumei", (0, 0))               # 距离>2 → +1
    put(g2, "kuroda", (0, 2))
    put(g2, "zhangshijue", (5, 5))
    g2.state.passed = {JP, MING}
    g2._end_action()
    assert g2.state.morale == 6


# ---------- 胜利 ----------
def test_victory_conditions():
    g = fresh(morale=8, side=JP)
    g._morale_shift(1, "t")
    assert g.state.winner == JP and g.state.phase == "gameover"
    g2 = fresh(morale=1, side=JP)
    g2._morale_shift(-1, "t")
    assert g2.state.winner == MING
    g3 = fresh()
    put(g3, "takakage", (4, 4))
    g3._eliminate(g3.state.units["takakage"], "t")
    assert g3.state.winner == MING
    g4 = fresh()
    put(g4, "lirusong", (4, 4))
    g4._eliminate(g4.state.units["lirusong"], "t")
    assert g4.state.winner == JP
    g5 = fresh(turn=8, morale=4, side=JP)
    put(g5, "lirumei", (0, 1))               # even-r 下距黄星2 但在环6外 → 结束阶段无±1
    put(g5, "kuroda", (0, 0))
    put(g5, "zhangshijue", (5, 5))
    g5.state.passed = {JP, MING}
    g5._end_action()
    assert g5.state.winner == MING and g5.state.win_reason == "turn8_track"


# ---------- 增援表 ----------
def test_reinforcement_table():
    g = Game(0)
    g.step(Action("setup", cell=(1, 2)))
    ev = [e for e in g.events if e.kind == "reinforce"][-1]
    assert set(ev.payload["units"]) == {"lirubai", "lirumei", "zhangshijue", "kuroda"}
    assert g.state.phase == PH_ACT            # 增援阶段不再单独占相位
    # 快进到第2回合
    g.state.turn = 2
    g._begin_turn()
    ev2 = [e for e in g.events if e.kind == "reinforce"][-1]
    assert set(ev2.payload["units"]) == {"lirusong", "takakage", "hidekane", "inoue", "awaya"}


# ---------- 进场=行动阶段正常移动 ----------
def test_entry_is_act_phase_move():
    g = Game(0)
    g.step(Action("setup", cell=(1, 2)))
    assert g.state.phase == PH_ACT and g.state.side_to_move == JP
    acts = g.legal_actions()
    km = [a for a in acts if a.kind == "move" and a.unit == "kuroda"]
    firsts = {nb for c in D.ENTRY[JP] for nb in H.neighbors(c, D.ROWS, D.COLS)}
    assert km and all(a.path[0] in firsts for a in km)
    assert all(1 <= len(a.path) <= 2 for a in km)
    # 未到场(entry=2)的单位第1回合不能进场
    assert not any(a.unit == "takakage" and a.kind in ("move", "move_attack")
                   for a in acts)
    # 候场单位不能原地攻击/重整
    assert not any(a.unit == "kuroda" and a.kind in ("attack", "rally") for a in acts)


def test_entry_official_kuroda_upper_line():
    # 规则书第8页示例：黑田上线穿大石桥2步进驻黄星(2,0)→(2,1)→(2,2)
    g = fresh(side=JP)
    put(g, "zhadashou", (5, 5))               # 腾开黄星
    acts = g.legal_actions()
    assert any(a.kind == "move" and a.unit == "kuroda"
               and a.path == [(2, 1), (2, 2)] for a in acts)
    g.step(Action("move", unit="kuroda", path=[(2, 1), (2, 2)]))
    u = g.state.units["kuroda"]
    assert u.status == ONBOARD and u.cell == (2, 2) and u.face == FORMED
    assert any(e.kind == "enter" and e.payload["unit"] == "kuroda" for e in g.events)


def test_hex_left_edge_adjacency():
    # 左缘邻接回归（2026-12-19 误改邻接表事故后固化）：与像素格心几何一致
    assert H.neighbors((5, 0), D.ROWS, D.COLS) == [(5, 1), (4, 0)]
    assert (2, 0) in H.neighbors((1, 0), D.ROWS, D.COLS)
    assert (1, 1) in H.neighbors((2, 0), D.ROWS, D.COLS)
    # 偶数行右上邻格（官方示例1侧翼依赖）
    assert (1, 3) in H.neighbors((2, 2), D.ROWS, D.COLS)
    # 不相邻的不得误判
    assert (4, 1) not in H.neighbors((5, 0), D.ROWS, D.COLS)
    assert (3, 0) not in H.neighbors((5, 0), D.ROWS, D.COLS)


def test_entry_official_kuroda_lower_line_hill():
    # 规则书示例另一分支：下线(5,0)出发登望客岘(4,2)并翻散乱。
    # (5,0)邻格仅(4,0)/(5,1)，故两步路径必经其一；(4,0)只是途经格、不是入场点。
    g = fresh(side=JP)
    acts = g.legal_actions()
    km = [a for a in acts if a.kind == "move" and a.unit == "kuroda"]
    assert any(a.path == [(4, 0), (4, 1)] for a in km)
    assert any(a.path == [(5, 1), (4, 1)] for a in km)
    # 入场点只有(2,0)/(5,0)：(4,1)不是任何入场点的邻格，不得一步直达
    assert not any(a.path == [(4, 1)] for a in km)
    # 两步上限内到山脚(4,1)保持列阵；登望客岘(4,2)翻散乱需再一步（下次激活）
    g.step(Action("move", unit="kuroda", path=[(4, 0), (4, 1)]))
    u = g.state.units["kuroda"]
    assert u.cell == (4, 1) and u.face == FORMED
    assert not any(a.path[-1] == (4, 2) for a in km)


def test_entry_later_turn_and_blocked():
    # 未进场单位后续回合仍可进
    g = fresh(turn=3, side=JP)
    assert any(a.kind == "move" and a.unit == "kuroda" for a in g.legal_actions())
    # 敌军占住全部进场线首格 → 无法进场（但仍有wait/pass）
    g2 = fresh(side=JP)
    for i, c in enumerate(D.ENTRY[JP]):
        put(g2, ["lirumei", "lirubai", "zhangshijue"][:len(D.ENTRY[JP])][i], c)
    assert not any(a.kind == "move" and a.unit == "kuroda" for a in g2.legal_actions())
    assert any(a.kind == "wait" and a.unit == "kuroda" for a in g2.legal_actions())
    # 友军占上线首格(2,0)：可穿越该格继续进场（不能停友军格）
    g3 = fresh(side=JP)
    put(g3, "tachibana", (2, 0))
    km = [a for a in g3.legal_actions() if a.kind == "move" and a.unit == "kuroda"]
    assert any(a.path == [(2, 1)] for a in km)
    assert all(a.path[-1] != (2, 0) for a in km)


def test_entry_fear_only_wait():
    g = fresh(turn=3, morale=2, side=JP)      # 黑田动摇2
    acts = [a for a in g.legal_actions() if a.unit == "kuroda"]
    assert acts and all(a.kind == "wait" for a in acts)


def test_yangyuan_entry_bombard_then_attack():
    g = fresh(turn=5, side=MING)
    g.state.opts["bombard"] = True
    put(g, "kuroda", (1, 7))                  # 进场落点(2,7)的邻格（西山岭）
    put(g, "tachibana", (0, 0))
    acts = g.legal_actions()
    assert any(a.kind == "move_attack" and a.unit == "yangyuan"
               and a.path == [(2, 7)] and a.target == "kuroda" for a in acts)
    g.rng.seed(3)
    g.step(Action("move_attack", unit="yangyuan", path=[(2, 7)], target="kuroda"))
    # 骰>=2 → 先炮击决策，跳过后再结算攻击；骰<2 → 直接结算攻击
    if g.state.phase == PH_BOMBARD:
        assert g.state.bombard_shots > 0 and g.state.side_to_move == MING
        g.step(Action("bombard_skip"))
    assert g.state.phase in (PH_ACT, PH_COMBAT)
    assert g.state.units["yangyuan"].status == ONBOARD
    assert g.state.units["yangyuan"].cell == (2, 7)


def test_advance_stacking_validation():
    # 进占堆叠校验：第一个单位进占后格被占，其余单位自动跳过，不再逐个询问
    g = fresh(side=MING)
    put(g, "lirumei", (2, 5))                 # 攻方，邻守方原格
    put(g, "lirubai", (1, 6))                 # 侧翼友军，也邻守方原格
    put(g, "kuroda", (3, 6), DISRUPTED)       # 守方已撤退离开(2,6)
    g.state.combat = {"attacker": "lirumei", "defender": "kuroda", "win": True,
                      "contributors": ["lirubai"], "defender_cell": (2, 6)}
    g.state.advance_queue = ["lirumei", "lirubai"]
    g.state.advance_cell = (2, 6)
    g.state.phase = "advance"
    g.state.side_to_move = MING
    g.step(Action("advance", unit="lirumei", cell=(2, 6)))
    assert g.state.units["lirumei"].cell == (2, 6)
    assert g.state.phase == PH_ACT                      # 无需再手动跳过
    assert any(e.kind == "advance_skip" and e.payload.get("unit") == "lirubai"
               and e.payload.get("reason") == "cell_occupied" for e in g.events)
    try:
        g.step(Action("advance", unit="lirubai", cell=(2, 6)))
        assert False, "stacked advance must be rejected"
    except IllegalAction:
        pass


def test_advance_auto_skip_when_cell_occupied():
    # 进入进占阶段时目标格已被占（围攻中他子已进占）：全部自动跳过，不问玩家
    g = fresh(side=MING)
    put(g, "lirumei", (2, 5))
    put(g, "lirubai", (1, 6))
    put(g, "zhangshijue", (2, 6))             # 守方原格已被友军占
    put(g, "kuroda", (3, 6), DISRUPTED)
    g.state.combat = {"attacker": "lirumei", "defender": "kuroda", "win": True,
                      "contributors": ["lirubai"], "defender_cell": (2, 6)}
    g.state.advance_queue = ["lirumei", "lirubai"]
    g.state.advance_cell = (2, 6)
    g.state.phase = "advance"
    g.state.side_to_move = MING
    g._prune_advance()
    assert g.state.phase == PH_ACT
    skipped = [e.payload.get("unit") for e in g.events if e.kind == "advance_skip"]
    assert skipped == ["lirumei", "lirubai"]


# ---------- 非法动作拒绝 ----------
def test_illegal_rejected():
    g = Game(0)
    try:
        g.step(Action("move", unit="lirumei", path=[(2, 4)]))
        assert False
    except IllegalAction:
        pass


# ---------- 重放 / 序列化 ----------
def test_replay_and_serialize():
    g1 = Game(42)
    rng = random.Random(7)
    log = []
    while g1.state.phase != "gameover":
        a = rng.choice(g1.legal_actions())
        log.append(a.to_dict())
        g1.step(a)
    g2 = Game(42)
    for d in log:
        g2.step(d)
    assert json.dumps(g1.serialize(), sort_keys=True) == json.dumps(g2.serialize(), sort_keys=True)
    g3 = Game.deserialize(json.loads(json.dumps(g1.serialize())))
    assert g3.obs() == g1.obs()


# ---------- 千局冒烟 ----------
def test_1000_random_games():
    wins = {}
    for seed in range(1000):
        g = Game(seed)
        rng = random.Random(seed + 1)
        n = 0
        while g.state.phase != "gameover" and n < 2000:
            acts = g.legal_actions()
            assert acts
            g.step(rng.choice(acts))
            n += 1
        assert g.state.phase == "gameover", seed
        wins[g.state.winner] = wins.get(g.state.winner, 0) + 1
    assert sum(wins.values()) == 1000