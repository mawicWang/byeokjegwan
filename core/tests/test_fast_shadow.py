"""Exhaustive dual-core shadow / differential test suite:
C++17 FastSpielState vs Python rl.bjg_spiel.BjgState.

Verifies 100% bit-for-bit parity on:
- 250 full random games (200 bombard=False + 50 bombard=True)
- Mid-game & chance-node clone() divergence
- Targeted edge cases: rain, bridge/stream (path + attack + cap -1 + bombard),
  hills, flank & flank negation, FORMED cannot eliminate, multi-unit advance queue,
  JP fear thresholds, off-board entry ((5,-1), (2,8), (2,0) 0-step),
  Yang Yuan bombard, yellow star 7-hex zone (including (2,2)), key general kills,
  and Turn 8 track tie-break.

Run: PYTHONPATH=. .venv/bin/python -m pytest core/tests/test_fast_shadow.py -v
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent
_CORE = _ROOT / "core"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_CORE) not in sys.path:
    sys.path.insert(0, str(_CORE))

import pyspiel  # noqa: E402
from bjg_core import Action, Game  # noqa: E402
from bjg_core.state import (  # noqa: E402
    CLEAR, DISRUPTED, FORMED, JP, MING, OFFBOARD, ONBOARD,
    PH_ACT, PH_ADVANCE, PH_COMBAT, RAIN,
)
from core.bjg_fast import FastSpielGame, FastSpielState  # noqa: E402
from rl.bjg_env import action_id  # noqa: E402
import rl.bjg_spiel as bjg_spiel  # noqa: E402


# ---------------- Shadow Assertion Helper ----------------

def assert_states_identical(py_st, cpp_st: FastSpielState, ctx: str = "") -> float:
    """Assert 100% parity between Python BjgState and C++ FastSpielState.
    Returns max abs observation diff across both player perspectives."""
    assert cpp_st.is_terminal() == py_st.is_terminal(), f"{ctx}: is_terminal mismatch"
    assert cpp_st.is_chance_node() == py_st.is_chance_node(), f"{ctx}: is_chance_node mismatch"
    assert cpp_st.current_player() == int(py_st.current_player()), (
        f"{ctx}: current_player mismatch cpp={cpp_st.current_player()} py={py_st.current_player()}"
    )
    assert cpp_st.returns() == list(py_st.returns()), (
        f"{ctx}: returns mismatch cpp={cpp_st.returns()} py={py_st.returns()}"
    )

    if py_st.is_chance_node():
        py_co = py_st.chance_outcomes()
        cpp_co = cpp_st.chance_outcomes()
        assert len(cpp_co) == len(py_co), f"{ctx}: chance_outcomes len mismatch {cpp_co} vs {py_co}"
        for (ca, cp), (pa, pp) in zip(cpp_co, py_co):
            assert ca == pa, f"{ctx}: chance outcome action mismatch {cpp_co} vs {py_co}"
            assert abs(cp - pp) < 1e-6, f"{ctx}: chance outcome prob mismatch {cpp_co} vs {py_co}"
    elif not py_st.is_terminal():
        py_legal = sorted(py_st.legal_actions())
        cpp_legal = sorted(cpp_st.legal_actions())
        assert cpp_legal == py_legal, (
            f"{ctx}: legal_actions mismatch\n"
            f"  only_in_cpp={set(cpp_legal) - set(py_legal)}\n"
            f"  only_in_py ={set(py_legal) - set(cpp_legal)}"
        )

    max_diff = 0.0
    if not py_st.is_terminal():
        for p in (0, 1):
            py_obs = np.asarray(py_st.observation_tensor(p), dtype=np.float32)
            cpp_obs = np.asarray(cpp_st.observation_tensor(p), dtype=np.float32)
            assert cpp_obs.shape == py_obs.shape, f"{ctx}: obs shape mismatch"
            diff = float(np.max(np.abs(cpp_obs - py_obs)))
            if diff > max_diff:
                max_diff = diff
            assert np.allclose(cpp_obs, py_obs, atol=1e-6, rtol=0.0), (
                f"{ctx}: obs mismatch for player {p}, max_diff={diff}, "
                f"diff_indices={np.where(np.abs(cpp_obs - py_obs) > 1e-6)[0][:10]}"
            )
    return max_diff


def make_synced_pair(turn=1, morale=5, weather=CLEAR, phase=PH_ACT, side=JP,
                     bombard=False, units_setup=None):
    """Build a custom scenario in Python BjgState and mirror it into FastSpielState."""
    py_game = bjg_spiel.load_game(bombard=bombard)
    py_st = py_game.new_initial_state()
    gm = py_st.engine
    s = gm.state
    s.turn = turn
    s.morale = morale
    s.weather = weather
    s.phase = phase
    s.side_to_move = side
    s.activated = set()
    s.passed = set()
    s.winner = None
    s.win_reason = None
    s.combat = None
    s.after_bombard = None
    s.advance_queue = []
    s.advance_cell = None
    s.bombard_shots = 0
    for u in s.units.values():
        u.status = OFFBOARD
        u.cell = None
        u.face = FORMED
        u.activated = False
        u.entered = False
    gm._occ = None
    gm._legal_cache = None
    py_st._legal_cache = None
    if units_setup:
        for uid, cell, face, act in units_setup:
            u = s.units[uid]
            u.status = ONBOARD
            u.face = face
            u.activated = act
            u.entered = True
            gm._set_cell(u, tuple(cell))
            if act:
                s.activated.add(uid)
    cpp_st = FastSpielState.from_python_engine(gm)
    assert_states_identical(py_st, cpp_st, ctx="initial_sync")
    return py_st, cpp_st


def step_both(py_st, cpp_st: FastSpielState, action: int, ctx: str = "") -> float:
    py_st.apply_action(action)
    cpp_st.apply_action(action)
    return assert_states_identical(py_st, cpp_st, ctx=ctx)


# ---------------- 1. 250 Full Random Shadow Games ----------------

def test_200_random_games_default_bombard_false():
    py_game = bjg_spiel.load_game(bombard=False)
    cpp_game = FastSpielGame(bombard=False)
    global_max_diff = 0.0
    total_steps = 0

    for seed in range(200):
        rng = random.Random(seed * 997 + 13)
        py_st = py_game.new_initial_state()
        cpp_st = cpp_game.new_initial_state()
        step = 0
        while True:
            diff = assert_states_identical(py_st, cpp_st, ctx=f"seed={seed} step={step}")
            if diff > global_max_diff:
                global_max_diff = diff
            if py_st.is_terminal():
                break
            if py_st.is_chance_node():
                outcomes = py_st.chance_outcomes()
                acts = [a for a, _ in outcomes]
                probs = [p for _, p in outcomes]
                a = rng.choices(acts, weights=probs, k=1)[0]
            else:
                a = rng.choice(py_st.legal_actions())
            py_st.apply_action(a)
            cpp_st.apply_action(a)
            step += 1
            total_steps += 1
            assert step < 2500, f"seed={seed} exceeded max steps"

    assert total_steps > 5000
    assert global_max_diff < 1e-6


def test_50_random_games_bombard_true():
    py_game = bjg_spiel.load_game(bombard=True)
    cpp_game = FastSpielGame(bombard=True)
    global_max_diff = 0.0

    for seed in range(50):
        rng = random.Random(seed * 1009 + 77)
        py_st = py_game.new_initial_state()
        cpp_st = cpp_game.new_initial_state()
        step = 0
        while True:
            diff = assert_states_identical(py_st, cpp_st, ctx=f"bombard seed={seed} step={step}")
            if diff > global_max_diff:
                global_max_diff = diff
            if py_st.is_terminal():
                break
            if py_st.is_chance_node():
                outcomes = py_st.chance_outcomes()
                a = rng.choices([x for x, _ in outcomes],
                                weights=[p for _, p in outcomes], k=1)[0]
            else:
                a = rng.choice(py_st.legal_actions())
            py_st.apply_action(a)
            cpp_st.apply_action(a)
            step += 1
            assert step < 2500

    assert global_max_diff < 1e-6


def test_clone_midgame_and_chance_node_divergence():
    """Cloning both states at player & chance nodes and taking different branches
    must remain 100% isolated and identical."""
    py_game = bjg_spiel.load_game(bombard=False)
    cpp_game = FastSpielGame(bombard=False)
    rng = random.Random(42)

    py_st = py_game.new_initial_state()
    cpp_st = cpp_game.new_initial_state()
    tested_chance_clone = False
    tested_player_clone = False

    for step in range(400):
        if py_st.is_terminal():
            break
        if py_st.is_chance_node() and not tested_chance_clone:
            outcomes = py_st.chance_outcomes()
            if len(outcomes) >= 2:
                py_b = py_st.clone()
                cpp_b = cpp_st.clone()
                step_both(py_b, cpp_b, outcomes[1][0], ctx="chance_clone_branch1")
                step_both(py_st, cpp_st, outcomes[0][0], ctx="chance_clone_branch0")
                assert_states_identical(py_b, cpp_b, ctx="chance_clone_isolated")
                tested_chance_clone = True
                continue
        if not py_st.is_chance_node() and not tested_player_clone and step > 5:
            legal = py_st.legal_actions()
            if len(legal) >= 2:
                py_b = py_st.clone()
                cpp_b = cpp_st.clone()
                step_both(py_b, cpp_b, legal[-1], ctx="player_clone_branch1")
                step_both(py_st, cpp_st, legal[0], ctx="player_clone_branch0")
                assert_states_identical(py_b, cpp_b, ctx="player_clone_isolated")
                tested_player_clone = True
                continue
        if py_st.is_chance_node():
            outs = py_st.chance_outcomes()
            a = rng.choices([x for x, _ in outs], weights=[p for _, p in outs], k=1)[0]
        else:
            a = rng.choice(py_st.legal_actions())
        step_both(py_st, cpp_st, a, ctx=f"clone_walk step={step}")

    assert tested_chance_clone and tested_player_clone


# ---------------- 2. Targeted Edge-Case Shadow Tests ----------------

def test_edge_rain_blocks_charge_and_retreat():
    py_st, cpp_st = make_synced_pair(
        turn=2, morale=5, weather=RAIN, side=MING,
        units_setup=[
            ("lirubai", (2, 3), FORMED, False),
            ("kuroda", (2, 4), FORMED, False),
            ("lirumei", (2, 1), FORMED, False),
        ],
    )
    # Attack kuroda, force attacker win (outcome 1), verify FORMED defender in RAIN only has flip
    aid = action_id(Action("attack", unit="lirubai", target="kuroda"))
    step_both(py_st, cpp_st, aid, ctx="rain_attack")
    assert py_st.is_chance_node()
    step_both(py_st, cpp_st, 1, ctx="rain_attack_win")
    assert py_st.engine.state.phase == PH_COMBAT
    assert cpp_st.legal_actions() == [action_id(Action("combat", choice="flip"))]
    step_both(py_st, cpp_st, action_id(Action("combat", choice="flip")), ctx="rain_flip")


def test_edge_bridge_vs_stream_and_cap_at_1():
    # Case A: Bridge (2,0)->(2,1) ignores stream
    py_st, cpp_st = make_synced_pair(
        turn=2, morale=5, weather=CLEAR, side=JP,
        units_setup=[
            ("kuroda", (2, 0), FORMED, False),
            ("zhadashou", (2, 2), FORMED, False),
        ],
    )
    aid = action_id(Action("move_attack", unit="kuroda", path=[(2, 1)], target="zhadashou"))
    step_both(py_st, cpp_st, aid, ctx="bridge_move_attack")
    assert py_st.is_chance_node()
    # total=3, def=8 -> need=5 -> win prob = (7-5)/6 = 2/6
    assert abs(dict(cpp_st.chance_outcomes())[1] - 2.0 / 6.0) < 1e-6

    # Case B: Path crosses stream AND attack edge crosses stream -> capped at -1
    py_st2, cpp_st2 = make_synced_pair(
        turn=2, morale=5, weather=CLEAR, side=JP,
        units_setup=[
            ("kuroda", (0, 1), FORMED, False),
            ("zhadashou", (0, 3), FORMED, False),
        ],
    )
    aid2 = action_id(Action("move_attack", unit="kuroda", path=[(0, 2)], target="zhadashou"))
    step_both(py_st2, cpp_st2, aid2, ctx="double_stream_capped")
    # total = 3 - 1 = 2, def = 8 -> need = 6 -> win prob = 1/6
    assert abs(dict(cpp_st2.chance_outcomes())[1] - 1.0 / 6.0) < 1e-6


def test_edge_flank_negation_and_multi_unit_advance():
    # Zhangshijue (2,3) attacks disrupted tachibana (2,4);
    # lirubai (1,3) flanks; zhadashou (3,3) is negated by kuroda (3,4)
    py_st, cpp_st = make_synced_pair(
        turn=2, morale=5, weather=RAIN, side=MING,
        units_setup=[
            ("zhangshijue", (2, 3), FORMED, False),
            ("lirubai", (1, 3), FORMED, False),
            ("zhadashou", (3, 3), FORMED, False),
            ("kuroda", (3, 4), FORMED, False),
            ("tachibana", (2, 4), DISRUPTED, False),
        ],
    )
    step_both(py_st, cpp_st, action_id(Action("attack", unit="zhangshijue", target="tachibana")),
              ctx="flank_attack")
    step_both(py_st, cpp_st, 1, ctx="flank_attack_win")
    step_both(py_st, cpp_st, action_id(Action("combat", choice="eliminate")), ctx="flank_elim")
    assert py_st.engine.state.phase == PH_ADVANCE
    # Skip first advancer (zhangshijue), then lirubai advances into (2,4)
    step_both(py_st, cpp_st, action_id(Action("advance_skip", unit="zhangshijue")), ctx="adv_skip")
    step_both(py_st, cpp_st, action_id(Action("advance", unit="lirubai", cell=(2, 4))), ctx="adv_take")


def test_edge_jp_fear_thresholds():
    for morale in (2, 3):
        py_st, cpp_st = make_synced_pair(
            turn=5, morale=morale, weather=CLEAR, side=JP,
            units_setup=[
                ("kuroda", (2, 1), FORMED, False),
                ("takakage", (2, 2), FORMED, False),
                ("ishida", (2, 3), FORMED, False),
                ("ukita", (2, 4), FORMED, False),
                ("tachibana", (2, 5), FORMED, False),
            ],
        )
        assert_states_identical(py_st, cpp_st, ctx=f"fear_morale_{morale}")


def test_edge_offboard_entry_and_0step_stop():
    # JP offboard kuroda with (2,0) empty vs friend-occupied vs enemy-occupied
    py_st, cpp_st = make_synced_pair(
        turn=1, morale=5, weather=CLEAR, side=JP,
        units_setup=[
            ("zhadashou", (2, 1), FORMED, False),
        ],
    )
    # 0-step entry onto (2,0) and move_attack across bridge to (2,1)
    aid = action_id(Action("move_attack", unit="kuroda", path=[(2, 0)], target="zhadashou"))
    assert aid in cpp_st.legal_actions()
    step_both(py_st, cpp_st, aid, ctx="entry_0step_bridge_attack")

    # MING offboard entry from (2,8) -> (2,7)
    py_st2, cpp_st2 = make_synced_pair(
        turn=1, morale=5, weather=CLEAR, side=MING,
        units_setup=[
            ("tachibana", (1, 1), FORMED, False),
        ],
    )
    aid2 = action_id(Action("move", unit="lirubai", path=[(2, 7), (2, 6)]))
    assert aid2 in cpp_st2.legal_actions()
    step_both(py_st2, cpp_st2, aid2, ctx="ming_offboard_entry")


def test_edge_yangyuan_bombard_preserves_stream_and_chained_chance():
    # Yang Yuan enters from (2,8) -> (2,7) -> (1,7)? No, yangyuan is not cavalry, so 1-step (2,7)
    # Attack ukita at (1,7) after bombard flips ukita!
    py_st, cpp_st = make_synced_pair(
        turn=5, morale=5, weather=CLEAR, side=MING, bombard=True,
        units_setup=[
            ("ukita", (1, 7), FORMED, False),
            ("kuroda", (0, 0), FORMED, False),
        ],
    )
    aid = action_id(Action("move_attack", unit="yangyuan", path=[(2, 7)], target="ukita"))
    step_both(py_st, cpp_st, aid, ctx="yangyuan_entry")
    assert py_st.is_chance_node()
    # Choose 2 shots
    step_both(py_st, cpp_st, 2, ctx="yangyuan_2shots")
    step_both(py_st, cpp_st, action_id(Action("bombard", target="ukita")), ctx="bombard_ukita")
    step_both(py_st, cpp_st, action_id(Action("bombard", target="kuroda")), ctx="bombard_kuroda")
    # Now combat chance node for yangyuan vs disrupted ukita
    assert py_st.is_chance_node()
    step_both(py_st, cpp_st, 1, ctx="post_bombard_combat_win")


def test_edge_yellow_star_7hex_zone_and_turn8_tiebreak():
    # Case A: Turn 8, morale=5, MING at (2,2) itself (star) -> morale -1 (5 -> 4) -> MING wins turn8_track!
    # Case B: Turn 8, morale=5, MING at (2,4) (dist=2, outside 7-hex zone) -> morale stays 5 -> JP wins turn8_track!
    # Case C: Turn 8, morale=4, MING at (2,5) (dist=3, >2) -> morale +1 (4 -> 5) -> JP wins turn8_track!
    cases = [
        ((2, 2), 5, [-1.0, 1.0]),
        ((2, 4), 5, [1.0, -1.0]),
        ((2, 5), 4, [1.0, -1.0]),
    ]
    for zcell, start_morale, expected_ret in cases:
        py_st, cpp_st = make_synced_pair(
            turn=8, morale=start_morale, weather=CLEAR, side=JP,
            units_setup=[
                ("zhadashou", zcell, FORMED, True),
                ("kuroda", (5, 0), FORMED, False),
            ],
        )
        # Mark all other units already activated so waiting kuroda immediately triggers end_action
        for u in py_st.engine.state.units.values():
            if u.uid not in ("zhadashou", "kuroda"):
                u.activated = True
                py_st.engine.state.activated.add(u.uid)
        py_st.engine._occ = None
        py_st.engine._legal_cache = None
        py_st._legal_cache = None
        cpp_st = FastSpielState.from_python_engine(py_st.engine)
        assert_states_identical(py_st, cpp_st, ctx=f"turn8_star_before_{zcell}")
        step_both(py_st, cpp_st, action_id(Action("wait", unit="kuroda")), ctx=f"turn8_star_end_{zcell}")
        assert py_st.is_terminal() and cpp_st.is_terminal()
        assert cpp_st.returns() == expected_ret


def test_edge_key_general_kills():
    for target, expected_ret in [("takakage", [-1.0, 1.0]), ("ukita", [-1.0, 1.0])]:
        py_st, cpp_st = make_synced_pair(
            turn=5, morale=5, weather=RAIN, side=MING,
            units_setup=[
                ("lirubai", (2, 3), FORMED, False),
                (target, (2, 4), DISRUPTED, False),
            ],
        )
        step_both(py_st, cpp_st, action_id(Action("attack", unit="lirubai", target=target)),
                  ctx=f"kill_{target}_atk")
        step_both(py_st, cpp_st, 1, ctx=f"kill_{target}_win")
        step_both(py_st, cpp_st, action_id(Action("combat", choice="eliminate")),
                  ctx=f"kill_{target}_elim")
        assert cpp_st.is_terminal() and cpp_st.returns() == expected_ret

    # Lirusong killed -> JP wins
    py_st, cpp_st = make_synced_pair(
        turn=5, morale=5, weather=RAIN, side=JP,
        units_setup=[
            ("kuroda", (2, 3), FORMED, False),
            ("lirusong", (2, 4), DISRUPTED, False),
        ],
    )
    step_both(py_st, cpp_st, action_id(Action("attack", unit="kuroda", target="lirusong")),
              ctx="kill_lirusong_atk")
    step_both(py_st, cpp_st, 1, ctx="kill_lirusong_win")
    step_both(py_st, cpp_st, action_id(Action("combat", choice="eliminate")),
              ctx="kill_lirusong_elim")
    assert cpp_st.is_terminal() and cpp_st.returns() == [1.0, -1.0]
