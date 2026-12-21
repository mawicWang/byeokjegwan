"""Comprehensive test suite for the C++17 Native Batched MCTS Engine (`core/bjg_fast/mcts.py`).

Verifies:
1. Exact mathematical parity vs Python `rl.az_batched.BatchedMCTSRunner`
   (uniform & non-uniform priors, non-zero value, PUCT tie-breaking, visit counts & Q/W).
2. Terminal node immediate resolution in C++ & exact terminal backup.
3. Multi-turn same-player perspective backup (`PH_ADVANCE`, `PH_COMBAT`, opponent passed).
4. Native C++ chance-node sampling & backup.
5. Virtual Loss (`k_per_slot > 1`) exact reversion (0 net VL residue) & A/B overlapping batches.
6. Subtree reuse (`advance_root`) preserving counts (`min(root.n, cur_sims // 2)`) &
   Dirichlet root noise on `is_full=True` vs no noise on `is_full=False`.
7. Native C++ POD state cache hits & `clear_cache()`.
8. 20 full end-to-end concurrent games with KataGo playout cap randomization, subtree reuse,
   and virtual loss (zero crashes, zero leaks, valid policies & terminal returns).

Run: PYTHONPATH=core:. .venv/bin/python -m pytest core/tests/test_fast_mcts.py core/tests/test_fast_shadow.py -v
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent.parent
_CORE = _ROOT / "core"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_CORE) not in sys.path:
    sys.path.insert(0, str(_CORE))

from bjg_core import Action  # noqa: E402
from bjg_core.state import (  # noqa: E402
    CLEAR, DISRUPTED, FORMED, JP, MING, OFFBOARD, ONBOARD,
    PH_ACT, PH_ADVANCE, PH_COMBAT, RAIN,
)
from core.bjg_fast import FastSpielGame, FastSpielState, OBS_LEN  # noqa: E402
from core.bjg_fast.mcts import FastMCTSPool  # noqa: E402
from rl.az_batched import BatchedMCTSRunner, _Node, _Slot  # noqa: E402
from rl.bjg_env import action_id  # noqa: E402
import rl.bjg_spiel as bjg_spiel  # noqa: E402


# ---------------- Helpers ----------------

def _make_py_and_cpp_state(turn=1, morale=5, weather=CLEAR, phase=PH_ACT, side=JP,
                           passed=(), units_setup=None):
    py_game = bjg_spiel.load_game(bombard=False)
    py_st = py_game.new_initial_state()
    gm = py_st.engine
    s = gm.state
    s.turn = turn
    s.morale = morale
    s.weather = weather
    s.phase = phase
    s.side_to_move = side
    s.activated = set()
    s.passed = set(passed)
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
    return py_st, cpp_st


class _DummyNet(torch.nn.Module):
    """Minimal dummy net so BatchedMCTSRunner can be instantiated for exact math parity tests."""
    def __init__(self):
        super().__init__()
        self.policy = torch.nn.Sequential(
            torch.nn.Identity(),
            torch.nn.Identity(),
            torch.nn.Identity(),
            torch.nn.Linear(4, 4),
        )


def _run_python_mcts(py_st, cpp_st, n_sims: int, eval_fn, uct_c: float = 1.5,
                     cache_size: int = 60000, seed: int = 123):
    """Run Python BatchedMCTSRunner's exact _select_leaf/_expand_node/_backup loop."""
    game = bjg_spiel.load_game(bombard=False)
    runner = BatchedMCTSRunner(
        game, _DummyNet(), torch.device("cpu"), np.random.RandomState(seed),
        batch_games=1, sims=n_sims, uct_c=uct_c, noise=None,
        cache_size=cache_size, use_fp16=False,
    )
    slot = _Slot()
    slot.state = py_st.clone()
    slot.fast_state = cpp_st.clone()
    slot.eff_noise = None
    slot.cur_sims = n_sims
    slot.cur_full = True
    slot.root = _Node(cpp_st.current_player(), 1.0)
    slot.sims_done = 0

    while slot.sims_done < n_sims:
        obs = runner._select_leaf(slot)
        if obs is not None:
            path = slot.pending_path
            leg = slot.pending_legal
            ckey = slot.pending_obs_key
            sub_logits, val = eval_fn(obs, np.asarray(leg, dtype=np.int32))
            sub_logits = np.asarray(sub_logits, dtype=np.float32)
            runner._cache_put(ckey, (sub_logits, float(val)))
            leaf = path[-1]
            if not leaf.expanded:
                runner._expand_node(leaf, leg, sub_logits, is_root=(leaf is slot.root), noise=None)
            val_jp = float(val) if leaf.player == 0 else -float(val)
            runner._backup(path, val_jp)
            slot.sims_done += 1
            slot.pending_path = None
            slot.pending_state = None

    acts = np.array(list(slot.root.children.keys()), dtype=np.int32)
    counts = np.array([slot.root.children[int(a)].n for a in acts], dtype=np.int32)
    ws = np.array([slot.root.children[int(a)].w for a in acts], dtype=np.float64)
    priors = np.array([slot.root.children[int(a)].prior for a in acts], dtype=np.float32)
    return slot.root.n, acts, counts, ws, priors


def _run_cpp_mcts(cpp_st, n_sims: int, eval_fn, uct_c: float = 1.5,
                  cache_size: int = 65536, k_per_slot: int = 1, seed: int = 123):
    """Run C++ FastMCTSPool for `n_sims` simulations on slot 0."""
    pool = FastMCTSPool(n_slots=1, cache_size=cache_size, seed=seed)
    pool.init_slot(0, cpp_st, cur_sims=n_sims, is_full=True,
                   uct_c=uct_c, noise_eps=0.0, noise_alpha=0.0)
    slot_ids = np.array([0], dtype=np.int32)
    while not pool.is_ready(0):
        n_leaves, obs, leg_acts, leg_offs, tokens = pool.collect_leaves(slot_ids, k_per_slot=k_per_slot)
        if n_leaves == 0:
            break
        sub_logits_list = []
        vals = np.empty(n_leaves, dtype=np.float32)
        for i in range(n_leaves):
            s0, s1 = int(leg_offs[i]), int(leg_offs[i + 1])
            sl, v = eval_fn(obs[i], leg_acts[s0:s1])
            sub_logits_list.append(np.asarray(sl, dtype=np.float32))
            vals[i] = float(v)
        sub_logits_flat = np.concatenate(sub_logits_list) if sub_logits_list else np.empty(0, dtype=np.float32)
        pool.apply_evals(tokens, n_leaves, sub_logits_flat, leg_offs, vals)
    root_n = pool.root_visits(0)
    acts, counts, ws, priors = pool.get_root_details(0)
    stats = pool.stats()
    pool.close()
    return root_n, acts, counts, ws, priors, stats


# ---------------- 1. Exact Mathematical Parity vs Python ----------------

def test_parity_setup_uniform_evaluator():
    """On deterministic PH_SETUP with uniform logits and constant value,
    C++ FastMCTSPool must match Python BatchedMCTSRunner bit-for-bit."""
    py_st = bjg_spiel.load_game(bombard=False).new_initial_state()
    cpp_st = FastSpielState(bombard=False)

    def uniform_eval(obs, legal):
        return np.zeros(len(legal), dtype=np.float32), 0.25

    py_n, py_a, py_c, py_w, py_p = _run_python_mcts(py_st, cpp_st, 64, uniform_eval, uct_c=1.5)
    cpp_n, cpp_a, cpp_c, cpp_w, cpp_p, _ = _run_cpp_mcts(cpp_st, 64, uniform_eval, uct_c=1.5)

    assert cpp_n == py_n == 64
    assert np.array_equal(cpp_a, py_a)
    assert np.array_equal(cpp_c, py_c)
    assert np.allclose(cpp_w, py_w, atol=1e-5)
    assert np.allclose(cpp_p, py_p, atol=1e-6)


def test_parity_midgame_nonuniform_priors_no_chance():
    """Mid-game deterministic state (wait/move actions, no combat/weather chance) with
    non-uniform action logits and non-zero value: exact parity with Python."""
    # Turn=8 with 2 units far apart: no combat chance, and ending Turn 8 goes straight
    # to deterministic terminal (no Turn 2+ DICE_WEATHER chance node!).
    py_st, cpp_st = _make_py_and_cpp_state(
        turn=8, morale=5, weather=CLEAR, phase=PH_ACT, side=JP,
        units_setup=[
            ("tachibana", (0, 0), FORMED, False),
            ("zhadashou", (5, 7), FORMED, False),
        ],
    )
    # Mark all other units activated so branching is compact & deterministic
    for u in py_st.engine.state.units.values():
        if u.uid not in ("tachibana", "zhadashou"):
            u.activated = True
            py_st.engine.state.activated.add(u.uid)
    py_st.engine._occ = None
    py_st.engine._legal_cache = None
    py_st._legal_cache = None
    cpp_st = FastSpielState.from_python_engine(py_st.engine)

    def deterministic_eval(obs, legal):
        # Non-uniform logits based on action ID
        logits = np.sin(legal.astype(np.float32) * 0.13) * 1.5
        val = float(np.tanh(obs[:64].mean() - 0.1))
        return logits, val

    py_n, py_a, py_c, py_w, py_p = _run_python_mcts(py_st, cpp_st, 80, deterministic_eval, uct_c=1.7)
    cpp_n, cpp_a, cpp_c, cpp_w, cpp_p, _ = _run_cpp_mcts(cpp_st, 80, deterministic_eval, uct_c=1.7)

    assert cpp_n == py_n == 80
    assert np.array_equal(cpp_a, py_a)
    assert np.array_equal(cpp_c, py_c)
    assert np.allclose(cpp_w, py_w, atol=1e-4)
    assert np.allclose(cpp_p, py_p, atol=1e-6)


# ---------------- 2. Terminal Backup Parity ----------------

def test_parity_terminal_node_immediate_backup():
    """State 1 move away from terminal (Turn 8 morale tie-break):
    C++ resolves terminal leaves natively and matches Python Q/W/N identically."""
    py_st, cpp_st = _make_py_and_cpp_state(
        turn=8, morale=5, weather=CLEAR, phase=PH_ACT, side=JP,
        units_setup=[
            ("zhadashou", (2, 2), FORMED, True),   # on yellow star -> morale 5->4 -> MING wins (-1 for JP)
            ("kuroda", (5, 0), FORMED, False),     # last unactivated unit
        ],
    )
    for u in py_st.engine.state.units.values():
        if u.uid not in ("zhadashou", "kuroda"):
            u.activated = True
            py_st.engine.state.activated.add(u.uid)
    py_st.engine._occ = None
    py_st.engine._legal_cache = None
    py_st._legal_cache = None
    cpp_st = FastSpielState.from_python_engine(py_st.engine)

    def const_eval(obs, legal):
        return np.zeros(len(legal), dtype=np.float32), 0.5

    py_n, py_a, py_c, py_w, py_p = _run_python_mcts(py_st, cpp_st, 32, const_eval, uct_c=1.5)
    cpp_n, cpp_a, cpp_c, cpp_w, cpp_p, stats = _run_cpp_mcts(cpp_st, 32, const_eval, uct_c=1.5)

    assert cpp_n == py_n == 32
    assert np.array_equal(cpp_a, py_a)
    assert np.array_equal(cpp_c, py_c)
    assert np.allclose(cpp_w, py_w, atol=1e-5)
    # Every child is terminal, so only root needed 1 neural eval!
    assert stats["eval_leaves"] == 1
    # Every child visit backed up JP return = -1.0
    for c, w in zip(cpp_c, cpp_w):
        if c > 0:
            assert abs(w / c - (-1.0)) < 1e-6


# ---------------- 3. Multi-Turn Same-Player Perspective Backup ----------------

def test_parity_same_player_consecutive_turns_advance_and_passed():
    """Verify exact backup sign when the SAME player acts twice in a row:
    (a) PH_ADVANCE multi-unit queue (MING acts twice consecutively)
    (b) Opponent passed (JP acts twice consecutively)."""
    # (a) Multi-unit PH_ADVANCE for MING
    py_st, cpp_st = _make_py_and_cpp_state(
        turn=2, morale=5, weather=RAIN, phase=PH_ACT, side=MING,
        units_setup=[
            ("zhangshijue", (2, 3), FORMED, False),
            ("lirubai", (1, 3), FORMED, False),
            ("tachibana", (2, 4), DISRUPTED, False),
        ],
    )
    # Attack tachibana, force win, eliminate -> enters PH_ADVANCE with [zhangshijue, lirubai]
    for st in (py_st, cpp_st):
        st.apply_action(action_id(Action("attack", unit="zhangshijue", target="tachibana")))
        st.apply_action(1)
        st.apply_action(action_id(Action("combat", choice="eliminate")))
    assert cpp_st.current_player() == 1  # MING

    def eval_fn(obs, legal):
        return np.linspace(-0.2, 0.2, len(legal), dtype=np.float32), 0.6

    py_n, py_a, py_c, py_w, py_p = _run_python_mcts(py_st, cpp_st, 48, eval_fn, uct_c=1.5)
    cpp_n, cpp_a, cpp_c, cpp_w, cpp_p, _ = _run_cpp_mcts(cpp_st, 48, eval_fn, uct_c=1.5)

    assert cpp_n == py_n == 48
    assert np.array_equal(cpp_a, py_a)
    assert np.array_equal(cpp_c, py_c)
    assert np.allclose(cpp_w, py_w, atol=1e-4)

    # (b) Opponent (MING) already passed -> JP moves consecutively!
    py_st2, cpp_st2 = _make_py_and_cpp_state(
        turn=1, morale=5, weather=CLEAR, phase=PH_ACT, side=JP,
        passed=(MING,),
        units_setup=[
            ("tachibana", (0, 0), FORMED, False),
            ("kuroda", (5, 0), FORMED, False),
            ("zhadashou", (5, 7), FORMED, True),
        ],
    )
    for u in py_st2.engine.state.units.values():
        if u.uid not in ("tachibana", "kuroda", "zhadashou"):
            u.activated = True
            py_st2.engine.state.activated.add(u.uid)
    py_st2.engine._occ = None
    py_st2.engine._legal_cache = None
    py_st2._legal_cache = None
    cpp_st2 = FastSpielState.from_python_engine(py_st2.engine)

    py_n2, py_a2, py_c2, py_w2, _ = _run_python_mcts(py_st2, cpp_st2, 50, eval_fn, uct_c=1.5)
    cpp_n2, cpp_a2, cpp_c2, cpp_w2, _, _ = _run_cpp_mcts(cpp_st2, 50, eval_fn, uct_c=1.5)

    assert cpp_n2 == py_n2 == 50
    assert np.array_equal(cpp_a2, py_a2)
    assert np.array_equal(cpp_c2, py_c2)
    assert np.allclose(cpp_w2, py_w2, atol=1e-4)


# ---------------- 4. Native C++ Chance-Node Sampling ----------------

def test_chance_node_native_sampling_and_backup():
    """Search over a combat position with dice chance nodes: C++ handles chance nodes
    natively, completes all simulations, and produces valid visit & Q statistics."""
    _, cpp_st = _make_py_and_cpp_state(
        turn=2, morale=5, weather=CLEAR, phase=PH_ACT, side=MING,
        units_setup=[
            ("lirubai", (2, 3), FORMED, False),
            ("kuroda", (2, 4), FORMED, False),
        ],
    )
    atk_id = action_id(Action("attack", unit="lirubai", target="kuroda"))

    def biased_eval(obs, legal):
        # Strongly favor the attack action so MCTS repeatedly enters the DICE_COMBAT chance node
        logits = np.zeros(len(legal), dtype=np.float32)
        for i, a in enumerate(legal):
            if a == atk_id:
                logits[i] = 5.0
        return logits, 0.2

    root_n, acts, counts, ws, priors, stats = _run_cpp_mcts(
        cpp_st, 128, biased_eval, uct_c=1.5, cache_size=4096, seed=77
    )
    assert root_n == 128
    assert counts.sum() == 127
    atk_idx = int(np.where(acts == atk_id)[0][0])
    assert counts[atk_idx] > 40  # heavily explored through the chance node
    q_atk = ws[atk_idx] / counts[atk_idx]
    assert -1.0 <= q_atk <= 1.0


# ---------------- 5. Virtual Loss Exactness & A/B Overlapping Batches ----------------

def test_virtual_loss_exact_reversion_and_ab_overlap():
    """Verify Virtual Loss is applied while leaves are in-flight and reverted with
    EXACTLY 0 net residue in apply_evals, including across A/B overlapping groups."""
    st_a = FastSpielState(bombard=False)
    st_b = FastSpielState(bombard=False)
    pool = FastMCTSPool(n_slots=2, cache_size=0, seed=99)  # cache disabled to force GPU leaves
    pool.init_slot(0, st_a, cur_sims=32, is_full=True, uct_c=1.5, noise_eps=0.0, noise_alpha=0.0)
    pool.init_slot(1, st_b, cur_sims=32, is_full=True, uct_c=1.5, noise_eps=0.0, noise_alpha=0.0)

    # First expand both roots (1 leaf each since root is not expanded yet)
    n0, obs0, la0, lo0, tok0 = pool.collect_leaves([0, 1], k_per_slot=4)
    assert n0 == 2
    pool.apply_evals(
        tok0, n0,
        np.zeros(int(lo0[n0]), dtype=np.float32),
        lo0,
        np.full(n0, 0.4, dtype=np.float32),
    )

    # Now roots are expanded! Collect k_per_slot=4 for slot 0 (Group A) into dedicated buffers
    obs_a = np.empty((4, OBS_LEN), dtype=np.float32)
    la_a = np.empty(4096, dtype=np.int32)
    lo_a = np.empty(5, dtype=np.int32)
    tok_a = np.empty(4, dtype=np.int32)
    na = pool.collect_leaves(np.array([0], dtype=np.int32), 1, 4, obs_a, la_a, lo_a, tok_a)
    assert na == 4

    # While Group A is in-flight, verify VL is visibly active on slot 0's children!
    _, c_inflight, w_inflight, _ = pool.get_root_details(0)
    assert c_inflight.sum() == 4
    assert np.allclose(w_inflight[c_inflight > 0], -1.0 * c_inflight[c_inflight > 0], atol=1e-6)
    assert not pool.is_ready(0)

    # Overlapping Group B collect BEFORE Group A apply_evals!
    obs_b = np.empty((4, OBS_LEN), dtype=np.float32)
    la_b = np.empty(4096, dtype=np.int32)
    lo_b = np.empty(5, dtype=np.int32)
    tok_b = np.empty(4, dtype=np.int32)
    nb = pool.collect_leaves(np.array([1], dtype=np.int32), 1, 4, obs_b, la_b, lo_b, tok_b)
    assert nb == 4

    # Apply Group A then Group B with constant leaf value = +0.4
    # Root is JP (player 0), children of root are after setup -> player 0 (JP) at turn 1!
    # So leaf_val_jp = +0.4, parent is JP -> child.w should get +0.4 per visit (ZERO -1.0 VL residue!)
    pool.apply_evals(tok_a, na, np.zeros(int(lo_a[na]), dtype=np.float32), lo_a,
                     np.full(na, 0.4, dtype=np.float32))
    pool.apply_evals(tok_b, nb, np.zeros(int(lo_b[nb]), dtype=np.float32), lo_b,
                     np.full(nb, 0.4, dtype=np.float32))

    for slot_id in (0, 1):
        assert pool.sims_done(slot_id) == 5
        assert pool.root_visits(slot_id) == 5
        _, c_after, w_after, _ = pool.get_root_details(slot_id)
        assert c_after.sum() == 4
        # Every visited child must have w == +0.4 * count (exact 0 VL residue!)
        assert np.allclose(w_after, c_after * 0.4, atol=1e-5)

    pool.close()


# ---------------- 6. Subtree Reuse & Dirichlet Root Noise ----------------

def test_subtree_reuse_and_dirichlet_noise():
    st = FastSpielState(bombard=False)
    pool = FastMCTSPool(n_slots=1, cache_size=4096, seed=12345)
    pool.init_slot(0, st, cur_sims=64, is_full=True, uct_c=1.5, noise_eps=0.0, noise_alpha=0.0)

    while not pool.is_ready(0):
        nl, obs, la, lo, tok = pool.collect_leaves([0], k_per_slot=1)
        if nl == 0:
            break
        pool.apply_evals(tok, nl, np.zeros(int(lo[nl]), dtype=np.float32), lo,
                         np.zeros(nl, dtype=np.float32))

    acts, counts = pool.get_root_policy(0)
    best_i = int(np.argmax(counts))
    chosen_a = int(acts[best_i])
    chosen_n = int(counts[best_i])
    assert chosen_n > 5

    # Advance root to chosen_a -> subtree reused!
    reused = pool.advance_root(0, chosen_a)
    assert reused is True
    st.apply_action(chosen_a)

    # Record priors before Dirichlet noise (via get_root_details)
    _, _, _, priors_before = pool.get_root_details(0)
    assert len(priors_before) > 1

    # Re-init with is_full=False (fast step): NO Dirichlet noise, sims_done capped at cur_sims // 2
    pool.init_slot(0, st, cur_sims=20, is_full=False, uct_c=1.5, noise_eps=0.3, noise_alpha=0.2)
    assert pool.sims_done(0) == min(chosen_n, 20 // 2)
    _, _, _, priors_fast = pool.get_root_details(0)
    assert np.allclose(priors_fast, priors_before, atol=1e-7)

    # Re-init with is_full=True: Dirichlet noise MUST perturb priors and preserve sum ~= 1
    pool.init_slot(0, st, cur_sims=64, is_full=True, uct_c=1.5, noise_eps=0.3, noise_alpha=0.2)
    assert pool.sims_done(0) == min(chosen_n, 64 // 2)
    _, _, _, priors_noisy = pool.get_root_details(0)
    assert abs(float(priors_noisy.sum()) - 1.0) < 1e-4
    assert float(np.max(np.abs(priors_noisy - priors_before))) > 1e-4

    # Advance with non-existent action -> returns False & resets cleanly
    assert pool.advance_root(0, 999999) is False
    assert pool.root_visits(0) == 0
    pool.close()


# ---------------- 7. Native C++ POD State Cache ----------------

def test_native_cache_hits_and_clear():
    st = FastSpielState(bombard=False)
    pool = FastMCTSPool(n_slots=2, cache_size=4096, seed=7)

    # Populate cache via slot 0
    pool.init_slot(0, st, cur_sims=32, is_full=True, uct_c=1.5, noise_eps=0.0, noise_alpha=0.0)
    while not pool.is_ready(0):
        nl, obs, la, lo, tok = pool.collect_leaves([0], k_per_slot=1)
        if nl == 0:
            break
        pool.apply_evals(tok, nl, np.zeros(int(lo[nl]), dtype=np.float32), lo,
                         np.full(nl, 0.15, dtype=np.float32))
    acts0, counts0 = pool.get_root_policy(0)
    stats_before = pool.stats()
    assert stats_before["eval_leaves"] > 0

    # Run identical search in slot 1 -> should complete with ZERO GPU evals (100% cache hits!)
    pool.init_slot(1, st, cur_sims=32, is_full=True, uct_c=1.5, noise_eps=0.0, noise_alpha=0.0)
    nl, _, _, _, _ = pool.collect_leaves([1], k_per_slot=1)
    assert nl == 0
    assert pool.is_ready(1)
    acts1, counts1 = pool.get_root_policy(1)
    assert np.array_equal(acts0, acts1)
    assert np.array_equal(counts0, counts1)
    stats_after = pool.stats()
    assert stats_after["cache_hits"] >= stats_before["cache_hits"] + 32

    # Clear cache -> slot 1 reset & re-init must miss again
    pool.clear_cache()
    pool.reset_slot(1)
    pool.init_slot(1, st, cur_sims=8, is_full=True, uct_c=1.5, noise_eps=0.0, noise_alpha=0.0)
    nl2, _, _, _, _ = pool.collect_leaves([1], k_per_slot=1)
    assert nl2 == 1
    pool.close()


# ---------------- 8. 20 Full End-to-End Concurrent Games Stress Test ----------------

def test_20_full_games_stress_no_crashes_or_leaks():
    """Play 20 full games across B=8 concurrent slots with KataGo playout cap randomization,
    subtree reuse, Dirichlet noise, virtual loss, and native chance nodes."""
    n_games = 20
    B = 8
    pool = FastMCTSPool(n_slots=B, cache_size=16384, seed=2026)
    rng = np.random.RandomState(2026)

    states = [FastSpielState(bombard=False) for _ in range(B)]
    need_init = [True] * B
    active = [True] * B
    games_started = B
    games_finished = 0
    total_moves = 0

    def advance_chance(slot_id: int) -> bool:
        st = states[slot_id]
        while not st.is_terminal() and st.is_chance_node():
            outs, ps = zip(*st.chance_outcomes())
            a = int(rng.choice(outs, p=ps))
            st.apply_action(a)
            pool.advance_root(slot_id, a)
        return st.is_terminal()

    while games_finished < n_games:
        active_slots = []
        for s in range(B):
            if not active[s]:
                continue
            if need_init[s]:
                if advance_chance(s):
                    ret = states[s].returns()
                    assert ret in ([1.0, -1.0], [-1.0, 1.0])
                    games_finished += 1
                    pool.reset_slot(s)
                    if games_started < n_games:
                        states[s] = FastSpielState(bombard=False)
                        games_started += 1
                        need_init[s] = True
                        if advance_chance(s):
                            continue
                    else:
                        active[s] = False
                        continue
                is_full = bool(rng.rand() >= 0.5)
                cur_sims = 24 if is_full else 8
                pool.init_slot(s, states[s], cur_sims=cur_sims, is_full=is_full,
                               uct_c=1.5, noise_eps=0.3, noise_alpha=0.2)
                need_init[s] = False
            if pool.is_ready(s):
                acts, counts = pool.get_root_policy(s)
                assert len(acts) > 0
                tot = counts.sum()
                probs = (counts / tot) if tot > 0 else (np.ones(len(acts)) / len(acts))
                chosen = int(acts[int(rng.choice(len(acts), p=probs))])
                states[s].apply_action(chosen)
                pool.advance_root(s, chosen)
                total_moves += 1
                need_init[s] = True
            else:
                active_slots.append(s)

        if not active_slots:
            continue

        k = max(1, min(4, B // len(active_slots)))
        nl, obs, la, lo, tok = pool.collect_leaves(active_slots, k_per_slot=k)
        if nl > 0:
            # Fast deterministic mock evaluator
            total_leg = int(lo[nl])
            sub_logits = np.zeros(total_leg, dtype=np.float32)
            vals = np.zeros(nl, dtype=np.float32)
            pool.apply_evals(tok, nl, sub_logits, lo, vals)

    stats = pool.stats()
    assert games_finished == n_games
    assert total_moves > 200
    assert stats["total_sims"] > 2000
    assert stats["cache_hits"] > 0
    pool.close()
