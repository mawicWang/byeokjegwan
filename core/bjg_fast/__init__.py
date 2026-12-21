"""High-speed C++17 native engine wrapper for 碧蹄馆之战 (Byeokjegwan 1593).

Provides `FastSpielState` and `FastSpielGame` with an OpenSpiel-compatible API
that is 100% bit-for-bit identical to `rl.bjg_spiel.BjgState`.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent.parent
_CORE = _ROOT / "core"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_CORE) not in sys.path:
    sys.path.insert(0, str(_CORE))

from bjg_core import data as D  # noqa: E402
from bjg_core.state import (  # noqa: E402
    CLEAR, DEAD, DISRUPTED, FORMED, JP, MING, OFFBOARD, ONBOARD,
    PH_ACT, PH_ADVANCE, PH_BOMBARD, PH_COMBAT, PH_OVER, PH_SETUP, RAIN,
)
from rl.bjg_env import ACTIONS, N_ACTIONS  # noqa: E402

_DIR = Path(__file__).resolve().parent
_LIB_PATH = _DIR / "libbjg_fast.dylib"
if not _LIB_PATH.exists():
    subprocess.check_call(["bash", str(_DIR / "build.sh")])

_LIB = ctypes.CDLL(str(_LIB_PATH))

# Constants matching bjg_fast.cpp
_SIDE_MAP = {JP: 0, MING: 1}
_FACE_MAP = {FORMED: 0, DISRUPTED: 1}
_STATUS_MAP = {OFFBOARD: 0, ONBOARD: 1, DEAD: 2}
_WEATHER_MAP = {CLEAR: 0, RAIN: 1}
_PHASE_MAP = {
    PH_SETUP: 0,
    PH_BOMBARD: 1,
    PH_ACT: 2,
    PH_COMBAT: 3,
    PH_ADVANCE: 4,
    PH_OVER: 5,
}
_KEY_TARGETS = {"lirusong", "takakage", "ukita"}
_UNIT_INDEX = {uid: i for i, uid in enumerate(D.UNIT_IDS)}

# Action kind enum matching bjg_fast.cpp
_ACT_SETUP = 1
_ACT_BOMBARD = 2
_ACT_BOMBARD_SKIP = 3
_ACT_WAIT = 4
_ACT_RALLY = 5
_ACT_ATTACK = 6
_ACT_MOVE = 7
_ACT_MOVE_ATTACK = 8
_ACT_COMBAT_FLIP = 9
_ACT_COMBAT_ELIM = 10
_ACT_COMBAT_RETREAT = 11
_ACT_ADVANCE = 12
_ACT_ADVANCE_SKIP = 13

# C function signatures
_LIB.bjg_state_size.argtypes = []
_LIB.bjg_state_size.restype = ctypes.c_int

_LIB.bjg_obs_len.argtypes = []
_LIB.bjg_obs_len.restype = ctypes.c_int

_LIB.bjg_init.argtypes = [
    ctypes.c_void_p,  # unit_data
    ctypes.c_void_p,  # special_uids
    ctypes.c_int,     # init_morale
    ctypes.c_int,     # init_zhadashou_cell
    ctypes.c_int,     # star_cell
    ctypes.c_void_p, ctypes.c_int,  # hill_cells, n_hills
    ctypes.c_void_p, ctypes.c_int,  # stream_edges, n_streams
    ctypes.c_void_p, ctypes.c_int,  # bridge_edges, n_bridges
    ctypes.c_void_p, ctypes.c_int,  # jp_entries, n_jp_entries
    ctypes.c_void_p, ctypes.c_int,  # ming_entries, n_ming_entries
    ctypes.c_void_p, ctypes.c_int,  # tachibana_opts, n_tachibana_opts
    ctypes.c_void_p, ctypes.c_int,  # actions_flat, n_actions
]
_LIB.bjg_init.restype = ctypes.c_int

_LIB.bjg_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
_LIB.bjg_reset.restype = None

_LIB.bjg_clone.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_LIB.bjg_clone.restype = None

_LIB.bjg_is_terminal.argtypes = [ctypes.c_void_p]
_LIB.bjg_is_terminal.restype = ctypes.c_int

_LIB.bjg_is_chance_node.argtypes = [ctypes.c_void_p]
_LIB.bjg_is_chance_node.restype = ctypes.c_int

_LIB.bjg_current_player.argtypes = [ctypes.c_void_p]
_LIB.bjg_current_player.restype = ctypes.c_int

_LIB.bjg_returns.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_LIB.bjg_returns.restype = None

_LIB.bjg_legal_actions.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_LIB.bjg_legal_actions.restype = ctypes.c_int

_LIB.bjg_chance_outcomes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_LIB.bjg_chance_outcomes.restype = ctypes.c_int

_LIB.bjg_apply_action.argtypes = [ctypes.c_void_p, ctypes.c_int32]
_LIB.bjg_apply_action.restype = ctypes.c_int

_LIB.bjg_observation_tensor.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
_LIB.bjg_observation_tensor.restype = None

_LIB.bjg_load_engine_state.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
]
_LIB.bjg_load_engine_state.restype = None


def _cell_to_idx(c) -> int:
    return c[0] * D.COLS + c[1]


def _init_library() -> None:
    unit_data = np.zeros((len(D.UNIT_IDS), 9), dtype=np.int8)
    for i, uid in enumerate(D.UNIT_IDS):
        u = D.UNITS[uid]
        unit_data[i] = [
            _SIDE_MAP[u["side"]],
            u["f_atk"],
            u["f_def"],
            u["d_atk"],
            u["d_def"],
            u["entry"],
            -1 if u["shake"] is None else int(u["shake"]),
            1 if u["cavalry"] else 0,
            1 if uid in _KEY_TARGETS else 0,
        ]

    special_uids = np.array([
        _UNIT_INDEX["zhadashou"],
        _UNIT_INDEX["tachibana"],
        _UNIT_INDEX["yangyuan"],
        _UNIT_INDEX["lirusong"],
        _UNIT_INDEX["takakage"],
        _UNIT_INDEX["ukita"],
    ], dtype=np.int8)

    hill_cells = np.array([_cell_to_idx(c) for c in sorted(D.HILLS)], dtype=np.int8)
    stream_edges = np.array(
        [[_cell_to_idx(a), _cell_to_idx(b)] for a, b in sorted(D.STREAM_EDGES)],
        dtype=np.int8,
    )
    bridge_edges = np.array(
        [[_cell_to_idx(a), _cell_to_idx(b)] for a, b in sorted(D.BRIDGE_EDGES)],
        dtype=np.int8,
    )
    jp_entries = np.array(D.ENTRY[JP], dtype=np.int8)
    ming_entries = np.array(D.ENTRY[MING], dtype=np.int8)
    tachibana_opts = np.array(
        [_cell_to_idx(c) for c in D.INITIAL["tachibana_options"]],
        dtype=np.int8,
    )

    actions_flat = np.full((N_ACTIONS, 7), -1, dtype=np.int8)
    for idx, a in enumerate(ACTIONS):
        kind_s = a.kind
        if kind_s == "setup":
            k = _ACT_SETUP
        elif kind_s == "bombard":
            k = _ACT_BOMBARD
        elif kind_s == "bombard_skip":
            k = _ACT_BOMBARD_SKIP
        elif kind_s == "wait":
            k = _ACT_WAIT
        elif kind_s == "rally":
            k = _ACT_RALLY
        elif kind_s == "attack":
            k = _ACT_ATTACK
        elif kind_s == "move":
            k = _ACT_MOVE
        elif kind_s == "move_attack":
            k = _ACT_MOVE_ATTACK
        elif kind_s == "combat":
            if a.choice == "flip":
                k = _ACT_COMBAT_FLIP
            elif a.choice == "eliminate":
                k = _ACT_COMBAT_ELIM
            elif a.choice == "retreat":
                k = _ACT_COMBAT_RETREAT
            else:
                raise ValueError(f"Unknown combat choice: {a.choice}")
        elif kind_s == "advance":
            k = _ACT_ADVANCE
        elif kind_s == "advance_skip":
            k = _ACT_ADVANCE_SKIP
        else:
            raise ValueError(f"Unknown action kind: {kind_s}")

        u = _UNIT_INDEX[a.unit] if a.unit is not None else -1
        t = _UNIT_INDEX[a.target] if a.target is not None else -1
        c = _cell_to_idx(a.cell) if a.cell is not None else -1
        plen = len(a.path)
        p0 = _cell_to_idx(a.path[0]) if plen >= 1 else -1
        p1 = _cell_to_idx(a.path[1]) if plen >= 2 else -1
        actions_flat[idx] = [k, u, t, c, plen, p0, p1]

    rc = _LIB.bjg_init(
        unit_data.ctypes.data,
        special_uids.ctypes.data,
        int(D.INITIAL["morale"]),
        _cell_to_idx(D.INITIAL["zhadashou"]),
        _cell_to_idx(D.STAR),
        hill_cells.ctypes.data, len(hill_cells),
        stream_edges.ctypes.data, len(stream_edges),
        bridge_edges.ctypes.data, len(bridge_edges),
        jp_entries.ctypes.data, len(jp_entries),
        ming_entries.ctypes.data, len(ming_entries),
        tachibana_opts.ctypes.data, len(tachibana_opts),
        actions_flat.ctypes.data, N_ACTIONS,
    )
    if rc != 0:
        raise RuntimeError(f"bjg_init failed with code {rc}")


_init_library()

STATE_SIZE: int = _LIB.bjg_state_size()
OBS_LEN: int = _LIB.bjg_obs_len()
OBS_SHAPE: tuple[int, ...] = (OBS_LEN,)
_StateBuf = ctypes.c_uint8 * STATE_SIZE

# Scratch buffers (single-threaded fast path)
_LEGAL_SCRATCH = np.empty(4096, dtype=np.int32)
_LEGAL_SCRATCH_PTR = _LEGAL_SCRATCH.ctypes.data
_CHANCE_ACTS = (ctypes.c_int32 * 4)()
_CHANCE_PROBS = (ctypes.c_double * 4)()
_RET_BUF = (ctypes.c_double * 2)()

# Bind C functions locally for minimal attribute lookup overhead
_c_reset = _LIB.bjg_reset
_c_is_terminal = _LIB.bjg_is_terminal
_c_is_chance_node = _LIB.bjg_is_chance_node
_c_current_player = _LIB.bjg_current_player
_c_returns = _LIB.bjg_returns
_c_legal_actions = _LIB.bjg_legal_actions
_c_chance_outcomes = _LIB.bjg_chance_outcomes
_c_apply_action = _LIB.bjg_apply_action
_c_obs_tensor = _LIB.bjg_observation_tensor


class FastSpielState:
    """OpenSpiel-compatible state backed by a flat POD C++17 struct."""

    __slots__ = ("_buf", "_legal_cache")

    def __init__(self, bombard: bool = False, _buf=None, _legal_cache=None):
        if _buf is not None:
            self._buf = _buf
            self._legal_cache = _legal_cache
        else:
            self._buf = _StateBuf()
            _c_reset(self._buf, 1 if bombard else 0)
            self._legal_cache = None

    def clone(self) -> "FastSpielState":
        # Flat C memcpy of the POD FastState struct
        new_buf = _StateBuf.from_buffer_copy(self._buf)
        return FastSpielState(_buf=new_buf, _legal_cache=self._legal_cache)

    def is_terminal(self) -> bool:
        return bool(_c_is_terminal(self._buf))

    def is_chance_node(self) -> bool:
        return bool(_c_is_chance_node(self._buf))

    def current_player(self) -> int:
        return _c_current_player(self._buf)

    def legal_actions(self, player: int | None = None) -> list[int]:
        if player is not None and player != _c_current_player(self._buf):
            return []
        if self._legal_cache is None:
            n = _c_legal_actions(self._buf, _LEGAL_SCRATCH_PTR)
            self._legal_cache = _LEGAL_SCRATCH[:n].tolist()
        return self._legal_cache

    def chance_outcomes(self) -> list[tuple[int, float]]:
        n = _c_chance_outcomes(self._buf, _CHANCE_ACTS, _CHANCE_PROBS)
        return [(_CHANCE_ACTS[i], _CHANCE_PROBS[i]) for i in range(n)]

    def apply_action(self, action: int) -> None:
        rc = _c_apply_action(self._buf, int(action))
        if rc != 0:
            raise ValueError(f"Illegal action {action} (rc={rc})")
        self._legal_cache = None

    def returns(self) -> list[float]:
        _c_returns(self._buf, _RET_BUF)
        return [_RET_BUF[0], _RET_BUF[1]]

    def observation_tensor(self, player: int | None = None) -> np.ndarray:
        if player is None:
            player = _c_current_player(self._buf)
        out = np.empty(OBS_LEN, dtype=np.float32)
        _c_obs_tensor(self._buf, int(player), out.ctypes.data)
        return out

    @classmethod
    def from_python_engine(cls, gm) -> "FastSpielState":
        """Create a FastSpielState mirroring a Python `bjg_core.Game` state."""
        s = gm.state
        st = cls(bombard=bool(s.opts.get("bombard", False)))
        n = len(D.UNIT_IDS)
        face = np.zeros(n, dtype=np.int8)
        status = np.zeros(n, dtype=np.int8)
        cell = np.full(n, -1, dtype=np.int8)
        activated = np.zeros(n, dtype=np.uint8)
        for i, uid in enumerate(D.UNIT_IDS):
            u = s.units[uid]
            face[i] = _FACE_MAP[u.face]
            status[i] = _STATUS_MAP[u.status]
            cell[i] = _cell_to_idx(u.cell) if u.cell is not None else -1
            activated[i] = 1 if u.activated else 0

        passed_mask = (1 if JP in s.passed else 0) | (2 if MING in s.passed else 0)
        winner = -1 if s.winner is None else _SIDE_MAP[s.winner]

        cb = s.combat
        cb_active = 1 if cb is not None else 0
        cb_att = _UNIT_INDEX[cb["attacker"]] if cb else -1
        cb_def = _UNIT_INDEX[cb["defender"]] if cb else -1
        cb_contribs = np.array(
            [_UNIT_INDEX[uid] for uid in (cb["contributors"] if cb else [])],
            dtype=np.int8,
        )

        adv_q = np.array([_UNIT_INDEX[uid] for uid in s.advance_queue], dtype=np.int8)
        adv_cell = _cell_to_idx(s.advance_cell) if s.advance_cell is not None else -1

        ab = s.after_bombard
        ab_unit = _UNIT_INDEX[ab["unit"]] if ab else -1
        ab_tgt = _UNIT_INDEX[ab["attack_target"]] if (ab and ab.get("attack_target")) else -1
        ab_crossed = 1 if (ab and ab.get("crossed_stream")) else 0

        _LIB.bjg_load_engine_state(
            st._buf,
            int(s.turn), _WEATHER_MAP[s.weather], int(s.morale),
            _PHASE_MAP[s.phase], _SIDE_MAP[s.side_to_move], winner,
            passed_mask, 1 if s.opts.get("bombard", False) else 0,
            face.ctypes.data, status.ctypes.data, cell.ctypes.data, activated.ctypes.data,
            cb_active, cb_att, cb_def,
            cb_contribs.ctypes.data, len(cb_contribs),
            adv_q.ctypes.data, len(adv_q), adv_cell,
            int(s.bombard_shots), ab_unit, ab_tgt, ab_crossed,
        )
        st._legal_cache = None
        return st


class FastSpielGame:
    """Thin OpenSpiel-like game factory for FastSpielState."""

    def __init__(self, bombard: bool = False):
        self.bombard = bool(bombard)

    def new_initial_state(self) -> FastSpielState:
        return FastSpielState(bombard=self.bombard)


__all__ = [
    "FastSpielState",
    "FastSpielGame",
    "N_ACTIONS",
    "OBS_LEN",
    "OBS_SHAPE",
    "STATE_SIZE",
]
