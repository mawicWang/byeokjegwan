"""High-speed C++17 native engine wrapper for 碧蹄馆之战 (Byeokjegwan 1593).

Provides `FastSpielState` and `FastSpielGame` with an OpenSpiel-compatible API
that is 100% bit-for-bit identical to `rl.bjg_spiel.BjgState`.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:  # 允许无 numpy 的系统 Python（如 Godot core/server.py）使用单核心引擎
    np = None  # type: ignore[assignment]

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
    Event,
)
from rl.bjg_env import ACTIONS, N_ACTIONS, action_id  # noqa: E402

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
_SIDE_FROM_INT = {0: JP, 1: MING}
_FACE_FROM_INT = {0: FORMED, 1: DISRUPTED}
_STATUS_FROM_INT = {0: OFFBOARD, 1: ONBOARD, 2: DEAD}
_WEATHER_FROM_INT = {0: CLEAR, 1: RAIN}
_PHASE_FROM_INT = {
    0: PH_SETUP,
    1: PH_BOMBARD,
    2: PH_ACT,
    3: PH_COMBAT,
    4: PH_ADVANCE,
    5: PH_OVER,
}
_WIN_REASON_TO_INT = {
    None: 0,
    "morale_below_1": 1,
    "takakage_dead": 2,
    "ukita_dead": 3,
    "morale_above_8": 4,
    "lirusong_dead": 5,
    "turn8_track": 6,
}
_WIN_REASON_FROM_INT = {v: k for k, v in _WIN_REASON_TO_INT.items()}
_TERRAIN_FROM_INT = {0: "none", 1: "advantage", 2: "disadvantage"}
_REASON_FROM_INT = {
    0: None,
    1: "hill",
    2: "rally",
    3: "combat",
    4: "hill_move",
    5: "retreat",
    6: "retreat_hill",
    7: "star_ring6",
    8: "star_empty2",
    9: "combat_disrupted",
    10: "no_options",
    11: "cell_occupied",
}
_REASON_TO_INT = {v: k for k, v in _REASON_FROM_INT.items() if v is not None}

# Dice kinds matching bjg_fast.cpp
_DICE_KIND_FROM_INT = {1: "weather", 2: "combat", 3: "rally", 4: "bombard"}


class _EngineEvent(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint8),
        ("a", ctypes.c_int8),
        ("b", ctypes.c_int8),
        ("c", ctypes.c_int8),
        ("d", ctypes.c_int8),
        ("e", ctypes.c_int8),
        ("f", ctypes.c_int8),
        ("g", ctypes.c_int8),
        ("h", ctypes.c_int8),
        ("i", ctypes.c_int8),
        ("j", ctypes.c_int8),
        ("k", ctypes.c_int8),
        ("l", ctypes.c_int8),
        ("m", ctypes.c_int8),
        ("pad0", ctypes.c_int8),
        ("pad1", ctypes.c_int8),
    ]


_DICE_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_uint8, ctypes.c_int,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
)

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

_LIB.bjg_set_win_reason.argtypes = [ctypes.c_void_p, ctypes.c_int]
_LIB.bjg_set_win_reason.restype = None

_LIB.bjg_event_size.argtypes = []
_LIB.bjg_event_size.restype = ctypes.c_int

_LIB.bjg_dump_engine_state.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,  # out_scalars (19 ints)
    ctypes.c_void_p,  # out_unit_face
    ctypes.c_void_p,  # out_unit_status
    ctypes.c_void_p,  # out_unit_cell
    ctypes.c_void_p,  # out_unit_activated
    ctypes.c_void_p,  # out_combat_contribs
    ctypes.c_void_p,  # out_advance_queue
]
_LIB.bjg_dump_engine_state.restype = None

_LIB.bjg_step_direct.argtypes = [
    ctypes.c_void_p, ctypes.c_int32,
    _DICE_CB_TYPE, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
_LIB.bjg_step_direct.restype = ctypes.c_int

_LIB.bjg_is_fear.argtypes = [ctypes.c_void_p, ctypes.c_int]
_LIB.bjg_is_fear.restype = ctypes.c_int

_LIB.bjg_is_fear_raw.argtypes = [ctypes.c_int, ctypes.c_int]
_LIB.bjg_is_fear_raw.restype = ctypes.c_int

_LIB.bjg_first_player.argtypes = [ctypes.c_void_p]
_LIB.bjg_first_player.restype = ctypes.c_int

_LIB.bjg_flank_bonus.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
_LIB.bjg_flank_bonus.restype = ctypes.c_int

_LIB.bjg_retreat_cells.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
_LIB.bjg_retreat_cells.restype = ctypes.c_int

_LIB.bjg_apply_move_direct.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
_LIB.bjg_apply_move_direct.restype = None

_LIB.bjg_resolve_attack_direct.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _DICE_CB_TYPE, ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
_LIB.bjg_resolve_attack_direct.restype = ctypes.c_int

_LIB.bjg_begin_turn_direct.argtypes = [
    ctypes.c_void_p, _DICE_CB_TYPE, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
_LIB.bjg_begin_turn_direct.restype = ctypes.c_int

_LIB.bjg_end_action_direct.argtypes = [
    ctypes.c_void_p, _DICE_CB_TYPE, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
_LIB.bjg_end_action_direct.restype = ctypes.c_int

_LIB.bjg_prune_advance_direct.argtypes = [
    ctypes.c_void_p, _DICE_CB_TYPE, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
_LIB.bjg_prune_advance_direct.restype = ctypes.c_int

_LIB.bjg_morale_shift_direct.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
_LIB.bjg_morale_shift_direct.restype = None

_LIB.bjg_eliminate_direct.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
_LIB.bjg_eliminate_direct.restype = None


def _cell_to_idx(c) -> int:
    r, col = int(c[0]), int(c[1])
    if not (0 <= r < D.ROWS and 0 <= col < D.COLS):
        raise ValueError(f"out-of-board cell coordinate: {(r, col)}")
    return r * D.COLS + col


def _idx_to_cell(idx: int) -> tuple[int, int]:
    return (idx // D.COLS, idx % D.COLS)


def _idx_to_list(idx: int) -> list[int]:
    return [idx // D.COLS, idx % D.COLS]


def _c_i8_array(values):
    arr = (ctypes.c_int8 * len(values))()
    for i, v in enumerate(values):
        arr[i] = int(v)
    return arr


def _init_library() -> None:
    unit_vals: list[int] = []
    for uid in D.UNIT_IDS:
        u = D.UNITS[uid]
        unit_vals.extend((
            _SIDE_MAP[u["side"]],
            u["f_atk"],
            u["f_def"],
            u["d_atk"],
            u["d_def"],
            u["entry"],
            -1 if u["shake"] is None else int(u["shake"]),
            1 if u["cavalry"] else 0,
            1 if uid in _KEY_TARGETS else 0,
        ))
    unit_data = _c_i8_array(unit_vals)

    special_uids = _c_i8_array([
        _UNIT_INDEX["zhadashou"],
        _UNIT_INDEX["tachibana"],
        _UNIT_INDEX["yangyuan"],
        _UNIT_INDEX["lirusong"],
        _UNIT_INDEX["takakage"],
        _UNIT_INDEX["ukita"],
    ])

    hill_cells = _c_i8_array([_cell_to_idx(c) for c in sorted(D.HILLS)])
    stream_flat = [x for a, b in sorted(D.STREAM_EDGES) for x in (_cell_to_idx(a), _cell_to_idx(b))]
    stream_edges = _c_i8_array(stream_flat)
    bridge_flat = [x for a, b in sorted(D.BRIDGE_EDGES) for x in (_cell_to_idx(a), _cell_to_idx(b))]
    bridge_edges = _c_i8_array(bridge_flat)
    jp_entries = _c_i8_array([x for r, c in D.ENTRY[JP] for x in (r, c)])
    ming_entries = _c_i8_array([x for r, c in D.ENTRY[MING] for x in (r, c)])
    tachibana_opts = _c_i8_array([_cell_to_idx(c) for c in D.INITIAL["tachibana_options"]])

    actions_flat = (ctypes.c_int8 * (N_ACTIONS * 7))()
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
        base = idx * 7
        actions_flat[base + 0] = k
        actions_flat[base + 1] = u
        actions_flat[base + 2] = t
        actions_flat[base + 3] = c
        actions_flat[base + 4] = plen
        actions_flat[base + 5] = p0
        actions_flat[base + 6] = p1

    rc = _LIB.bjg_init(
        ctypes.addressof(unit_data),
        ctypes.addressof(special_uids),
        int(D.INITIAL["morale"]),
        _cell_to_idx(D.INITIAL["zhadashou"]),
        _cell_to_idx(D.STAR),
        ctypes.addressof(hill_cells), len(D.HILLS),
        ctypes.addressof(stream_edges), len(D.STREAM_EDGES),
        ctypes.addressof(bridge_edges), len(D.BRIDGE_EDGES),
        ctypes.addressof(jp_entries), len(D.ENTRY[JP]),
        ctypes.addressof(ming_entries), len(D.ENTRY[MING]),
        ctypes.addressof(tachibana_opts), len(D.INITIAL["tachibana_options"]),
        ctypes.addressof(actions_flat), N_ACTIONS,
    )
    if rc != 0:
        raise RuntimeError(f"bjg_init failed with code {rc}")


_init_library()

STATE_SIZE: int = _LIB.bjg_state_size()
OBS_LEN: int = _LIB.bjg_obs_len()
OBS_SHAPE: tuple[int, ...] = (OBS_LEN,)
_StateBuf = ctypes.c_uint8 * STATE_SIZE

# Scratch buffers (zero-numpy, single-threaded fast path)
_LEGAL_SCRATCH = (ctypes.c_int32 * 4096)()
_LEGAL_SCRATCH_PTR = ctypes.addressof(_LEGAL_SCRATCH)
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
            self._legal_cache = list(_LEGAL_SCRATCH[:n])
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
        sync_from_python(st._buf, s)
        st._legal_cache = None
        return st


class FastSpielGame:
    """Thin OpenSpiel-like game factory for FastSpielState."""

    def __init__(self, bombard: bool = False):
        self.bombard = bool(bombard)

    def new_initial_state(self) -> FastSpielState:
        return FastSpielState(bombard=self.bombard)


# ---------------- Single-Core Bridge for bjg_core.Game ----------------

assert ctypes.sizeof(_EngineEvent) == _LIB.bjg_event_size(), (
    f"EngineEvent size mismatch: py={ctypes.sizeof(_EngineEvent)} c={_LIB.bjg_event_size()}"
)

_MAX_STEP_EVENTS = 64
_N_UNITS = len(D.UNIT_IDS)
_EV_BUF = (_EngineEvent * _MAX_STEP_EVENTS)()
_OUT_SCALARS = (ctypes.c_int * 19)()
_OUT_FACE = (ctypes.c_int8 * _N_UNITS)()
_OUT_STATUS = (ctypes.c_int8 * _N_UNITS)()
_OUT_CELL = (ctypes.c_int8 * _N_UNITS)()
_OUT_ACT = (ctypes.c_uint8 * _N_UNITS)()
_OUT_CONTRIBS = (ctypes.c_int8 * 6)()
_OUT_ADV_Q = (ctypes.c_int8 * 6)()
_OUT_RETREAT = (ctypes.c_int8 * 6)()

_IN_FACE = (ctypes.c_int8 * _N_UNITS)()
_IN_STATUS = (ctypes.c_int8 * _N_UNITS)()
_IN_CELL = (ctypes.c_int8 * _N_UNITS)()
_IN_ACT = (ctypes.c_uint8 * _N_UNITS)()
_IN_CONTRIBS = (ctypes.c_int8 * 6)()
_IN_ADV_Q = (ctypes.c_int8 * 6)()
_IN_PATH = (ctypes.c_int8 * 4)()


def reload_config() -> None:
    """Re-push static terrain/unit/action config to C++ (e.g. after D.reload_terrain)."""
    _init_library()


def new_state_buf(bombard: bool = False):
    buf = _StateBuf()
    _c_reset(buf, 1 if bombard else 0)
    return buf


def sync_from_python(buf, s) -> None:
    """Sync Python bjg_core.State -> C++ FastState buffer."""
    for i, uid in enumerate(D.UNIT_IDS):
        u = s.units[uid]
        _IN_FACE[i] = _FACE_MAP[u.face]
        _IN_STATUS[i] = _STATUS_MAP[u.status]
        _IN_CELL[i] = _cell_to_idx(u.cell) if u.cell is not None else -1
        _IN_ACT[i] = 1 if u.activated else 0

    passed_mask = (1 if JP in s.passed else 0) | (2 if MING in s.passed else 0)
    winner = -1 if s.winner is None else _SIDE_MAP[s.winner]

    cb = s.combat
    cb_active = 1 if cb is not None else 0
    cb_att = _UNIT_INDEX[cb["attacker"]] if cb else -1
    cb_def = _UNIT_INDEX[cb["defender"]] if cb else -1
    contribs = cb["contributors"] if cb else ()
    for i, uid in enumerate(contribs):
        _IN_CONTRIBS[i] = _UNIT_INDEX[uid]

    adv_len = len(s.advance_queue)
    for i, uid in enumerate(s.advance_queue):
        _IN_ADV_Q[i] = _UNIT_INDEX[uid]
    adv_cell = _cell_to_idx(s.advance_cell) if s.advance_cell is not None else -1

    ab = s.after_bombard
    ab_unit = _UNIT_INDEX[ab["unit"]] if ab else -1
    ab_tgt = _UNIT_INDEX[ab["attack_target"]] if (ab and ab.get("attack_target")) else -1
    ab_crossed = 1 if (ab and ab.get("crossed_stream")) else 0

    _LIB.bjg_load_engine_state(
        buf,
        int(s.turn), _WEATHER_MAP[s.weather], int(s.morale),
        _PHASE_MAP[s.phase], _SIDE_MAP[s.side_to_move], winner,
        passed_mask, 1 if s.opts.get("bombard", False) else 0,
        ctypes.addressof(_IN_FACE), ctypes.addressof(_IN_STATUS),
        ctypes.addressof(_IN_CELL), ctypes.addressof(_IN_ACT),
        cb_active, cb_att, cb_def,
        ctypes.addressof(_IN_CONTRIBS), len(contribs),
        ctypes.addressof(_IN_ADV_Q), adv_len, adv_cell,
        int(s.bombard_shots), ab_unit, ab_tgt, ab_crossed,
    )
    _LIB.bjg_set_win_reason(buf, _WIN_REASON_TO_INT.get(s.win_reason, 0))


def sync_to_python(buf, s) -> None:
    """Sync C++ FastState buffer -> Python bjg_core.State."""
    _LIB.bjg_dump_engine_state(
        buf,
        ctypes.addressof(_OUT_SCALARS),
        ctypes.addressof(_OUT_FACE),
        ctypes.addressof(_OUT_STATUS),
        ctypes.addressof(_OUT_CELL),
        ctypes.addressof(_OUT_ACT),
        ctypes.addressof(_OUT_CONTRIBS),
        ctypes.addressof(_OUT_ADV_Q),
    )
    sc = _OUT_SCALARS
    s.turn = int(sc[0])
    s.weather = _WEATHER_FROM_INT[int(sc[1])]
    s.morale = int(sc[2])
    s.phase = _PHASE_FROM_INT[int(sc[3])]
    s.side_to_move = _SIDE_FROM_INT[int(sc[4])]
    w = int(sc[5])
    s.winner = None if w < 0 else _SIDE_FROM_INT[w]
    s.win_reason = _WIN_REASON_FROM_INT.get(int(sc[6]))

    pm = int(sc[7])
    s.passed = set()
    if pm & 1:
        s.passed.add(JP)
    if pm & 2:
        s.passed.add(MING)

    s.activated = set()
    for i, uid in enumerate(D.UNIT_IDS):
        u = s.units[uid]
        u.face = _FACE_FROM_INT[int(_OUT_FACE[i])]
        st = _STATUS_FROM_INT[int(_OUT_STATUS[i])]
        u.status = st
        c_idx = int(_OUT_CELL[i])
        u.cell = _idx_to_cell(c_idx) if c_idx >= 0 else None
        act = bool(_OUT_ACT[i])
        u.activated = act
        if act:
            s.activated.add(uid)
        if st != OFFBOARD:
            u.entered = True

    adv_len = int(sc[13])
    s.advance_queue = [D.UNIT_IDS[int(_OUT_ADV_Q[i])] for i in range(adv_len)]
    adv_c = int(sc[14])
    s.advance_cell = _idx_to_cell(adv_c) if adv_c >= 0 else None

    if int(sc[9]):
        att_uid = D.UNIT_IDS[int(sc[10])]
        def_uid = D.UNIT_IDS[int(sc[11])]
        clen = int(sc[12])
        contribs = [D.UNIT_IDS[int(_OUT_CONTRIBS[i])] for i in range(clen)]
        d_cell = s.units[def_uid].cell if s.phase == PH_COMBAT else s.advance_cell
        s.combat = {
            "attacker": att_uid,
            "defender": def_uid,
            "win": True,
            "contributors": contribs,
            "defender_cell": d_cell,
        }
    else:
        s.combat = None

    s.bombard_shots = int(sc[15])
    ab_u = int(sc[16])
    if ab_u >= 0:
        ab_t = int(sc[17])
        s.after_bombard = {
            "unit": D.UNIT_IDS[ab_u],
            "attack_target": D.UNIT_IDS[ab_t] if ab_t >= 0 else None,
            "crossed_stream": bool(sc[18]),
        }
    else:
        s.after_bombard = None


def _decode_events(n_events: int, custom_reason: str | None = None) -> list[Event]:
    out: list[Event] = []
    uids = D.UNIT_IDS
    for idx in range(n_events):
        ev = _EV_BUF[idx]
        k = ev.kind
        if k == 1:  # EV_SETUP
            out.append(Event("setup", {"unit": uids[ev.a], "cell": _idx_to_list(ev.b)}))
        elif k == 2:  # EV_TURN
            out.append(Event("turn", {"turn": int(ev.a)}))
        elif k == 3:  # EV_WEATHER
            dice = [int(ev.g), int(ev.h)] if ev.d == 2 else []
            out.append(Event("weather", {
                "turn": int(ev.a), "weather": _WEATHER_FROM_INT[int(ev.b)], "dice": dice,
            }))
        elif k == 4:  # EV_REINFORCE
            t = int(ev.a)
            queue = [u for u in uids if D.UNITS[u]["entry"] == t]
            out.append(Event("reinforce", {"turn": t, "units": queue}))
        elif k == 5:  # EV_ACTION_PHASE
            out.append(Event("action_phase", {
                "turn": int(ev.a), "first": _SIDE_FROM_INT[int(ev.b)],
            }))
        elif k == 6:  # EV_PASS
            out.append(Event("pass", {
                "side": _SIDE_FROM_INT[int(ev.a)], "reason": _REASON_FROM_INT[int(ev.c)],
            }))
        elif k == 7:  # EV_END_PHASE
            out.append(Event("end_phase", {"turn": int(ev.a)}))
        elif k == 8:  # EV_ENTER
            out.append(Event("enter", {"unit": uids[ev.a], "cell": _idx_to_list(ev.b)}))
        elif k == 9:  # EV_MOVE
            path = [_idx_to_list(ev.e)]
            if ev.d >= 2:
                path.append(_idx_to_list(ev.f))
            out.append(Event("move", {"unit": uids[ev.a], "path": path}))
        elif k == 10:  # EV_FLIP
            out.append(Event("flip", {"unit": uids[ev.a], "reason": _REASON_FROM_INT[int(ev.c)]}))
        elif k == 11:  # EV_MORALE
            rsn = _REASON_FROM_INT.get(int(ev.c))
            if rsn is None:
                rsn = custom_reason or ""
            out.append(Event("morale", {"value": int(ev.b), "delta": int(ev.d), "reason": rsn}))
        elif k == 12:  # EV_ELIMINATE
            rsn = _REASON_FROM_INT.get(int(ev.c))
            if rsn is None:
                rsn = custom_reason or ""
            out.append(Event("eliminate", {"unit": uids[ev.a], "reason": rsn}))
        elif k == 13:  # EV_GAME_OVER
            out.append(Event("game_over", {
                "winner": _SIDE_FROM_INT[int(ev.a)],
                "reason": _WIN_REASON_FROM_INT[int(ev.c)],
            }))
        elif k == 14:  # EV_COMBAT
            dice = [int(ev.j), int(ev.k)] if ev.l == 2 else [int(ev.j)]
            out.append(Event("combat", {
                "attacker": uids[ev.a],
                "defender": uids[ev.b],
                "base": int(ev.c),
                "flank": int(ev.d),
                "stream": bool(ev.e),
                "total": int(ev.f),
                "dice": dice,
                "die": int(ev.h),
                "terrain": _TERRAIN_FROM_INT[int(ev.g)],
                "defense": int(ev.i),
                "attacker_win": bool(ev.m),
            }))
        elif k == 15:  # EV_RETREAT
            out.append(Event("retreat", {
                "unit": uids[ev.a], "frm": _idx_to_list(ev.b), "to": _idx_to_list(ev.c),
            }))
        elif k == 16:  # EV_ADVANCE
            out.append(Event("advance", {"unit": uids[ev.a], "cell": _idx_to_list(ev.b)}))
        elif k == 17:  # EV_ADVANCE_SKIP
            rsn = _REASON_FROM_INT.get(int(ev.c))
            payload = {"unit": uids[ev.a]}
            if rsn is not None:
                payload["reason"] = rsn
            out.append(Event("advance_skip", payload))
        elif k == 18:  # EV_WAIT
            out.append(Event("wait", {"unit": uids[ev.a]}))
        elif k == 19:  # EV_RALLY
            out.append(Event("rally", {
                "unit": uids[ev.a],
                "dice": [int(ev.g), int(ev.h)],
                "friends": int(ev.c),
                "need": int(ev.d),
                "success": bool(ev.e),
            }))
        elif k == 20:  # EV_BOMBARD_ROLL
            out.append(Event("bombard_roll", {"die": int(ev.a), "shots": int(ev.b)}))
        elif k == 21:  # EV_BOMBARD
            out.append(Event("bombard", {"target": uids[ev.a], "shots_left": int(ev.c)}))
        elif k == 22:  # EV_BOMBARD_SKIP
            out.append(Event("bombard_skip", {}))
    return out


_ACTIVE_ROLL_FN = None
_ACTIVE_ERR_BOX: list[BaseException] = []


@_DICE_CB_TYPE
def _GLOBAL_DICE_CB(kind_i, n, unit_or_att, def_i, total, defense, terrain_i,
                    need, df, friends, turn, out_dice, _user):
    try:
        roll_fn = _ACTIVE_ROLL_FN
        kind = _DICE_KIND_FROM_INT[int(kind_i)]
        if kind == "weather":
            dice = roll_fn("weather", int(n), turn=int(turn))
        elif kind == "combat":
            dice = roll_fn(
                "combat", int(n),
                terrain=_TERRAIN_FROM_INT[int(terrain_i)],
                attacker=D.UNIT_IDS[int(unit_or_att)],
                defender=D.UNIT_IDS[int(def_i)],
                total=int(total), defense=int(defense),
            )
        elif kind == "rally":
            dice = roll_fn(
                "rally", int(n),
                unit=D.UNIT_IDS[int(unit_or_att)],
                need=int(need), df=int(df), friends=int(friends),
            )
        elif kind == "bombard":
            dice = roll_fn("bombard", int(n), unit=D.UNIT_IDS[int(unit_or_att)])
        else:
            raise ValueError(f"unknown dice kind {kind_i}")
        out_dice[0] = int(dice[0])
        if n > 1:
            out_dice[1] = int(dice[1])
        return 0
    except BaseException as exc:
        _ACTIVE_ERR_BOX.append(exc)
        return 1


def _call_with_dice(roll_fn, fn):
    global _ACTIVE_ROLL_FN
    prev_fn = _ACTIVE_ROLL_FN
    _ACTIVE_ROLL_FN = roll_fn
    _ACTIVE_ERR_BOX.clear()
    try:
        res = fn(_GLOBAL_DICE_CB)
        if _ACTIVE_ERR_BOX:
            raise _ACTIVE_ERR_BOX[0]
        return res
    finally:
        _ACTIVE_ROLL_FN = prev_fn
        _ACTIVE_ERR_BOX.clear()


def native_legal_actions(buf) -> list:
    n = _c_legal_actions(buf, _LEGAL_SCRATCH_PTR)
    return [ACTIONS[int(_LEGAL_SCRATCH[i])] for i in range(n)]


def native_step(buf, action, roll_fn) -> list[Event]:
    try:
        aid = action_id(action)
    except KeyError:
        return None  # signals illegal action to caller
    n_ev = ctypes.c_int(0)
    rc = _call_with_dice(
        roll_fn,
        lambda cb: _LIB.bjg_step_direct(
            buf, int(aid), cb, None, _EV_BUF, _MAX_STEP_EVENTS, ctypes.byref(n_ev),
        ),
    )
    if rc == -1:
        return None
    if rc != 0:
        raise RuntimeError(f"bjg_step_direct failed with rc={rc}")
    return _decode_events(n_ev.value)


def native_is_fear(morale: int, uid: str) -> bool:
    return bool(_LIB.bjg_is_fear_raw(int(morale), _UNIT_INDEX[uid]))


def native_first_player(buf) -> str:
    return _SIDE_FROM_INT[_LIB.bjg_first_player(buf)]


def native_flank_bonus(buf, att_uid: str, def_uid: str) -> tuple[int, list[str]]:
    cnt = _LIB.bjg_flank_bonus(
        buf, _UNIT_INDEX[att_uid], _UNIT_INDEX[def_uid], ctypes.addressof(_OUT_CONTRIBS),
    )
    return int(cnt), [D.UNIT_IDS[int(_OUT_CONTRIBS[i])] for i in range(cnt)]


def native_retreat_cells(buf, uid: str) -> list[tuple[int, int]]:
    cnt = _LIB.bjg_retreat_cells(buf, _UNIT_INDEX[uid], ctypes.addressof(_OUT_RETREAT))
    return [_idx_to_cell(int(_OUT_RETREAT[i])) for i in range(cnt)]


def native_apply_move(buf, uid: str, path: list[tuple[int, int]]) -> list[Event]:
    for i, c in enumerate(path):
        _IN_PATH[i] = _cell_to_idx(c)
    n_ev = ctypes.c_int(0)
    _LIB.bjg_apply_move_direct(
        buf, _UNIT_INDEX[uid], ctypes.addressof(_IN_PATH), len(path),
        _EV_BUF, _MAX_STEP_EVENTS, ctypes.byref(n_ev),
    )
    return _decode_events(n_ev.value)


def native_resolve_attack(
    buf, att_uid: str, def_uid: str, frm: tuple[int, int],
    move_crossed_stream: bool, roll_fn,
) -> tuple[dict, list[Event]]:
    out_win = ctypes.c_int(0)
    out_nc = ctypes.c_int(0)
    n_ev = ctypes.c_int(0)
    rc = _call_with_dice(
        roll_fn,
        lambda cb: _LIB.bjg_resolve_attack_direct(
            buf, _UNIT_INDEX[att_uid], _UNIT_INDEX[def_uid], _cell_to_idx(frm),
            1 if move_crossed_stream else 0,
            cb, None,
            ctypes.byref(out_win), ctypes.addressof(_OUT_CONTRIBS), ctypes.byref(out_nc),
            _EV_BUF, _MAX_STEP_EVENTS, ctypes.byref(n_ev),
        ),
    )
    if rc != 0:
        raise RuntimeError(f"bjg_resolve_attack_direct failed rc={rc}")
    contribs = [D.UNIT_IDS[int(_OUT_CONTRIBS[i])] for i in range(out_nc.value)]
    evs = _decode_events(n_ev.value)
    return {
        "attacker": att_uid,
        "defender": def_uid,
        "win": bool(out_win.value),
        "contributors": contribs,
    }, evs


def native_begin_turn(buf, roll_fn) -> list[Event]:
    n_ev = ctypes.c_int(0)
    rc = _call_with_dice(
        roll_fn,
        lambda cb: _LIB.bjg_begin_turn_direct(
            buf, cb, None, _EV_BUF, _MAX_STEP_EVENTS, ctypes.byref(n_ev),
        ),
    )
    if rc != 0:
        raise RuntimeError(f"bjg_begin_turn_direct failed rc={rc}")
    return _decode_events(n_ev.value)


def native_end_action(buf, roll_fn) -> list[Event]:
    n_ev = ctypes.c_int(0)
    rc = _call_with_dice(
        roll_fn,
        lambda cb: _LIB.bjg_end_action_direct(
            buf, cb, None, _EV_BUF, _MAX_STEP_EVENTS, ctypes.byref(n_ev),
        ),
    )
    if rc != 0:
        raise RuntimeError(f"bjg_end_action_direct failed rc={rc}")
    return _decode_events(n_ev.value)


def native_prune_advance(buf, roll_fn) -> list[Event]:
    n_ev = ctypes.c_int(0)
    rc = _call_with_dice(
        roll_fn,
        lambda cb: _LIB.bjg_prune_advance_direct(
            buf, cb, None, _EV_BUF, _MAX_STEP_EVENTS, ctypes.byref(n_ev),
        ),
    )
    if rc != 0:
        raise RuntimeError(f"bjg_prune_advance_direct failed rc={rc}")
    return _decode_events(n_ev.value)


def native_morale_shift(buf, delta: int, reason: str) -> list[Event]:
    n_ev = ctypes.c_int(0)
    r_id = _REASON_TO_INT.get(reason, 0)
    _LIB.bjg_morale_shift_direct(
        buf, int(delta), r_id, _EV_BUF, _MAX_STEP_EVENTS, ctypes.byref(n_ev),
    )
    return _decode_events(n_ev.value, custom_reason=reason)


def native_eliminate(buf, uid: str, reason: str) -> list[Event]:
    n_ev = ctypes.c_int(0)
    r_id = _REASON_TO_INT.get(reason, 0)
    _LIB.bjg_eliminate_direct(
        buf, _UNIT_INDEX[uid], r_id, _EV_BUF, _MAX_STEP_EVENTS, ctypes.byref(n_ev),
    )
    return _decode_events(n_ev.value, custom_reason=reason)


__all__ = [
    "FastSpielState",
    "FastSpielGame",
    "N_ACTIONS",
    "OBS_LEN",
    "OBS_SHAPE",
    "STATE_SIZE",
    "reload_config",
    "new_state_buf",
    "sync_from_python",
    "sync_to_python",
    "native_legal_actions",
    "native_step",
    "native_is_fear",
    "native_first_player",
    "native_flank_bonus",
    "native_retreat_cells",
    "native_apply_move",
    "native_resolve_attack",
    "native_begin_turn",
    "native_end_action",
    "native_prune_advance",
    "native_morale_shift",
    "native_eliminate",
]
