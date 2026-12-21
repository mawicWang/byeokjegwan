"""Python ctypes wrapper for the C++17 Native Batched MCTS Tree Engine (`libbjg_mcts.dylib`).

Provides `FastMCTSPool` managing B independent arena-allocated MCTS trees with:
- Zero Python `_Node` allocations and zero `obs.tobytes()` allocations
- Exact PUCT math, Virtual Loss, Dirichlet root noise, native chance-node sampling,
  multi-turn same-player perspective backup, subtree reuse, and bounded POD state cache
- Direct zero-copy writes into caller-provided (or pool-owned) contiguous NumPy arrays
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
from bjg_core.state import JP, MING  # noqa: E402
from rl.bjg_env import ACTIONS, N_ACTIONS  # noqa: E402

_DIR = Path(__file__).resolve().parent
_MCTS_LIB_PATH = _DIR / "libbjg_mcts.dylib"
if not _MCTS_LIB_PATH.exists():
    subprocess.check_call(["bash", str(_DIR / "build_mcts.sh")])

_LIB = ctypes.CDLL(str(_MCTS_LIB_PATH))

# Constants matching bjg_fast.cpp
_SIDE_MAP = {JP: 0, MING: 1}
_KEY_TARGETS = {"lirusong", "takakage", "ukita"}
_UNIT_INDEX = {uid: i for i, uid in enumerate(D.UNIT_IDS)}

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

# Engine init signatures
_LIB.bjg_state_size.argtypes = []
_LIB.bjg_state_size.restype = ctypes.c_int

_LIB.bjg_obs_len.argtypes = []
_LIB.bjg_obs_len.restype = ctypes.c_int

_LIB.bjg_init.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
]
_LIB.bjg_init.restype = ctypes.c_int

# MCTS pool C ABI signatures
_LIB.mcts_pool_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
_LIB.mcts_pool_create.restype = ctypes.c_void_p

_LIB.mcts_pool_destroy.argtypes = [ctypes.c_void_p]
_LIB.mcts_pool_destroy.restype = None

_LIB.mcts_pool_clear_cache.argtypes = [ctypes.c_void_p]
_LIB.mcts_pool_clear_cache.restype = None

_LIB.mcts_pool_stats.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
]
_LIB.mcts_pool_stats.restype = None

_LIB.mcts_init_slot.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
]
_LIB.mcts_init_slot.restype = None

_LIB.mcts_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_int]
_LIB.mcts_reset_slot.restype = None

_LIB.mcts_advance_root.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32]
_LIB.mcts_advance_root.restype = ctypes.c_int

_LIB.mcts_is_ready.argtypes = [ctypes.c_void_p, ctypes.c_int]
_LIB.mcts_is_ready.restype = ctypes.c_int

_LIB.mcts_sims_done.argtypes = [ctypes.c_void_p, ctypes.c_int]
_LIB.mcts_sims_done.restype = ctypes.c_int

_LIB.mcts_root_visits.argtypes = [ctypes.c_void_p, ctypes.c_int]
_LIB.mcts_root_visits.restype = ctypes.c_int

_LIB.mcts_collect_leaves.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,  # slot_ids (int32*)
    ctypes.c_int,     # n_slots
    ctypes.c_int,     # k_per_slot
    ctypes.c_int,     # max_leaves
    ctypes.c_int,     # max_legal_total
    ctypes.c_void_p,  # out_obs_f32
    ctypes.c_void_p,  # out_legal_acts
    ctypes.c_void_p,  # out_legal_offsets
    ctypes.c_void_p,  # out_leaf_tokens
]
_LIB.mcts_collect_leaves.restype = ctypes.c_int

_LIB.mcts_apply_evals.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,  # leaf_tokens (int32*)
    ctypes.c_int,     # n_leaves
    ctypes.c_void_p,  # sub_logits_flat (float*)
    ctypes.c_void_p,  # legal_offsets (int32*)
    ctypes.c_void_p,  # values_f32 (float*)
]
_LIB.mcts_apply_evals.restype = None

_LIB.mcts_get_root_policy.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,  # out_acts (int32*)
    ctypes.c_void_p,  # out_counts (int32*)
]
_LIB.mcts_get_root_policy.restype = ctypes.c_int

_LIB.mcts_get_root_details.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,  # out_acts (int32*)
    ctypes.c_void_p,  # out_counts (int32*)
    ctypes.c_void_p,  # out_ws (double*)
    ctypes.c_void_p,  # out_priors (float*)
]
_LIB.mcts_get_root_details.restype = ctypes.c_int


def _cell_to_idx(c) -> int:
    return c[0] * D.COLS + c[1]


def _init_mcts_library() -> None:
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
        raise RuntimeError(f"libbjg_mcts bjg_init failed with code {rc}")


_init_mcts_library()

OBS_LEN: int = _LIB.bjg_obs_len()
STATE_SIZE: int = _LIB.bjg_state_size()

# Bind C functions locally for minimal dispatch overhead
_c_pool_create = _LIB.mcts_pool_create
_c_pool_destroy = _LIB.mcts_pool_destroy
_c_pool_clear_cache = _LIB.mcts_pool_clear_cache
_c_pool_stats = _LIB.mcts_pool_stats
_c_init_slot = _LIB.mcts_init_slot
_c_reset_slot = _LIB.mcts_reset_slot
_c_advance_root = _LIB.mcts_advance_root
_c_is_ready = _LIB.mcts_is_ready
_c_sims_done = _LIB.mcts_sims_done
_c_root_visits = _LIB.mcts_root_visits
_c_collect_leaves = _LIB.mcts_collect_leaves
_c_apply_evals = _LIB.mcts_apply_evals
_c_get_root_policy = _LIB.mcts_get_root_policy
_c_get_root_details = _LIB.mcts_get_root_details


def _extract_state_ptr(fast_state_buf):
    """Accept FastSpielState, ctypes buffer, or contiguous numpy array."""
    if hasattr(fast_state_buf, "_buf"):
        return ctypes.byref(fast_state_buf._buf)
    if isinstance(fast_state_buf, np.ndarray):
        return fast_state_buf.ctypes.data
    return ctypes.byref(fast_state_buf)


class FastMCTSPool:
    """Native C++17 batched MCTS pool managing `n_slots` independent trees."""

    def __init__(self, n_slots: int, cache_size: int = 65536, seed: int = 42,
                 max_leaves: int | None = None, max_legal_total: int = 65536):
        self.n_slots = int(n_slots)
        self.cache_size = int(cache_size)
        self._ptr = _c_pool_create(self.n_slots, self.cache_size, int(seed) & 0xFFFFFFFFFFFFFFFF)
        if not self._ptr:
            raise MemoryError("Failed to allocate FastMCTSPool")

        self.max_leaves = int(max_leaves) if max_leaves is not None else max(64, self.n_slots * 4)
        self.max_legal_total = int(max_legal_total)

        # Pre-allocated scratch buffers for zero-allocation convenience calls
        self._slot_ids_buf = np.empty(self.n_slots, dtype=np.int32)
        self._obs_buf = np.empty((self.max_leaves, OBS_LEN), dtype=np.float32)
        self._legal_acts_buf = np.empty(self.max_legal_total, dtype=np.int32)
        self._legal_offsets_buf = np.empty(self.max_leaves + 1, dtype=np.int32)
        self._tokens_buf = np.empty(self.max_leaves, dtype=np.int32)
        self._root_acts_buf = np.empty(4096, dtype=np.int32)
        self._root_counts_buf = np.empty(4096, dtype=np.int32)
        self._root_ws_buf = np.empty(4096, dtype=np.float64)
        self._root_priors_buf = np.empty(4096, dtype=np.float32)

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            _c_pool_destroy(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()

    def clear_cache(self) -> None:
        _c_pool_clear_cache(self._ptr)

    def stats(self) -> dict[str, int]:
        ts = ctypes.c_uint64(0)
        ch = ctypes.c_uint64(0)
        el = ctypes.c_uint64(0)
        _c_pool_stats(self._ptr, ctypes.byref(ts), ctypes.byref(ch), ctypes.byref(el))
        return {
            "total_sims": int(ts.value),
            "cache_hits": int(ch.value),
            "eval_leaves": int(el.value),
        }

    def init_slot(
        self,
        slot: int,
        fast_state_buf,
        cur_sims: int,
        is_full: bool = True,
        uct_c: float = 1.5,
        noise_eps: float = 0.3,
        noise_alpha: float = 0.2,
    ) -> None:
        _c_init_slot(
            self._ptr,
            int(slot),
            _extract_state_ptr(fast_state_buf),
            int(cur_sims),
            1 if is_full else 0,
            float(uct_c),
            float(noise_eps),
            float(noise_alpha),
        )

    def reset_slot(self, slot: int) -> None:
        _c_reset_slot(self._ptr, int(slot))

    def advance_root(self, slot: int, action: int) -> bool:
        return bool(_c_advance_root(self._ptr, int(slot), int(action)))

    def is_ready(self, slot: int) -> bool:
        return bool(_c_is_ready(self._ptr, int(slot)))

    def sims_done(self, slot: int) -> int:
        return int(_c_sims_done(self._ptr, int(slot)))

    def root_visits(self, slot: int) -> int:
        return int(_c_root_visits(self._ptr, int(slot)))

    def collect_leaves(
        self,
        slot_ids,
        n_slots: int | None = None,
        k_per_slot: int = 1,
        out_obs_f32: np.ndarray | None = None,
        out_legal_acts: np.ndarray | None = None,
        out_legal_offsets: np.ndarray | None = None,
        out_leaf_tokens: np.ndarray | None = None,
    ):
        """Walk PUCT trees in C++ and collect up to `k_per_slot` leaves per slot.

        - If caller provides `out_*` NumPy arrays, fills them in-place and returns `n_leaves` (int).
        - If caller omits `out_*`, uses pre-allocated pool scratch buffers and returns
          `(n_leaves, obs_view, legal_acts_view, legal_offsets_view, leaf_tokens_view)`.
        """
        if isinstance(slot_ids, np.ndarray) and slot_ids.dtype == np.int32 and slot_ids.flags.c_contiguous:
            s_arr = slot_ids
            n_s = int(n_slots) if n_slots is not None else int(slot_ids.size)
        else:
            n_s = len(slot_ids) if n_slots is None else int(n_slots)
            if n_s > self._slot_ids_buf.size:
                self._slot_ids_buf = np.empty(n_s, dtype=np.int32)
            for i in range(n_s):
                self._slot_ids_buf[i] = int(slot_ids[i])
            s_arr = self._slot_ids_buf

        caller_buffers = out_obs_f32 is not None
        if caller_buffers:
            assert out_legal_acts is not None and out_legal_offsets is not None and out_leaf_tokens is not None
            max_l = int(out_obs_f32.shape[0])
            max_leg = int(out_legal_acts.size)
            n_leaves = _c_collect_leaves(
                self._ptr,
                s_arr.ctypes.data,
                n_s,
                int(k_per_slot),
                max_l,
                max_leg,
                out_obs_f32.ctypes.data,
                out_legal_acts.ctypes.data,
                out_legal_offsets.ctypes.data,
                out_leaf_tokens.ctypes.data,
            )
            return int(n_leaves)

        n_leaves = _c_collect_leaves(
            self._ptr,
            s_arr.ctypes.data,
            n_s,
            int(k_per_slot),
            self.max_leaves,
            self.max_legal_total,
            self._obs_buf.ctypes.data,
            self._legal_acts_buf.ctypes.data,
            self._legal_offsets_buf.ctypes.data,
            self._tokens_buf.ctypes.data,
        )
        total_leg = int(self._legal_offsets_buf[n_leaves]) if n_leaves > 0 else 0
        return (
            int(n_leaves),
            self._obs_buf[:n_leaves],
            self._legal_acts_buf[:total_leg],
            self._legal_offsets_buf[:n_leaves + 1],
            self._tokens_buf[:n_leaves],
        )

    def apply_evals(
        self,
        leaf_tokens: np.ndarray,
        n_leaves: int,
        sub_logits_flat: np.ndarray,
        legal_offsets: np.ndarray,
        values_f32: np.ndarray,
    ) -> None:
        if n_leaves <= 0:
            return
        tok = np.ascontiguousarray(leaf_tokens, dtype=np.int32)
        logits = np.ascontiguousarray(sub_logits_flat, dtype=np.float32)
        offs = np.ascontiguousarray(legal_offsets, dtype=np.int32)
        vals = np.ascontiguousarray(values_f32, dtype=np.float32)
        _c_apply_evals(
            self._ptr,
            tok.ctypes.data,
            int(n_leaves),
            logits.ctypes.data,
            offs.ctypes.data,
            vals.ctypes.data,
        )

    def get_root_policy(
        self,
        slot: int,
        out_acts: np.ndarray | None = None,
        out_counts: np.ndarray | None = None,
    ):
        if out_acts is not None and out_counts is not None:
            return int(_c_get_root_policy(
                self._ptr, int(slot), out_acts.ctypes.data, out_counts.ctypes.data
            ))
        n = int(_c_get_root_policy(
            self._ptr, int(slot), self._root_acts_buf.ctypes.data, self._root_counts_buf.ctypes.data
        ))
        return self._root_acts_buf[:n].copy(), self._root_counts_buf[:n].copy()

    def get_root_details(self, slot: int):
        """Return (acts, counts, ws, priors) for all root children."""
        n = int(_c_get_root_details(
            self._ptr,
            int(slot),
            self._root_acts_buf.ctypes.data,
            self._root_counts_buf.ctypes.data,
            self._root_ws_buf.ctypes.data,
            self._root_priors_buf.ctypes.data,
        ))
        return (
            self._root_acts_buf[:n].copy(),
            self._root_counts_buf[:n].copy(),
            self._root_ws_buf[:n].copy(),
            self._root_priors_buf[:n].copy(),
        )


__all__ = [
    "FastMCTSPool",
    "OBS_LEN",
    "STATE_SIZE",
]
