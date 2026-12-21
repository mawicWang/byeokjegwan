"""High-performance shared search core for pure-algorithm (zero-NN) rl/bots/.

Prefixed with '_' so tools/az_league.py ignores it when scanning bot plugins.
Implements:
1. Precomputed 48-cell static hex geometry tables (O(1) lookups).
2. Collision-free lightweight state hashing for Transposition Tables (TT).
3. Action equivalence deduplication (prunes 20-35% redundant move_attack paths).
4. Ballard Star1 / Star2 chance-node pruning on bounded [-1, +1] values
   (OpenSpiel BjgState already folds combat/rally/weather chance nodes to 2 branches!).
5. Iterative Deepening + Move Ordering (Hash Move -> Tactical Score) +
   Decapitation Quiescence Search + Anytime hard deadline guard.
6. Optional Entropic Risk-Sensitive aggregation (gamma > 0 risk-averse, gamma < 0 risk-seeking).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Callable

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "core") not in sys.path:
    sys.path.insert(0, str(_ROOT / "core"))

from bjg_core import Action, data as D, hex as H  # noqa: E402
from bjg_core.state import (  # noqa: E402
    JP, MING, FORMED, DISRUPTED, ONBOARD, OFFBOARD, DEAD, CLEAR, RAIN,
    PH_ACT, PH_SETUP, PH_OVER,
)
from rl.bjg_env import action_id  # noqa: E402
from rl.bots._common import (  # noqa: E402
    KEY_GENERALS,
    KEY_HILLS,
    SIDE_OF_PLAYER,
    STAR,
    select_diverse_candidates,
    sim_hill_cost,
)

# ---------------- 1. Precomputed 48-Cell Static Geometry Tables ----------------
ROWS, COLS = D.ROWS, D.COLS
N_CELLS = ROWS * COLS
ALL_CELLS: tuple[tuple[int, int], ...] = tuple((r, c) for r in range(ROWS) for c in range(COLS))
CELL_TO_IDX: dict[tuple[int, int], int] = {c: i for i, c in enumerate(ALL_CELLS)}

NEIGHBORS_IDX: tuple[tuple[int, ...], ...] = tuple(
    tuple(CELL_TO_IDX[nb] for nb in H.neighbors(c, ROWS, COLS)) for c in ALL_CELLS
)
NEIGHBORS_CELL: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {
    c: tuple(H.neighbors(c, ROWS, COLS)) for c in ALL_CELLS
}
DIST_MAT: tuple[tuple[int, ...], ...] = tuple(
    tuple(H.distance(a, b) for b in ALL_CELLS) for a in ALL_CELLS
)
IS_HILL_ARR: tuple[bool, ...] = tuple(D.is_hill(c) for c in ALL_CELLS)
IS_KEY_HILL_ARR: tuple[bool, ...] = tuple(c in KEY_HILLS for c in ALL_CELLS)
STAR_DIST_ARR: tuple[int, ...] = tuple(H.distance(c, STAR) for c in ALL_CELLS)
IS_STAR7_ARR: tuple[bool, ...] = tuple(d <= 1 for d in STAR_DIST_ARR)

RETREAT_IDX: dict[str, tuple[tuple[int, ...], ...]] = {}
for _sd in (JP, MING):
    _rdirs = set(H.RETREAT_DIRS[_sd])
    _tbl = []
    for _c in ALL_CELLS:
        _lst = []
        for _d, _nb in H.neighbors_with_dirs(_c, ROWS, COLS):
            if _d in _rdirs:
                _lst.append(CELL_TO_IDX[_nb])
        _tbl.append(tuple(_lst))
    RETREAT_IDX[_sd] = tuple(_tbl)

UNIT_IDS_TUPLE: tuple[str, ...] = tuple(D.UNIT_IDS)


def fast_dist(a: tuple[int, int], b: tuple[int, int]) -> int:
    return DIST_MAT[CELL_TO_IDX[a]][CELL_TO_IDX[b]]


# ---------------- 2. Fast State Hash & Action Deduplication ----------------

def state_hash(gm) -> tuple:
    """Collision-free, fast tuple key for Transposition Tables."""
    s = gm.state
    u_key = tuple(
        (u.cell, u.face, u.status, u.activated)
        for u in s.units.values()
    )
    return (s.turn, s.weather, s.morale, s.phase, s.side_to_move, u_key)


def dedup_actions(gm, legal: list[Action]) -> list[Action]:
    """Prune equivalent move / move_attack paths (same end cell, hill cost, stream cross)."""
    if len(legal) <= 8 or gm.state.phase != PH_ACT:
        return legal
    s = gm.state
    seen: set[tuple] = set()
    out: list[Action] = []
    for a in legal:
        if a.kind == "move":
            u = s.units[a.unit]
            flipped, mcost = sim_hill_cost(u, a.path)
            key = ("m", a.unit, a.path[-1], flipped, mcost)
            if key in seen:
                continue
            seen.add(key)
        elif a.kind == "move_attack":
            u = s.units[a.unit]
            flipped, mcost = sim_hill_cost(u, a.path)
            start = gm._move_start(u, a.path)
            crossed = gm._path_crossed_stream(start, a.path)
            key = ("ma", a.unit, a.path[-1], a.target, flipped, mcost, crossed)
            if key in seen:
                continue
            seen.add(key)
        out.append(a)
    return out


# ---------------- 3. Bounded Normalization & Risk Aggregation ----------------

def norm_eval(raw: float, scale: float = 450.0) -> float:
    """Linearly map raw eval to [-0.98, +0.98] (terminals = +-1.0).

    Strictly linear across [-440, +440] to avoid Jensen's inequality bias on
    stochastic combat chance nodes while preserving exact [-1, +1] Star1 bounds.
    """
    if raw >= 9000.0:
        return 1.0
    if raw <= -9000.0:
        return -1.0
    v = raw / scale
    if v > 0.98:
        return 0.98
    if v < -0.98:
        return -0.98
    return v


def risk_aggregate(outcomes: list[tuple[float, float]], gamma: float) -> float:
    """Entropic risk measure over (prob, value) pairs in [-1, 1].

    gamma > 0: risk-averse (penalizes downside tail risk / CVaR-like)
    gamma = 0: standard linear expectation
    gamma < 0: risk-seeking (prefers high-variance comeback lines)
    """
    if abs(gamma) < 1e-3:
        return sum(p * v for p, v in outcomes)
    # Numerically stable log-sum-exp: -1/g * ln(sum p_i * exp(-g * v_i))
    xs = [-gamma * v for _, v in outcomes]
    m = max(xs)
    acc = 0.0
    for (p, _), x in zip(outcomes, xs):
        acc += p * math.exp(x - m)
    return -(m + math.log(max(acc, 1e-30))) / gamma


# ---------------- 4. Star1 / Star2 + TT + Quiescence Search Engine ----------------

TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2


class _SearchTimeout(Exception):
    pass


class Star2SearchEngine:
    """Ballard Star1/Star2 Expectiminimax with TT, Iterative Deepening, & Quiescence.

    All values are strictly bounded in [-1.0, +1.0] from `pov_player`'s perspective.
    """

    def __init__(
        self,
        pov_player: int,
        eval_raw_fn: Callable,
        score_actions_fn: Callable,
        scale: float = 450.0,
        k_root: int = 14,
        k_inner: int = 6,
        k_deep: int = 4,
        quiesce: bool = True,
        risk_gamma: float = 0.0,
    ):
        self.pov_player = pov_player
        self.pov_side = SIDE_OF_PLAYER[pov_player]
        self.eval_raw_fn = eval_raw_fn
        self.score_actions_fn = score_actions_fn
        self.scale = scale
        self.k_root = k_root
        self.k_inner = k_inner
        self.k_deep = k_deep
        self.quiesce = quiesce
        self.risk_gamma = risk_gamma

        self.tt: dict[tuple, tuple[int, float, int, int | None]] = {}
        self.killers: dict[int, list[int]] = {}
        self.history: dict[tuple, int] = {}
        self.nodes = 0
        self.deadline = 0.0

    def _check_time(self):
        self.nodes += 1
        if (self.nodes & 15) == 0 and time.perf_counter() >= self.deadline:
            raise _SearchTimeout()

    def _eval_norm(self, state) -> float:
        if state.is_terminal():
            r = state.returns()[self.pov_player]
            return 1.0 if r > 0 else (-1.0 if r < 0 else 0.0)
        return norm_eval(self.eval_raw_fn(state.engine, self.pov_side), self.scale)

    def _quiesce_eval(self, state, q_depth: int, alpha: float, beta: float) -> float:
        """1-ply tactical quiescence for immediate decapitation attacks."""
        self._check_time()
        if state.is_terminal():
            r = state.returns()[self.pov_player]
            return 1.0 if r > 0 else (-1.0 if r < 0 else 0.0)

        if state.is_chance_node():
            return self._chance_node(state, 0, alpha, beta, in_quiesce=True, q_depth=q_depth)

        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            return self._micro_node(state, 0, alpha, beta, in_quiesce=True, q_depth=q_depth)

        stand_pat = self._eval_norm(state)
        if q_depth <= 0 or not self.quiesce:
            return stand_pat

        # Fast O(1) pre-check: only call legal_action_objects() if a key general is actually disrupted!
        gm = state.engine
        s = gm.state
        has_disrupted_gen = False
        for gid in KEY_GENERALS:
            gu = s.units[gid]
            if gu.status == ONBOARD and gu.face == DISRUPTED:
                has_disrupted_gen = True
                break
        if not has_disrupted_gen:
            return stand_pat

        cur = state.current_player()
        maximizing = (cur == self.pov_player)

        if maximizing:
            if stand_pat >= beta:
                return stand_pat
            if stand_pat > alpha:
                alpha = stand_pat
        else:
            if stand_pat <= alpha:
                return stand_pat
            if stand_pat < beta:
                beta = stand_pat

        legal = state.legal_action_objects()
        noisy = [
            a for a in legal
            if a.kind in ("attack", "move_attack")
            and a.target in KEY_GENERALS
            and s.units[a.target].face == DISRUPTED
        ]
        if not noisy:
            return stand_pat

        # Cap noisy moves to top 2 by fast tactical score
        if len(noisy) > 2:
            scored = self.score_actions_fn(gm, SIDE_OF_PLAYER[cur], noisy)
            noisy = [a for _, a in scored[:2]]

        best = stand_pat
        for a in noisy:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v = self._quiesce_eval(nxt, q_depth - 1, alpha, beta)
            if maximizing:
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            else:
                if v < best:
                    best = v
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break
        return best

    def _chance_node(
        self,
        state,
        depth: int,
        alpha: float,
        beta: float,
        in_quiesce: bool = False,
        q_depth: int = 0,
    ) -> float:
        """Ballard Star1/Star2 chance node pruning (or risk-sensitive entropic aggregation)."""
        self._check_time()
        # Sort chance outcomes by descending probability for fastest Star1 convergence
        outcomes = sorted(state.chance_outcomes(), key=lambda x: x[1], reverse=True)

        # If risk-sensitive gamma != 0, compute exact entropic utility over all outcomes
        if abs(self.risk_gamma) >= 1e-3:
            pairs: list[tuple[float, float]] = []
            for act, prob in outcomes:
                nxt = state.clone()
                nxt.apply_action(act)
                if in_quiesce:
                    v = self._quiesce_eval(nxt, q_depth, -1.0, 1.0)
                else:
                    v = self._search(nxt, depth, -1.0, 1.0)
                pairs.append((prob, v))
            return max(-1.0, min(1.0, risk_aggregate(pairs, self.risk_gamma)))

        # Mathematically exact Ballard Star1 bounds with separate (v_lo, v_hi) tracking
        L, U = -1.0, 1.0
        v_lo = 0.0
        v_hi = 0.0
        p_rem = 1.0
        for act, prob in outcomes:
            p_after = max(0.0, p_rem - prob)
            a_i = max(L, (alpha - v_hi - p_after * U) / prob)
            b_i = min(U, (beta - v_lo - p_after * L) / prob)
            if a_i >= b_i:
                # Already provably outside [alpha, beta]
                a_i, b_i = L, U

            nxt = state.clone()
            nxt.apply_action(act)
            if in_quiesce:
                v = self._quiesce_eval(nxt, q_depth, a_i, b_i)
            else:
                v = self._search(nxt, depth, a_i, b_i)

            if v <= a_i and a_i > L:
                v_hi += prob * v
                v_lo += prob * L
            elif v >= b_i and b_i < U:
                v_lo += prob * v
                v_hi += prob * U
            else:
                v_lo += prob * v
                v_hi += prob * v
            p_rem = p_after

            if v_hi + p_rem * U <= alpha:
                return max(L, min(U, v_hi + p_rem * U))
            if v_lo + p_rem * L >= beta:
                return max(L, min(U, v_lo + p_rem * L))

        return max(L, min(U, 0.5 * (v_lo + v_hi)))

    def _micro_node(
        self,
        state,
        depth: int,
        alpha: float,
        beta: float,
        in_quiesce: bool = False,
        q_depth: int = 0,
    ) -> float:
        """Zero-ply micro-phase resolution (combat flip/retreat, advance, bombard)."""
        self._check_time()
        cur = state.current_player()
        legal = state.legal_action_objects()
        if not legal:
            return self._eval_norm(state)
        if len(legal) == 1:
            nxt = state.clone()
            nxt.apply_action(action_id(legal[0]))
            return (
                self._quiesce_eval(nxt, q_depth, alpha, beta)
                if in_quiesce else self._search(nxt, depth, alpha, beta)
            )

        maximizing = (cur == self.pov_player)
        best = -2.0 if maximizing else 2.0
        for a in legal:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v = (
                self._quiesce_eval(nxt, q_depth, alpha, beta)
                if in_quiesce else self._search(nxt, depth, alpha, beta)
            )
            if maximizing:
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            else:
                if v < best:
                    best = v
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break
        return best

    def _search(self, state, depth: int, alpha: float, beta: float) -> float:
        self._check_time()
        if state.is_terminal():
            r = state.returns()[self.pov_player]
            return 1.0 if r > 0 else (-1.0 if r < 0 else 0.0)

        if state.is_chance_node():
            return self._chance_node(state, depth, alpha, beta)

        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            return self._micro_node(state, depth, alpha, beta)

        if depth <= 0:
            return self._quiesce_eval(state, 1 if self.quiesce else 0, alpha, beta)

        # Transposition Table probe
        hkey = state_hash(state.engine)
        tt_move = None
        entry = self.tt.get(hkey)
        if entry is not None:
            e_depth, e_val, e_flag, e_move = entry
            tt_move = e_move
            if e_depth >= depth:
                if e_flag == TT_EXACT:
                    return e_val
                if e_flag == TT_LOWER and e_val > alpha:
                    alpha = e_val
                elif e_flag == TT_UPPER and e_val < beta:
                    beta = e_val
                if alpha >= beta:
                    return e_val

        cur = state.current_player()
        cur_side = SIDE_OF_PLAYER[cur]
        legal = dedup_actions(state.engine, state.legal_action_objects())
        if not legal:
            return self._eval_norm(state)

        scored = self.score_actions_fn(state.engine, cur_side, legal)
        k = self.k_inner if depth >= 2 else self.k_deep
        cands = select_diverse_candidates(scored, k, max_per_unit=2)

        # Move ordering: TT Hash Move -> Killer Moves -> History + Tactical Score
        k_list = self.killers.get(depth, ())
        def _ord_key(item):
            sc, a = item
            aid = action_id(a)
            if tt_move is not None and aid == tt_move:
                return 1e9
            if aid in k_list:
                return 1e6 + sc
            dst = a.path[-1] if a.path else a.cell
            hist = self.history.get((cur, a.unit, a.target or dst), 0)
            return sc + min(hist * 0.25, 25.0)

        ordered = [a for _, a in sorted(cands, key=_ord_key, reverse=True)]

        orig_alpha = alpha
        orig_beta = beta
        maximizing = (cur == self.pov_player)
        best = -2.0 if maximizing else 2.0
        best_aid = action_id(ordered[0])

        for a in ordered:
            aid = action_id(a)
            nxt = state.clone()
            nxt.apply_action(aid)
            v = self._search(nxt, depth - 1, alpha, beta)
            if maximizing:
                if v > best:
                    best = v
                    best_aid = aid
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    # Record killer & history on beta cutoff
                    kl = self.killers.setdefault(depth, [])
                    if aid not in kl:
                        kl.insert(0, aid)
                        if len(kl) > 2:
                            kl.pop()
                    dst = a.path[-1] if a.path else a.cell
                    hk = (cur, a.unit, a.target or dst)
                    self.history[hk] = self.history.get(hk, 0) + depth * depth
                    break
            else:
                if v < best:
                    best = v
                    best_aid = aid
                if best < beta:
                    beta = best
                if alpha >= beta:
                    kl = self.killers.setdefault(depth, [])
                    if aid not in kl:
                        kl.insert(0, aid)
                        if len(kl) > 2:
                            kl.pop()
                    dst = a.path[-1] if a.path else a.cell
                    hk = (cur, a.unit, a.target or dst)
                    self.history[hk] = self.history.get(hk, 0) + depth * depth
                    break

        # Store in TT using original [orig_alpha, orig_beta] bounds
        if best <= orig_alpha:
            flag = TT_UPPER
        elif best >= orig_beta:
            flag = TT_LOWER
        else:
            flag = TT_EXACT
        if len(self.tt) < 40000:
            self.tt[hkey] = (depth, best, flag, best_aid)
        return best

    def search_best(
        self,
        state,
        max_depth: int = 3,
        budget_ms: float = 85.0,
        rng=None,
    ) -> tuple[Action, float, int]:
        """Iterative deepening Star1/Star2 search with hard time guard.

        Returns (best_action, best_score, completed_depth).
        """
        t0 = time.perf_counter()
        self.deadline = t0 + budget_ms / 1000.0
        self.nodes = 0
        if len(self.tt) > 25000:
            self.tt.clear()

        gm = state.engine
        legal = dedup_actions(gm, state.legal_action_objects())
        if len(legal) == 1:
            return legal[0], 0.0, 0

        # Non-ACT micro-phases: fast exact depth=0 first (never times out on legal[0]=eliminate!),
        # then optionally refine with depth=1 if time permits.
        if gm.state.phase != PH_ACT:
            # Stage 1: depth=0 exact resolution on ALL legal options (<3ms total)
            scored_micro: list[tuple[float, Action]] = []
            saved_dl = self.deadline
            self.deadline = t0 + 5.0  # never abort depth=0 micro-phase check
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v0 = self._search(nxt, 0, -1.0, 1.0)
                scored_micro.append((v0, a))
            self.deadline = saved_dl
            scored_micro.sort(key=lambda t: t[0], reverse=True)
            best_v, best_a = scored_micro[0]

            # Stage 2: refine top non-losing choices with depth=1 if budget permits
            if max_depth >= 1 and len(scored_micro) <= 5 and time.perf_counter() < self.deadline:
                try:
                    c_best_v = -2.0
                    c_best_a = best_a
                    for v0, a in scored_micro:
                        if v0 <= -0.999:
                            continue  # never reconsider immediate suicide (e.g., eliminate key general)
                        nxt = state.clone()
                        nxt.apply_action(action_id(a))
                        v1 = self._search(nxt, 1, c_best_v - 1e-4, 1.0)
                        if v1 > c_best_v:
                            c_best_v = v1
                            c_best_a = a
                    best_v, best_a = c_best_v, c_best_a
                except _SearchTimeout:
                    pass
            return best_a, best_v, 1

        scored = self.score_actions_fn(gm, self.pov_side, legal)
        cands = select_diverse_candidates(scored, self.k_root, max_per_unit=3)
        ordered = [a for _, a in cands]

        best_action = ordered[0]
        best_val = -2.0
        completed_depth = 0

        for d in range(1, max_depth + 1):
            if d > 1 and time.perf_counter() >= self.deadline:
                break
            try:
                cur_best_a = ordered[0]
                cur_best_v = -2.0
                alpha = -1.0
                iter_scores: list[tuple[float, Action]] = []

                for a in ordered:
                    nxt = state.clone()
                    nxt.apply_action(action_id(a))
                    # At d=1 use full window [-1, 1] for exact move ordering of d=2
                    search_alpha = -1.0 if d == 1 else alpha
                    v = self._search(nxt, d - 1, search_alpha, 1.0)
                    iter_scores.append((v, a))
                    if v > cur_best_v:
                        cur_best_v = v
                        cur_best_a = a
                    if v > alpha:
                        alpha = v
                    if v >= 0.99999:
                        return a, 1.0, d

                best_action = cur_best_a
                best_val = cur_best_v
                completed_depth = d

                # Re-order root moves by exact values from depth d for depth d+1!
                iter_scores.sort(key=lambda t: t[0], reverse=True)
                # Narrow slightly at depth >= 2 to reach depth 3 faster
                keep = self.k_root if d == 1 else max(6, self.k_root - 4)
                ordered = [a for _, a in iter_scores[:keep]]

            except _SearchTimeout:
                break

        return best_action, best_val, completed_depth
