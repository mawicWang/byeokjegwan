"""TacticalMCTS：纯启发式 PUCT 蒙特卡洛树搜索选手（零神经网络）。

策略风格：
- 原生处理显式机会节点，在树搜索中按真实骰子概率采样展开。
- 使用快速战术评分的 Softmax 作为 PUCT 先验并做 Top-K 渐进剪枝，使搜索能稳定深入 3~6 层。
- 叶节点结合短程战术引导 Rollout 与局面静态估值，兼顾中长线布局与斩首/抢星战术（单步均耗 ~62ms）。
"""
from __future__ import annotations

import math
import time

from bjg_core import Action
from bjg_core.state import PH_ACT
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    SIDE_OF_PLAYER,
    eval_state,
    score_actions_fast,
    select_diverse_candidates,
)

BOT_NAME = "TacticalMCTS"
BOT_DESC = "【v1基准·PUCT-MCTS】纯启发式 PUCT 蒙特卡洛树搜索 + 短程战术 Rollout，零神经网络。"

_EVAL_WEIGHTS = {
    "morale": 1.15,
    "star_proj": 1.20,
    "general_safety": 1.15,
    "general_hunt": 1.15,
    "material": 1.0,
    "position": 1.0,
    "flank": 1.05,
    "tempo": 1.0,
}

_ACT_WEIGHTS = {
    "aggression": 1.05,
    "star_control": 1.05,
    "pinning": 1.05,
    "retreat_block": 1.05,
    "morale_care": 1.05,
}


def _softmax_priors(scored: list[tuple[float, Action]], temp: float = 14.0) -> list[tuple[int, float]]:
    if not scored:
        return []
    m = scored[0][0]
    exps = [math.exp(max(-30.0, min(0.0, (sc - m) / temp))) for sc, _ in scored]
    tot = sum(exps) or 1.0
    return [(action_id(a), e / tot) for (_, a), e in zip(scored, exps)]


class _Node:
    __slots__ = ("player", "is_chance", "prior", "visits", "value_sum", "children", "expanded")

    def __init__(self, player: int, is_chance: bool, prior: float = 1.0):
        self.player = player
        self.is_chance = is_chance
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0  # Stored from player 0 (JP) perspective in [-1, 1]
        self.children: dict[int, _Node] = {}
        self.expanded = False


class TacticalMCTSBot(BaseBjgBot):
    """Pure heuristic PUCT-MCTS with explicit chance nodes and guided rollout."""

    def __init__(
        self,
        player_id: int,
        seed: int = 0,
        time_budget_ms: float = 70.0,
        c_puct: float = 1.35,
        max_root_k: int = 12,
        max_inner_k: int = 7,
        rollout_plies: int = 2,
    ):
        super().__init__(player_id, seed)
        self._budget_s = time_budget_ms / 1000.0
        self._c_puct = c_puct
        self._max_root_k = max_root_k
        self._max_inner_k = max_inner_k
        self._rollout_plies = rollout_plies

    def _sample_chance(self, state) -> int:
        outcomes = state.chance_outcomes()
        r = self._rng.random()
        acc = 0.0
        for act, p in outcomes:
            acc += p
            if r <= acc:
                return act
        return outcomes[-1][0]

    def _expand(self, node: _Node, state, is_root: bool) -> None:
        node.expanded = True
        if state.is_terminal():
            return
        if state.is_chance_node():
            node.is_chance = True
            for out, prob in state.chance_outcomes():
                node.children[out] = _Node(-1, False, prior=prob)
            return

        cur = state.current_player()
        node.player = cur
        node.is_chance = False
        legal = state.legal_action_objects()
        if not legal:
            return

        if len(legal) == 1:
            node.children[action_id(legal[0])] = _Node(-1, False, prior=1.0)
            return

        cur_side = SIDE_OF_PLAYER[cur]
        scored = score_actions_fast(state.engine, cur_side, legal, _ACT_WEIGHTS)
        if state.engine.state.phase == PH_ACT:
            k = self._max_root_k if is_root else self._max_inner_k
            cands = select_diverse_candidates(scored, k, max_per_unit=3 if is_root else 2)
        else:
            cands = scored

        priors = _softmax_priors(cands, temp=14.0)
        for aid, pr in priors:
            node.children[aid] = _Node(-1, False, prior=pr)

    def _select_child(self, node: _Node, state) -> tuple[int, _Node]:
        if node.is_chance:
            a = self._sample_chance(state)
            child = node.children.get(a)
            if child is None:
                child = _Node(-1, False, prior=1.0)
                node.children[a] = child
            return a, child

        # PUCT from node.player's perspective (value_sum is JP=0 perspective)
        sign = 1.0 if node.player == 0 else -1.0
        sqrt_n = math.sqrt(node.visits + 1.0)
        c_puct = self._c_puct
        best_score = -1e18
        best_item = None
        for aid, child in node.children.items():
            q = (sign * child.value_sum / child.visits) if child.visits > 0 else 0.0
            u = c_puct * child.prior * sqrt_n / (1.0 + child.visits)
            sc = q + u
            if sc > best_score:
                best_score = sc
                best_item = (aid, child)
        return best_item

    def _leaf_value_jp(self, state) -> float:
        """Short guided tactical rollout + static evaluation, returned in [-1, 1] for JP(0)."""
        if state.is_terminal():
            return float(state.returns()[0])

        # Run a brief guided rollout (resolving chance nodes + micro-phases)
        plies = 0
        micro = 0
        while not state.is_terminal() and plies < self._rollout_plies and micro < 8:
            if state.is_chance_node():
                state.apply_action(self._sample_chance(state))
                continue
            cur = state.current_player()
            legal = state.legal_action_objects()
            if not legal:
                break
            if len(legal) == 1:
                state.apply_action(action_id(legal[0]))
                micro += 1
                continue
            scored = score_actions_fast(state.engine, SIDE_OF_PLAYER[cur], legal, _ACT_WEIGHTS)
            # Pick top-1 (with slight randomization among near-ties for rollout variety)
            top_sc = scored[0][0]
            if len(scored) > 1 and scored[1][0] >= top_sc - 1.5 and self._rng.random() < 0.25:
                chosen = scored[1][1]
            else:
                chosen = scored[0][1]
            was_act = (state.engine.state.phase == PH_ACT)
            state.apply_action(action_id(chosen))
            if was_act:
                plies += 1
            else:
                micro += 1

        if state.is_terminal():
            return float(state.returns()[0])

        raw = eval_state(state.engine, "JP", _EVAL_WEIGHTS)
        return math.tanh(raw / 120.0)

    def choose_action(self, state) -> Action:
        t0 = time.perf_counter()
        legal = state.legal_action_objects()
        is_act = (state.engine.state.phase == PH_ACT)
        budget = self._budget_s if is_act else min(self._budget_s * 0.4, 0.030)
        deadline = t0 + budget

        root = _Node(state.current_player(), False)
        self._expand(root, state, is_root=True)
        if not root.children:
            return self._rng.choice(legal)
        if len(root.children) == 1:
            aid = next(iter(root.children))
            for a in legal:
                if action_id(a) == aid:
                    return a

        sims = 0
        min_sims = 6
        while sims < min_sims or time.perf_counter() < deadline:
            sim_state = state.clone()
            path: list[_Node] = [root]
            node = root

            # Selection
            while node.expanded and node.children and not sim_state.is_terminal():
                aid, child = self._select_child(node, sim_state)
                sim_state.apply_action(aid)
                node = child
                path.append(node)

            # Expansion
            if not sim_state.is_terminal() and not node.expanded:
                self._expand(node, sim_state, is_root=False)
                if node.children:
                    aid, child = self._select_child(node, sim_state)
                    sim_state.apply_action(aid)
                    node = child
                    path.append(node)

            # Evaluation (from JP=0 perspective)
            v_jp = self._leaf_value_jp(sim_state)

            # Backup
            for n in path:
                n.visits += 1
                n.value_sum += v_jp
            sims += 1
            if sims >= 320:
                break

        # Choose child with highest visit count (tie-break by Q-value)
        sign = 1.0 if self._player_id == 0 else -1.0
        best_aid = max(
            root.children.items(),
            key=lambda kv: (kv[1].visits, sign * kv[1].value_sum / max(1, kv[1].visits)),
        )[0]
        for a in legal:
            if action_id(a) == best_aid:
                return a
        return legal[0]


def make_bot(player_id: int, seed: int):
    return TacticalMCTSBot(player_id=player_id, seed=seed)
