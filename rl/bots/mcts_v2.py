"""TacticalMCTS_v2：精确机会叶估 + KataGo 式 FPU 的高吞吐 PUCT 蒙特卡洛树搜索选手。

迭代升级（基于首轮 295 局联赛日志）：
- 解决 v1 因 Rollout 过慢且叶节点单次采样骰子导致方差过大（日军频繁 `morale_below_1`）的瓶颈。
- 叶节点采用精确期望解析（`resolve_micro_and_chance` + `eval_state_v2`），彻底消除叶节点战斗/重整骰子方差；引入父节点 FPU 与低探索常数 `c_puct=0.45`，让搜索真正聚焦高胜率战术变例。
- 根部选招综合访问次数与 Q 值，在 75ms 预算内实现稳定深入的多层树搜索（单步均耗 ~60-75ms）。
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
    resolve_micro_and_chance,
    select_diverse_candidates,
)
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "TacticalMCTS_v2"
BOT_DESC = "【v2升级·精确叶估MCTS】零 Rollout 精确机会叶估 + 父节点 FPU + 根部全候选热启动的 PUCT-MCTS。"

_V2_EVAL_W = {
    "morale": 1.45,
    "star_proj": 1.75,
    "general_safety": 1.60,
    "general_hunt": 1.25,
    "material": 1.05,
    "position": 1.45,
    "pinning": 1.50,
    "flank": 1.15,
    "tempo": 1.05,
}

_V2_ACT_W = {
    "aggression": 1.05,
    "star_control": 1.55,
    "pinning": 1.55,
    "retreat_block": 1.15,
    "morale_care": 1.45,
}


def _softmax_priors(scored: list[tuple[float, Action]], temp: float = 16.0) -> list[tuple[int, float]]:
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
        self.value_sum = 0.0  # JP(0) perspective in [-1, 1]
        self.children: dict[int, _Node] = {}
        self.expanded = False


class TacticalMCTSV2Bot(BaseBjgBot):
    """Exact-chance-leaf PUCT-MCTS with FPU and Fortress-calibrated v2 evaluation."""

    def __init__(
        self,
        player_id: int,
        seed: int = 0,
        time_budget_ms: float = 75.0,
        c_puct: float = 0.45,
        max_root_k: int = 10,
        max_inner_k: int = 5,
    ):
        super().__init__(player_id, seed)
        self._budget_s = time_budget_ms / 1000.0
        self._c_puct = c_puct
        self._max_root_k = max_root_k
        self._max_inner_k = max_inner_k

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
        scored = score_actions_v2(state.engine, cur_side, legal, _V2_ACT_W)
        if state.engine.state.phase == PH_ACT:
            k = self._max_root_k if is_root else self._max_inner_k
            cands = select_diverse_candidates(scored, k, max_per_unit=2)
        else:
            cands = scored

        for aid, pr in _softmax_priors(cands, temp=16.0):
            node.children[aid] = _Node(-1, False, prior=pr)

    def _select_child(self, node: _Node, state) -> tuple[int, _Node]:
        if node.is_chance:
            a = self._sample_chance(state)
            child = node.children.get(a)
            if child is None:
                child = _Node(-1, False, prior=1.0)
                node.children[a] = child
            return a, child

        sign = 1.0 if node.player == 0 else -1.0
        parent_q = (sign * node.value_sum / node.visits) if node.visits > 0 else 0.0
        fpu_val = parent_q - 0.05
        sqrt_n = math.sqrt(node.visits + 1.0)
        c_puct = self._c_puct
        best_score = -1e18
        best_item = None
        for aid, child in node.children.items():
            q = (sign * child.value_sum / child.visits) if child.visits > 0 else fpu_val
            u = c_puct * child.prior * sqrt_n / (1.0 + child.visits)
            sc = q + u
            if sc > best_score:
                best_score = sc
                best_item = (aid, child)
        return best_item

    def _eval_jp_raw(self, state) -> float:
        return eval_state_v2(state.engine, "JP", _V2_EVAL_W)

    def _leaf_value_jp(self, state) -> float:
        """Exact chance & micro-phase expectation at leaf -> zero dice variance."""
        raw = resolve_micro_and_chance(state, 0, self._eval_jp_raw, max_micro=5)
        if raw >= 9999.0:
            return 1.0
        if raw <= -9999.0:
            return -1.0
        return math.tanh(raw / 100.0)

    def choose_action(self, state) -> Action:
        t0 = time.perf_counter()
        legal = state.legal_action_objects()
        is_act = (state.engine.state.phase == PH_ACT)
        budget = self._budget_s if is_act else min(self._budget_s * 0.35, 0.025)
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

        # Warm-start: evaluate every root child once with exact chance expectation
        # so zero root moves suffer from unvisited FPU blind spots!
        sign = 1.0 if self._player_id == 0 else -1.0
        for aid, child in root.children.items():
            sim_state = state.clone()
            sim_state.apply_action(aid)
            v_jp = self._leaf_value_jp(sim_state)
            if sign * v_jp >= 0.9999:
                for a in legal:
                    if action_id(a) == aid:
                        return a
            child.visits += 1
            child.value_sum += v_jp
            root.visits += 1
            root.value_sum += v_jp

        sims = root.visits
        while time.perf_counter() < deadline and sims < 320:
            sim_state = state.clone()
            path: list[_Node] = [root]
            node = root

            while node.expanded and node.children and not sim_state.is_terminal():
                aid, child = self._select_child(node, sim_state)
                sim_state.apply_action(aid)
                node = child
                path.append(node)

            if not sim_state.is_terminal() and not node.expanded:
                self._expand(node, sim_state, is_root=False)
                if node.children:
                    aid, child = self._select_child(node, sim_state)
                    sim_state.apply_action(aid)
                    node = child
                    path.append(node)

            v_jp = self._leaf_value_jp(sim_state)
            for n in path:
                n.visits += 1
                n.value_sum += v_jp
            sims += 1

        # Select child with highest Q-value among children with meaningful visits
        max_v = max(c.visits for c in root.children.values())
        min_req = max(1, max_v // 3)
        eligible = [(aid, c) for aid, c in root.children.items() if c.visits >= min_req]
        best_aid = max(
            eligible,
            key=lambda kv: (sign * kv[1].value_sum / kv[1].visits, kv[1].visits),
        )[0]
        for a in legal:
            if action_id(a) == best_aid:
                return a
        return legal[0]


def make_bot(player_id: int, seed: int):
    return TacticalMCTSV2Bot(player_id=player_id, seed=seed)
