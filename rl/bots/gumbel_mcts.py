"""GumbelSHMCTS：Gumbel 序贯折半（Sequential Halving）+ 隐式极小极大回传 + MCTS-Solver 必杀证明。

核心架构（流派 B · 低预算 MCTS 标杆，零神经网络）：
- 根节点采用 DeepMind Gumbel + Sequential Halving（12→6→3→1 分轮折半淘汰），把 80ms 有限模拟预算集中到最优候选，根治传统 PUCT 低预算噪声。
- 树内节点融合 Implicit Minimax Backups（0.65·Q_mc + 0.35·Q_mm）与 MCTS-Solver（确切必胜/必败立即标记剪枝），杜绝 MCTS 一步漏杀病。
- 叶节点执行精确机会期望解析（消除骰子方差），兼顾深度与稳健度。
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
from rl.bots._search_core import dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "GumbelSHMCTS"
BOT_DESC = (
    "【流派B·低预算MCTS】DeepMind Gumbel 序贯折半（Sequential Halving）根节点调度 + "
    "Implicit Minimax Backups 隐式极小极大回传 + MCTS-Solver 必杀证明，零神经网络。"
)

_EVAL_W = {
    "morale": 1.48,
    "star_proj": 1.75,
    "general_safety": 1.62,
    "general_hunt": 1.28,
    "material": 1.05,
    "position": 1.45,
    "pinning": 1.50,
    "flank": 1.15,
    "tempo": 1.05,
}

_ACT_W = {
    "aggression": 1.08,
    "star_control": 1.52,
    "pinning": 1.52,
    "retreat_block": 1.15,
    "morale_care": 1.42,
}

PROVEN_NONE = 0
PROVEN_JP_WIN = 1
PROVEN_MING_WIN = -1


class _SHNode:
    __slots__ = (
        "player", "is_chance", "prior", "visits",
        "mc_sum", "mm_val", "proven", "children", "expanded",
    )

    def __init__(self, player: int, is_chance: bool, prior: float = 1.0):
        self.player = player
        self.is_chance = is_chance
        self.prior = prior
        self.visits = 0
        self.mc_sum = 0.0   # JP(0) perspective in [-1, 1]
        self.mm_val = 0.0   # Implicit minimax value in JP(0) perspective
        self.proven = PROVEN_NONE
        self.children: dict[int, _SHNode] = {}
        self.expanded = False


class GumbelSHMCTSBot(BaseBjgBot):
    """Gumbel Sequential Halving MCTS with Implicit Minimax Backups & Solver."""

    def __init__(
        self,
        player_id: int,
        seed: int = 0,
        budget_ms: float = 82.0,
        m_root: int = 12,
        k_inner: int = 5,
        mm_alpha: float = 0.35,
        c_puct: float = 0.50,
    ):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._m_root = m_root
        self._k_inner = k_inner
        self._mm_alpha = mm_alpha
        self._c_puct = c_puct

    def _gumbel(self) -> float:
        u = max(1e-7, min(1.0 - 1e-7, self._rng.random()))
        return -math.log(-math.log(u))

    def _sample_chance(self, state) -> int:
        outcomes = state.chance_outcomes()
        r = self._rng.random()
        acc = 0.0
        for act, p in outcomes:
            acc += p
            if r <= acc:
                return act
        return outcomes[-1][0]

    def _eval_jp_raw(self, state) -> float:
        return eval_state_v2(state.engine, "JP", _EVAL_W)

    def _leaf_eval_jp(self, state) -> tuple[float, int]:
        """Exact chance/micro leaf evaluation; also returns proven win/loss if terminal."""
        if state.is_terminal():
            r = float(state.returns()[0])
            prov = PROVEN_JP_WIN if r > 0 else (PROVEN_MING_WIN if r < 0 else PROVEN_NONE)
            return r, prov
        raw = resolve_micro_and_chance(state, 0, self._eval_jp_raw, max_micro=5)
        if raw >= 9999.0:
            return 1.0, PROVEN_JP_WIN
        if raw <= -9999.0:
            return -1.0, PROVEN_MING_WIN
        v = raw / 450.0
        return (0.98 if v > 0.98 else (-0.98 if v < -0.98 else v)), PROVEN_NONE

    def _expand(self, node: _SHNode, state) -> None:
        node.expanded = True
        if state.is_terminal():
            r = float(state.returns()[0])
            node.mm_val = r
            node.proven = PROVEN_JP_WIN if r > 0 else (PROVEN_MING_WIN if r < 0 else PROVEN_NONE)
            return
        if state.is_chance_node():
            node.is_chance = True
            for out, prob in state.chance_outcomes():
                node.children[out] = _SHNode(-1, False, prior=prob)
            return

        cur = state.current_player()
        node.player = cur
        node.is_chance = False
        legal = dedup_actions(state.engine, state.legal_action_objects())
        if not legal:
            return
        if len(legal) == 1:
            node.children[action_id(legal[0])] = _SHNode(-1, False, prior=1.0)
            return

        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _ACT_W)
        cands = (
            select_diverse_candidates(scored, self._k_inner, max_per_unit=2)
            if state.engine.state.phase == PH_ACT else scored
        )
        m = cands[0][0]
        exps = [math.exp(max(-25.0, min(0.0, (sc - m) / 14.0))) for sc, _ in cands]
        tot = sum(exps) or 1.0
        for (_, a), e in zip(cands, exps):
            node.children[action_id(a)] = _SHNode(-1, False, prior=e / tot)

    def _select_inner(self, node: _SHNode, state) -> tuple[int, _SHNode]:
        if node.is_chance:
            a = self._sample_chance(state)
            child = node.children.get(a)
            if child is None:
                child = _SHNode(-1, False, prior=1.0)
                node.children[a] = child
            return a, child

        sign = 1.0 if node.player == 0 else -1.0
        parent_q = (sign * node.mc_sum / node.visits) if node.visits > 0 else 0.0
        fpu = parent_q - 0.05
        sqrt_n = math.sqrt(node.visits + 1.0)
        alpha = self._mm_alpha
        c_puct = self._c_puct

        best_sc = -1e18
        best_item = None
        for aid, ch in node.children.items():
            # MCTS-Solver shortcut: immediately pick a proven winning child for node.player
            if ch.proven != PROVEN_NONE and ((ch.proven == PROVEN_JP_WIN) == (node.player == 0)):
                return aid, ch
            if ch.visits > 0:
                q_mc = sign * ch.mc_sum / ch.visits
                q_mm = sign * ch.mm_val
                q = (1.0 - alpha) * q_mc + alpha * q_mm
            else:
                q = fpu
            sc = q + c_puct * ch.prior * sqrt_n / (1.0 + ch.visits)
            if sc > best_sc:
                best_sc = sc
                best_item = (aid, ch)
        return best_item

    def _backup_path(self, path: list[_SHNode], v_jp: float, prov: int) -> None:
        leaf = path[-1]
        leaf.visits += 1
        leaf.mc_sum += v_jp
        leaf.mm_val = v_jp
        if prov != PROVEN_NONE:
            leaf.proven = prov

        for i in range(len(path) - 2, -1, -1):
            n = path[i]
            n.visits += 1
            n.mc_sum += v_jp
            if not n.children:
                continue
            visited_ch = [c for c in n.children.values() if c.visits > 0]
            if not visited_ch:
                continue
            if n.is_chance:
                tot_p = sum(c.prior for c in visited_ch) or 1.0
                n.mm_val = sum(c.prior * c.mm_val for c in visited_ch) / tot_p
                # Chance node proven only if ALL outcomes proven same side
                if len(visited_ch) == len(n.children):
                    p0 = visited_ch[0].proven
                    if p0 != PROVEN_NONE and all(c.proven == p0 for c in visited_ch):
                        n.proven = p0
            elif n.player == 0:  # JP maximizes
                n.mm_val = max(c.mm_val for c in visited_ch)
                if any(c.proven == PROVEN_JP_WIN for c in visited_ch):
                    n.proven = PROVEN_JP_WIN
                elif len(visited_ch) == len(n.children) and all(c.proven == PROVEN_MING_WIN for c in visited_ch):
                    n.proven = PROVEN_MING_WIN
            else:  # MING minimizes JP score
                n.mm_val = min(c.mm_val for c in visited_ch)
                if any(c.proven == PROVEN_MING_WIN for c in visited_ch):
                    n.proven = PROVEN_MING_WIN
                elif len(visited_ch) == len(n.children) and all(c.proven == PROVEN_JP_WIN for c in visited_ch):
                    n.proven = PROVEN_JP_WIN

    def _simulate_from_child(self, root: _SHNode, aid: int, child: _SHNode, root_state) -> None:
        sim_state = root_state.clone()
        sim_state.apply_action(aid)
        path = [root, child]
        node = child

        while node.expanded and node.children and not sim_state.is_terminal() and node.proven == PROVEN_NONE:
            naid, nch = self._select_inner(node, sim_state)
            sim_state.apply_action(naid)
            node = nch
            path.append(node)

        if not sim_state.is_terminal() and not node.expanded and node.proven == PROVEN_NONE:
            self._expand(node, sim_state)
            if node.children:
                naid, nch = self._select_inner(node, sim_state)
                sim_state.apply_action(naid)
                node = nch
                path.append(node)

        if node.proven != PROVEN_NONE:
            v_jp = 1.0 if node.proven == PROVEN_JP_WIN else -1.0
            prov = node.proven
        else:
            v_jp, prov = self._leaf_eval_jp(sim_state)
        self._backup_path(path, v_jp, prov)

    def choose_action(self, state) -> Action:
        t0 = time.perf_counter()
        gm = state.engine
        legal = dedup_actions(gm, state.legal_action_objects())
        if len(legal) == 1:
            return legal[0]

        is_act = (gm.state.phase == PH_ACT)
        budget = self._budget_s if is_act else min(self._budget_s * 0.35, 0.025)
        deadline = t0 + budget
        sign = 1.0 if self._player_id == 0 else -1.0
        own_win_prov = PROVEN_JP_WIN if self._player_id == 0 else PROVEN_MING_WIN

        scored = score_actions_v2(gm, self._side, legal, _ACT_W)
        cands = (
            select_diverse_candidates(scored, self._m_root, max_per_unit=2)
            if is_act else scored
        )
        if len(cands) == 1:
            return cands[0][1]

        # Build root with prior logits + tiny Gumbel noise
        m_sc = cands[0][0]
        root = _SHNode(self._player_id, False)
        root.expanded = True
        aid_to_act: dict[int, Action] = {}
        gumbel_logits: dict[int, float] = {}

        for sc, a in cands:
            aid = action_id(a)
            aid_to_act[aid] = a
            logit = (sc - m_sc) / 22.0
            gumbel_logits[aid] = logit + 0.04 * self._gumbel()
            root.children[aid] = _SHNode(-1, False, prior=math.exp(max(-15.0, logit)))

        # Sequential Halving schedule: e.g. 12 -> 6 -> 3 -> 1
        active = list(aid_to_act.keys())
        # Initial 1-pass exact leaf evaluation on all active root arms
        for aid in active:
            if time.perf_counter() >= deadline and root.visits >= 2:
                break
            self._simulate_from_child(root, aid, root.children[aid], state)
            if root.children[aid].proven == own_win_prov:
                return aid_to_act[aid]

        # Halving rounds while time remains
        n_rounds = max(1, int(math.ceil(math.log2(max(2, len(active))))))
        round_idx = 0
        while len(active) > 1 and time.perf_counter() < deadline:
            rem_s = deadline - time.perf_counter()
            rem_rounds = max(1, n_rounds - round_idx)
            round_deadline = time.perf_counter() + rem_s / rem_rounds

            # Allocate simulations evenly across surviving arms in this round
            idx = 0
            while time.perf_counter() < round_deadline:
                aid = active[idx % len(active)]
                self._simulate_from_child(root, aid, root.children[aid], state)
                if root.children[aid].proven == own_win_prov:
                    return aid_to_act[aid]
                idx += 1
                if idx >= len(active) * 8:
                    break

            # Rank surviving arms by Gumbel + Completed-Q (blending MC + Implicit Minimax)
            def _arm_score(aid: int) -> float:
                ch = root.children[aid]
                if ch.proven == own_win_prov:
                    return 1e6
                if ch.proven != PROVEN_NONE:
                    return -1e6
                if ch.visits == 0:
                    return -10.0 + gumbel_logits[aid]
                q_mc = sign * ch.mc_sum / ch.visits
                q_mm = sign * ch.mm_val
                q_mix = (1.0 - self._mm_alpha) * q_mc + self._mm_alpha * q_mm
                # Scale Q to dominate small prior logits once visited
                return 3.5 * q_mix + 0.15 * gumbel_logits[aid]

            active.sort(key=_arm_score, reverse=True)
            keep = max(1, (len(active) + 1) // 2)
            active = active[:keep]
            round_idx += 1

        # Final pick: best surviving arm (or best visited arm if time ran out early)
        best_aid = active[0]
        return aid_to_act[best_aid]


def make_bot(player_id: int, seed: int):
    return GumbelSHMCTSBot(player_id=player_id, seed=seed)
