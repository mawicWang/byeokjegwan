"""RHEASequenceBot：滚动时域演化规划（Rolling Horizon Evolutionary Algorithm + Shift Buffer）。

核心架构（流派 D · 演化规划，零神经网络）：
- 将我方未来 H=4 步的行动序列编码为“宏观战术意图基因染色体”（斩首/锁星/侧翼强攻/牵制重整/平衡推进），动态解码为当前合法动作，避免绝对动作 ID 失效。
- 在 68ms 时间预算内执行 (1+1) 精英演化循环（变异单个基因 + 前瞻推演精确 1-ply EV 与 4-ply 视界终值），并通过 Shift Buffer 将上一拍最优基因组的后半段平移复用至下一拍。
- 兼具多步协同规划能力与演化探索多样性，零神经网络。
"""
from __future__ import annotations

import time

from bjg_core import Action
from bjg_core.state import PH_ACT, PH_SETUP
from rl.bjg_env import action_id
from rl.bots._common import BaseBjgBot, SIDE_OF_PLAYER, resolve_micro_and_chance, select_diverse_candidates
from rl.bots._search_core import dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "RHEASequenceBot"
BOT_DESC = (
    "【流派D·滚动时域演化】RHEA 演化规划器：编码未来 4 步战术意图基因序列 + Shift Buffer "
    "跨步复用最优后半段计划 + 精确机会前瞻适应度评估，棋风灵活，零神经网络。"
)

_GENES: tuple[dict[str, float], ...] = (
    {"aggression": 1.65, "star_control": 1.10, "pinning": 1.05, "retreat_block": 1.80, "morale_care": 1.05},  # 0: decap
    {"aggression": 0.90, "star_control": 1.90, "pinning": 1.50, "retreat_block": 1.00, "morale_care": 1.50},  # 1: star
    {"aggression": 0.85, "star_control": 1.55, "pinning": 1.95, "retreat_block": 0.95, "morale_care": 1.75},  # 2: pin
    {"aggression": 1.45, "star_control": 1.40, "pinning": 1.25, "retreat_block": 1.40, "morale_care": 1.18},  # 3: flank
    {"aggression": 1.12, "star_control": 1.52, "pinning": 1.52, "retreat_block": 1.18, "morale_care": 1.42},  # 4: balanced
)

_EVAL_W = {
    "morale": 1.48,
    "star_proj": 1.75,
    "general_safety": 1.62,
    "general_hunt": 1.32,
    "material": 1.05,
    "position": 1.45,
    "pinning": 1.52,
    "flank": 1.18,
    "tempo": 1.08,
}


class RHEASequenceBot(BaseBjgBot):
    """Rolling Horizon Evolutionary Algorithm with Shift Buffer."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 65.0, horizon: int = 4):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._horizon = horizon
        # Shift buffer: stores tail of best (gene_idx, rank_offset) sequence from previous step
        self._shift_buf: list[tuple[int, int]] = []

    def restart_at(self, state) -> None:
        self._shift_buf.clear()

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _EVAL_W)

    def _advance_micro(self, state) -> object:
        cur = state.clone()
        guard = 0
        while not cur.is_terminal() and guard < 8:
            guard += 1
            if cur.is_chance_node():
                outs = cur.chance_outcomes()
                cur.apply_action(max(outs, key=lambda x: x[1])[0])
                continue
            if cur.engine.state.phase in (PH_ACT, PH_SETUP):
                break
            lg = cur.legal_action_objects()
            if not lg:
                break
            if len(lg) == 1:
                cur.apply_action(action_id(lg[0]))
            else:
                sc = score_actions_v2(cur.engine, SIDE_OF_PLAYER[cur.current_player()], lg, _GENES[4])
                cur.apply_action(action_id(sc[0][1]))
        return cur

    def _decode_gene(self, state, gene: tuple[int, int]) -> Action:
        gm = state.engine
        legal = dedup_actions(gm, state.legal_action_objects())
        if len(legal) == 1:
            return legal[0]
        g_idx, rank_off = gene
        scored = score_actions_v2(gm, SIDE_OF_PLAYER[state.current_player()], legal, _GENES[g_idx])
        cands = select_diverse_candidates(scored, 4, max_per_unit=2)
        return cands[min(rank_off, len(cands) - 1)][1]

    def _fitness(self, root_state, first_action: Action, genome: list[tuple[int, int]], deadline: float) -> float:
        nxt = root_state.clone()
        nxt.apply_action(action_id(first_action))
        ev1 = resolve_micro_and_chance(nxt, self._player_id, self._eval_leaf, max_micro=5)
        if ev1 >= 9999.0 or ev1 <= -9999.0 or time.perf_counter() >= deadline:
            return ev1

        cur = self._advance_micro(nxt)
        gene_ptr = 1
        for _ in range(self._horizon - 1):
            if cur.is_terminal() or time.perf_counter() >= deadline:
                break
            if cur.current_player() == self._player_id:
                g = genome[gene_ptr] if gene_ptr < len(genome) else (4, 0)
                gene_ptr += 1
                a = self._decode_gene(cur, g)
            else:
                a = self._decode_gene(cur, (4, 0))
            cur.apply_action(action_id(a))
            cur = self._advance_micro(cur)

        ev_h = resolve_micro_and_chance(cur, self._player_id, self._eval_leaf, max_micro=4)
        return 0.45 * ev1 + 0.55 * ev_h

    def _mutate(self, genome: list[tuple[int, int]]) -> list[tuple[int, int]]:
        child = list(genome)
        idx = self._rng.randrange(len(child))
        g_idx = self._rng.randrange(len(_GENES))
        rank_off = 0 if self._rng.random() < 0.70 else self._rng.choice((1, 2))
        child[idx] = (g_idx, rank_off)
        return child

    def choose_action(self, state) -> Action:
        t0 = time.perf_counter()
        deadline = t0 + self._budget_s
        gm = state.engine
        legal = dedup_actions(gm, state.legal_action_objects())
        if len(legal) == 1:
            return legal[0]

        if gm.state.phase != PH_ACT:
            best_v = -1e18
            best_a = legal[0]
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = resolve_micro_and_chance(nxt, self._player_id, self._eval_leaf, max_micro=6)
                if v > best_v:
                    best_v = v
                    best_a = a
            return best_a

        # Build initial elite genome using Shift Buffer from previous step
        if len(self._shift_buf) >= self._horizon:
            best_genome = list(self._shift_buf[: self._horizon])
        else:
            best_genome = list(self._shift_buf) + [(4, 0)] * (self._horizon - len(self._shift_buf))

        # Precompute top-8 diverse root candidates so gene 0 always explores distinct legal moves
        scored_root = score_actions_v2(gm, self._side, legal, _GENES[4])
        root_cands = [a for _, a in select_diverse_candidates(scored_root, 8, max_per_unit=2)]

        # Evaluate initial elite + seed population across root candidates
        best_a = self._decode_gene(state, best_genome[0])
        best_fit = self._fitness(state, best_a, best_genome, deadline)
        if best_fit >= 9999.0:
            self._shift_buf = best_genome[1:] + [(4, 0)]
            return best_a

        evaluated_aids = {action_id(best_a)}
        for idx, cand_a in enumerate(root_cands):
            if time.perf_counter() >= deadline:
                break
            aid = action_id(cand_a)
            if aid in evaluated_aids:
                continue
            evaluated_aids.add(aid)
            g_cand = [(idx % len(_GENES), 0)] + best_genome[1:]
            fit = self._fitness(state, cand_a, g_cand, deadline)
            if fit >= 9999.0:
                self._shift_buf = g_cand[1:] + [(4, 0)]
                return cand_a
            if fit > best_fit:
                best_fit = fit
                best_genome = g_cand
                best_a = cand_a

        # (1+1) EA evolutionary refinement loop within remaining time budget
        gens = 0
        while time.perf_counter() < deadline and gens < 24:
            mut = self._mutate(best_genome)
            cand_a = self._decode_gene(state, mut[0])
            fit = self._fitness(state, cand_a, mut, deadline)
            if fit >= 9999.0:
                self._shift_buf = mut[1:] + [(4, 0)]
                return cand_a
            if fit > best_fit:
                best_fit = fit
                best_genome = mut
                best_a = cand_a
            gens += 1

        # Shift Buffer: preserve tail of best multi-step plan for next turn
        self._shift_buf = best_genome[1:] + [(4, 0)]
        return best_a


def make_bot(player_id: int, seed: int):
    return RHEASequenceBot(player_id=player_id, seed=seed)
