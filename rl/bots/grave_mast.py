"""GraveMastGGP：Ludii 通用强博弈三件套（GRAVE 祖先 AMAF + MAST + LGR 反击表）MCTS 选手。

核心架构（流派 B · 通用博弈搜索三件套，零神经网络）：
- GRAVE（Generalized RAVE）：利用《碧蹄馆》交替激活中动作次序可交换的特性（AMAF），向上借用最近满足阈值祖先节点的 AMAF 统计，大幅加速低预算 MCTS 收敛。
- MAST（Move-Average Sampling Technique）：维护全局动作特征 `(side, unit, kind, target)` 的历史均值表，用 Gibbs 采样引导 rollout。
- LGR（Last Good Reply）：记忆“对手走动作 X 后我方回击动作 Y 效果最佳”，在树内与 rollout 优先触发战术反击。
- 单步硬预算 75ms，零神经网络。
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
from rl.bots._search_core import dedup_actions, norm_eval
from rl.bots._v2_eval import eval_state_v2, score_actions_v2

BOT_NAME = "GraveMastGGP"
BOT_DESC = (
    "【流派B·Ludii通用博弈】GRAVE（祖先 AMAF 共享统计）+ MAST（动作历史胜率引导）+ "
    "LGR（上次最佳反击表）三件套 MCTS，擅长在线发现交替激活次序协同，零神经网络。"
)

_EVAL_W = {
    "morale": 1.48,
    "star_proj": 1.72,
    "general_safety": 1.60,
    "general_hunt": 1.30,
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


def _mast_key(player: int, a: Action) -> tuple:
    dst = a.path[-1] if a.path else a.cell
    return (player, a.unit, a.kind, a.target or dst)


class _GNode:
    __slots__ = (
        "player", "is_chance", "prior", "visits", "val_sum",
        "amaf_v", "amaf_s", "children", "expanded",
    )

    def __init__(self, player: int, is_chance: bool, prior: float = 1.0):
        self.player = player
        self.is_chance = is_chance
        self.prior = prior
        self.visits = 0
        self.val_sum = 0.0  # JP(0) perspective in [-1, 1]
        self.amaf_v: dict[int, int] = {}
        self.amaf_s: dict[int, float] = {}
        self.children: dict[int, _GNode] = {}
        self.expanded = False


class GraveMastGGPBot(BaseBjgBot):
    """GRAVE + MAST + LGR MCTS (Ludii GGP trio) with exact leaf expectation."""

    def __init__(
        self,
        player_id: int,
        seed: int = 0,
        budget_ms: float = 75.0,
        ref_threshold: int = 18,
        grave_bias: float = 0.00025,
        c_exp: float = 0.48,
        k_root: int = 10,
        k_inner: int = 5,
    ):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._ref = ref_threshold
        self._grave_bias = grave_bias
        self._c_exp = c_exp
        self._k_root = k_root
        self._k_inner = k_inner
        # Persistent MAST & LGR tables (cleared each game)
        self._mast_sum: dict[tuple, float] = {}
        self._mast_cnt: dict[tuple, int] = {}
        self._lgr: dict[int, int] = {}  # last_opp_aid -> best_reply_aid

    def restart_at(self, state) -> None:
        self._mast_sum.clear()
        self._mast_cnt.clear()
        self._lgr.clear()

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

    def _leaf_value_jp(self, state) -> float:
        raw = resolve_micro_and_chance(state, 0, self._eval_jp_raw, max_micro=5)
        return norm_eval(raw, 450.0)

    def _expand(self, node: _GNode, state, is_root: bool, prev_aid: int | None) -> None:
        node.expanded = True
        if state.is_terminal():
            return
        if state.is_chance_node():
            node.is_chance = True
            for out, prob in state.chance_outcomes():
                node.children[out] = _GNode(-1, False, prior=prob)
            return

        cur = state.current_player()
        node.player = cur
        node.is_chance = False
        legal = dedup_actions(state.engine, state.legal_action_objects())
        if not legal:
            return
        if len(legal) == 1:
            node.children[action_id(legal[0])] = _GNode(-1, False, prior=1.0)
            return

        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _ACT_W)
        # Incorporate MAST & LGR prior bonus!
        lgr_reply = self._lgr.get(prev_aid) if prev_aid is not None else None
        boosted = []
        for sc, a in scored:
            aid = action_id(a)
            mk = _mast_key(cur, a)
            cnt = self._mast_cnt.get(mk, 0)
            mast_b = (self._mast_sum[mk] / cnt) * 8.0 if cnt >= 2 else 0.0
            lgr_b = 4.5 if (lgr_reply is not None and aid == lgr_reply) else 0.0
            boosted.append((sc + mast_b + lgr_b, a))
        boosted.sort(key=lambda t: t[0], reverse=True)

        if state.engine.state.phase == PH_ACT:
            k = self._k_root if is_root else self._k_inner
            cands = select_diverse_candidates(boosted, k, max_per_unit=2)
        else:
            cands = boosted

        m = cands[0][0]
        exps = [math.exp(max(-25.0, min(0.0, (sc - m) / 16.0))) for sc, _ in cands]
        tot = sum(exps) or 1.0
        for (_, a), e in zip(cands, exps):
            node.children[action_id(a)] = _GNode(-1, False, prior=e / tot)

    def _select_grave(self, node: _GNode, ref_node: _GNode, state) -> tuple[int, _GNode]:
        if node.is_chance:
            a = self._sample_chance(state)
            ch = node.children.get(a)
            if ch is None:
                ch = _GNode(-1, False, prior=1.0)
                node.children[a] = ch
            return a, ch

        sign = 1.0 if node.player == 0 else -1.0
        parent_q = (sign * node.val_sum / node.visits) if node.visits > 0 else 0.0
        fpu = parent_q - 0.05
        sqrt_n = math.sqrt(node.visits + 1.0)
        b_const = self._grave_bias
        c_exp = self._c_exp

        best_sc = -1e18
        best_item = None
        for aid, ch in node.children.items():
            q = (sign * ch.val_sum / ch.visits) if ch.visits > 0 else fpu
            av = ref_node.amaf_v.get(aid, 0)
            if av > 0:
                q_amaf = sign * ref_node.amaf_s[aid] / av
                beta = av / (ch.visits + av + b_const * ch.visits * av)
                q_comb = (1.0 - beta) * q + beta * q_amaf
            else:
                q_comb = q
            sc = q_comb + c_exp * ch.prior * sqrt_n / (1.0 + ch.visits)
            if sc > best_sc:
                best_sc = sc
                best_item = (aid, ch)
        return best_item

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

        root = _GNode(self._player_id, False)
        self._expand(root, state, is_root=True, prev_aid=None)
        if not root.children:
            return legal[0]
        if len(root.children) == 1:
            aid = next(iter(root.children))
            for a in legal:
                if action_id(a) == aid:
                    return a

        aid_to_act = {action_id(a): a for a in legal}

        # Warm-start all root arms once with exact leaf expectation
        for aid, ch in root.children.items():
            sim = state.clone()
            sim.apply_action(aid)
            v_jp = self._leaf_value_jp(sim)
            if sign * v_jp >= 0.9999:
                return aid_to_act[aid]
            ch.visits += 1
            ch.val_sum += v_jp
            root.visits += 1
            root.val_sum += v_jp
            root.amaf_v[aid] = root.amaf_v.get(aid, 0) + 1
            root.amaf_s[aid] = root.amaf_s.get(aid, 0.0) + v_jp

        sims = root.visits
        while time.perf_counter() < deadline and sims < 320:
            sim = state.clone()
            path: list[_GNode] = [root]
            played: list[tuple[int, int]] = []  # (player, aid)
            node = root
            ref_node = root
            prev_aid = None

            while node.expanded and node.children and not sim.is_terminal():
                if not node.is_chance and node.visits >= self._ref:
                    ref_node = node
                cur_p = node.player
                aid, ch = self._select_grave(node, ref_node, sim)
                if not node.is_chance:
                    played.append((cur_p, aid))
                    prev_aid = aid
                sim.apply_action(aid)
                node = ch
                path.append(node)

            if not sim.is_terminal() and not node.expanded:
                self._expand(node, sim, is_root=False, prev_aid=prev_aid)
                if node.children:
                    cur_p = node.player
                    aid, ch = self._select_grave(node, ref_node, sim)
                    if not node.is_chance:
                        played.append((cur_p, aid))
                    sim.apply_action(aid)
                    node = ch
                    path.append(node)

            v_jp = self._leaf_value_jp(sim)

            # Backup node values + GRAVE AMAF tables + MAST + LGR
            for idx, n in enumerate(path):
                n.visits += 1
                n.val_sum += v_jp
                if not n.is_chance:
                    # Update AMAF for all subsequent moves by n.player in this simulation
                    seen_p = set()
                    for pl, a_id in played:
                        if pl == n.player and a_id not in seen_p:
                            seen_p.add(a_id)
                            n.amaf_v[a_id] = n.amaf_v.get(a_id, 0) + 1
                            n.amaf_s[a_id] = n.amaf_s.get(a_id, 0.0) + v_jp

            # Update MAST & LGR for played trajectory
            for k_i, (pl, a_id) in enumerate(played):
                p_val = v_jp if pl == 0 else -v_jp
                act_obj = aid_to_act.get(a_id)
                if act_obj is not None:
                    mk = _mast_key(pl, act_obj)
                    self._mast_cnt[mk] = self._mast_cnt.get(mk, 0) + 1
                    self._mast_sum[mk] = self._mast_sum.get(mk, 0.0) + p_val
                if k_i > 0 and p_val > 0.15 and played[k_i - 1][0] != pl:
                    self._lgr[played[k_i - 1][1]] = a_id

            sims += 1

        max_v = max(c.visits for c in root.children.values())
        min_req = max(1, max_v // 3)
        eligible = [(aid, c) for aid, c in root.children.items() if c.visits >= min_req]
        best_aid = max(
            eligible,
            key=lambda kv: (sign * kv[1].val_sum / kv[1].visits, kv[1].visits),
        )[0]
        return aid_to_act.get(best_aid, legal[0])


def make_bot(player_id: int, seed: int):
    return GraveMastGGPBot(player_id=player_id, seed=seed)
