"""MiaosuanSPSA_v2：实时榜 #1 MiaosuanRegimeAI (1653 Elo) × #2 SPSAEvolvedKing (1595 Elo) 纯净融合版。

迭代升级（Cycle 5 · 基于第 3 赛季 1,639 局战报）：
- 联赛数据证明：`MiaosuanRegimeAI` 的 5 态战略状态机（1652.6 Elo，明军 24/26 惊人 92.3% 胜率）与 `SPSAEvolvedKing` 的 SPSA 进化权重+空间势场（1594.8 Elo）稳居全联盟前二。
- 本版本做纯净融合与微操深化：
  1) 保留最稳健的 5 态战略状态机，以 SPSA 进化出的 9 维最优权重为 `STAR_LOCK` 基准，其余 4 态围绕 SPSA 中心做干净的比例缩放；
  2) 仅在阵地/士气/残局态融合 `0.35 × compute_influence_bonus` 空间势场，在 `SURVIVAL_PROTECT` 与 `DECAP_KILL` 态保持纯粹主将攻防信号不被稀释；
  3) **2-ply 反击校验强制包含对手所有针对己方主将的合法攻击**（防漏算排名靠后的冷门斩首反杀），单步硬预算 58ms，零神经网络。
"""
from __future__ import annotations

import time

from bjg_core import Action
from bjg_core.state import PH_ACT, PH_SETUP
from rl.bjg_env import action_id
from rl.bots._common import (
    BaseBjgBot,
    KEY_GENERALS,
    SIDE_OF_PLAYER,
    resolve_micro_and_chance,
    select_diverse_candidates,
)
from rl.bots._search_core import dedup_actions
from rl.bots._v2_eval import eval_state_v2, score_actions_v2
from rl.bots.influence_field import compute_influence_bonus
from rl.bots.miaosuan_regime import (
    REGIME_DECAP,
    REGIME_ENDGAME,
    REGIME_MORALE,
    REGIME_STAR,
    REGIME_SURVIVAL,
    classify_regime,
)

BOT_NAME = "MiaosuanSPSA_v2"
BOT_DESC = (
    "【Cycle5·庙算SPSA融合v2】纯净融合第 3 赛季 #1 庙算 5 态状态机与 #2 SPSA 进化权重+空间势场，"
    "并在 2-ply 校验中强制纳入对手所有主将斩首反击，零神经网络。"
)

# SPSA-evolved center weights (#2 1594.8 Elo)
_SPSA_BASE = {
    "morale": 1.5336,
    "star_proj": 1.8034,
    "general_safety": 1.6622,
    "general_hunt": 1.3834,
    "material": 1.1074,
    "position": 1.4089,
    "pinning": 1.5488,
    "flank": 1.2884,
    "tempo": 1.0971,
}


def _scale_w(mults: dict[str, float]) -> dict[str, float]:
    return {k: v * mults.get(k, 1.0) for k, v in _SPSA_BASE.items()}


_REGIME_EVAL_W = {
    REGIME_SURVIVAL: _scale_w({"morale": 0.90, "star_proj": 0.85, "general_safety": 1.50, "general_hunt": 0.78, "pinning": 1.28, "flank": 0.85}),
    REGIME_DECAP:    _scale_w({"morale": 0.88, "star_proj": 0.85, "general_safety": 1.00, "general_hunt": 1.65, "flank": 1.32, "tempo": 1.12}),
    REGIME_ENDGAME:  _scale_w({"morale": 1.40, "star_proj": 1.28, "general_safety": 1.08, "material": 0.85, "tempo": 1.08}),
    REGIME_MORALE:   _scale_w({"morale": 1.22, "star_proj": 1.12, "general_hunt": 1.05, "tempo": 1.10}),
    REGIME_STAR:     dict(_SPSA_BASE),
}

_REGIME_ACT_W = {
    REGIME_SURVIVAL: {"aggression": 0.95, "star_control": 1.38, "pinning": 2.00, "retreat_block": 1.00, "morale_care": 1.68},
    REGIME_DECAP:    {"aggression": 1.65, "star_control": 1.25, "pinning": 1.28, "retreat_block": 1.90, "morale_care": 1.28},
    REGIME_ENDGAME:  {"aggression": 1.12, "star_control": 1.98, "pinning": 1.60, "retreat_block": 1.18, "morale_care": 1.72},
    REGIME_MORALE:   {"aggression": 1.26, "star_control": 1.78, "pinning": 1.52, "retreat_block": 1.32, "morale_care": 1.58},
    REGIME_STAR:     {"aggression": 1.20, "star_control": 1.62, "pinning": 1.58, "retreat_block": 1.32, "morale_care": 1.50},
}


class MiaosuanSPSAV2Bot(BaseBjgBot):
    """Pure fusion of #1 Miaosuan 5-Regime + #2 SPSA Weights + Forced-Gen-Threat 2-ply."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 58.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._cur_regime = REGIME_STAR

    def _eval_leaf(self, state) -> float:
        gm = state.engine
        base = eval_state_v2(gm, self._side, _REGIME_EVAL_W[self._cur_regime])
        if abs(base) >= 9000.0:
            return base
        # Blend spatial field in positional/morale/endgame regimes; keep survival/decap signals pure
        if self._cur_regime in (REGIME_STAR, REGIME_MORALE, REGIME_ENDGAME):
            return base + 0.35 * compute_influence_bonus(gm, self._side)
        return base

    def _ply1(self, state) -> float:
        return resolve_micro_and_chance(state, self._player_id, self._eval_leaf, max_micro=5)

    def _ply2(self, state, deadline: float, alpha: float = -1e18) -> float:
        if state.is_terminal():
            r = state.returns()[self._player_id]
            return 10000.0 if r > 0 else (-10000.0 if r < 0 else 0.0)
        if state.is_chance_node():
            val = 0.0
            for out, prob in state.chance_outcomes():
                nxt = state.clone()
                nxt.apply_action(out)
                val += prob * self._ply2(nxt, deadline, -1e18)
            return val
        ph = state.engine.state.phase
        if ph not in (PH_ACT, PH_SETUP):
            cur = state.current_player()
            legal = state.legal_action_objects()
            if len(legal) == 1:
                nxt = state.clone()
                nxt.apply_action(action_id(legal[0]))
                return self._ply2(nxt, deadline, alpha)
            maximizing = (cur == self._player_id)
            best = -1e18 if maximizing else 1e18
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._ply2(nxt, deadline, alpha if not maximizing else -1e18)
                if maximizing:
                    if v > best:
                        best = v
                else:
                    if v < best:
                        best = v
                        if best <= alpha:
                            break
            return best

        if time.perf_counter() >= deadline:
            return self._eval_leaf(state)

        cur = state.current_player()
        legal = dedup_actions(state.engine, state.legal_action_objects())
        if not legal:
            return self._eval_leaf(state)
        scored = score_actions_v2(state.engine, SIDE_OF_PLAYER[cur], legal, _REGIME_ACT_W[REGIME_STAR])
        cands = [a for _, a in select_diverse_candidates(scored, 4, max_per_unit=2)]

        # Always include any opponent attack targeting a key general (prevents blind-spot decapitation!)
        if cur != self._player_id:
            cand_ids = {action_id(a) for a in cands}
            for _, a in scored:
                if a.kind in ("attack", "move_attack") and a.target in KEY_GENERALS:
                    aid = action_id(a)
                    if aid not in cand_ids:
                        cands.append(a)
                        cand_ids.add(aid)
                        if len(cands) >= 6:
                            break

        maximizing = (cur == self._player_id)
        best = -1e18 if maximizing else 1e18
        for a in cands:
            if time.perf_counter() >= deadline and -1e12 < best < 1e12:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v = self._ply1(nxt)
            if maximizing:
                if v > best:
                    best = v
            else:
                if v < best:
                    best = v
                    if best <= alpha:
                        break
        return best

    def choose_action(self, state) -> Action:
        t0 = time.perf_counter()
        deadline = t0 + self._budget_s
        gm = state.engine
        legal = dedup_actions(gm, state.legal_action_objects())
        if len(legal) == 1:
            return legal[0]

        if gm.state.phase == PH_SETUP:
            for a in legal:
                if a.cell == (1, 1):
                    return a
            return legal[0]

        self._cur_regime = classify_regime(gm, self._side)

        if gm.state.phase != PH_ACT:
            best_v = -1e18
            best_a = legal[0]
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                v = self._ply1(nxt)
                if v > best_v:
                    best_v = v
                    best_a = a
            return best_a

        scored = score_actions_v2(gm, self._side, legal, _REGIME_ACT_W[self._cur_regime])
        cands = select_diverse_candidates(scored, 10, max_per_unit=2)

        ply1_res: list[tuple[float, float, Action]] = []
        for h_sc, a in cands:
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v1 = self._ply1(nxt)
            if v1 >= 9999.0:
                return a
            ply1_res.append((v1, h_sc, a))

        ply1_res.sort(key=lambda t: (t[0], t[1]), reverse=True)
        if time.perf_counter() >= deadline:
            return ply1_res[0][2]

        top5 = ply1_res[:5]
        deep: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        for idx, (v1, _, a) in enumerate(top5):
            if idx > 0 and time.perf_counter() >= deadline:
                break
            nxt = state.clone()
            nxt.apply_action(action_id(a))
            v2 = self._ply2(nxt, deadline, best_v2 - 0.15)
            if v2 >= 9999.0:
                return a
            if v2 > best_v2:
                best_v2 = v2
            deep.append((v2, v1, a))

        if len(deep) == len(top5):
            deep.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return deep[0][2]
        return ply1_res[0][2]


def make_bot(player_id: int, seed: int):
    return MiaosuanSPSAV2Bot(player_id=player_id, seed=seed)
