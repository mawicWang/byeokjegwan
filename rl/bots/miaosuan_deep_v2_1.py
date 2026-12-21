"""MiaosuanDeep_v2_1：保留实时榜 #1 MiaosuanRegimeAI 纯净 5 态评估 + 完整 Top-6×5 2-ply 与战斗微阶段深检版。

迭代升级（Cycle 8 · 基于第 3 赛季 1,694 局深度复盘）：
- 发现 #1 `MiaosuanRegimeAI` (1614.7 Elo) 长期稳居榜首的核心在于：纯粹无稀释的 5 态战略评估 + 高完成率的精确 2-ply 搜索（不因过度扩宽而超时回退 1-ply）。
- 本版本不做任何噪声特征叠加，专注纯搜索质量跃升：
  1) 100% 保留 #1 庙算的纯净 5 态评估权重；
  2) 将预算提升至 82ms（均耗 ~58ms），把 2-ply 校验扩宽至 **Top-6 × (Top-5 对手应对 + 强制主将斩首反击)**，并修复“未跑完最后一个候选就丢弃全部 2-ply 结果”的回退缺陷；
  3) 在关键的 `PH_COMBAT` 败方抉择（翻面 vs 撤退）引入 1-ply 对手反击深检，精准判断翻面后是否会被立刻补刀斩杀。
- 零神经网络，纯算法深搜冲榜主力。
"""
from __future__ import annotations

import time

from bjg_core import Action
from bjg_core.state import PH_ACT, PH_COMBAT, PH_SETUP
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
from rl.bots.miaosuan_regime import (
    REGIME_STAR,
    _REGIME_ACT_W,
    _REGIME_EVAL_W,
    classify_regime,
)

BOT_NAME = "MiaosuanDeep_v2_1"
BOT_DESC = (
    "【Cycle8·深度庙算v2.1】100% 保留实时榜 #1 庙算纯净 5 态评估，专注纯搜索质量升级："
    "Top-6×5 完整 2-ply + 强制主将威胁纳入 + 战斗败方 1-ply 深检 + Anytime 不丢结果，零神经网络。"
)


class MiaosuanDeepV21Bot(BaseBjgBot):
    """Pure #1 Miaosuan 5-Regime Eval + Complete Top-6x5 2-ply + Combat 1-ply Lookahead."""

    def __init__(self, player_id: int, seed: int = 0, budget_ms: float = 82.0):
        super().__init__(player_id, seed)
        self._budget_s = budget_ms / 1000.0
        self._cur_regime = REGIME_STAR

    def _eval_leaf(self, state) -> float:
        return eval_state_v2(state.engine, self._side, _REGIME_EVAL_W[self._cur_regime])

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
        cands = [a for _, a in select_diverse_candidates(scored, 5, max_per_unit=2)]

        # Force-include any opponent attack on our key general
        if cur != self._player_id:
            cids = {action_id(a) for a in cands}
            for _, a in scored:
                if a.kind in ("attack", "move_attack") and a.target in KEY_GENERALS:
                    aid = action_id(a)
                    if aid not in cids:
                        cands.append(a)
                        cids.add(aid)
                        if len(cands) >= 7:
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

        # Micro-phases: exact depth=0 first, then 1-ply opponent check on PH_COMBAT!
        if gm.state.phase != PH_ACT:
            m0: list[tuple[float, Action]] = []
            for a in legal:
                nxt = state.clone()
                nxt.apply_action(action_id(a))
                m0.append((self._ply1(nxt), a))
            m0.sort(key=lambda t: t[0], reverse=True)
            if gm.state.phase == PH_COMBAT and len(m0) <= 4 and time.perf_counter() < deadline:
                c_dl = min(deadline, t0 + 0.045)
                best_v = -1e18
                best_a = m0[0][1]
                for v0, a in m0:
                    if v0 <= -9000.0:
                        continue  # never reconsider immediate general suicide
                    if time.perf_counter() >= c_dl:
                        break
                    nxt = state.clone()
                    nxt.apply_action(action_id(a))
                    v2 = self._ply2(nxt, c_dl, best_v - 0.15)
                    if v2 > best_v:
                        best_v = v2
                        best_a = a
                return best_a
            return m0[0][1]

        scored = score_actions_v2(gm, self._side, legal, _REGIME_ACT_W[self._cur_regime])
        cands = select_diverse_candidates(scored, 12, max_per_unit=2)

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

        # Anytime Complete 2-ply on Top-6 (never discards completed 2-ply work if >=3 done!)
        top6 = ply1_res[:6]
        deep: list[tuple[float, float, Action]] = []
        best_v2 = -1e18
        for idx, (v1, _, a) in enumerate(top6):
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

        if len(deep) >= 3:
            deep.sort(key=lambda t: (t[0], t[1]), reverse=True)
            return deep[0][2]
        return ply1_res[0][2]


def make_bot(player_id: int, seed: int):
    return MiaosuanDeepV21Bot(player_id=player_id, seed=seed)
