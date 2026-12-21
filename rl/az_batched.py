"""碧蹄馆 · 同进程多局批量 MCTS + MPS GPU 直连自博弈引擎。

核心原理（消除跨进程 Pipe 延迟 + 吃满 Apple Silicon MPS GPU）：
- 每个进程内同时推进 B=16 局对局，所有局的 MCTS 树展开都在本进程内直接把叶节点拼成
  batch=16 Tensor 一次送入 MPS GPU（~4ms/16 局 = 0.25ms/局，零 Pipe 通信开销）。
- 任意一局结束后立刻原地补位新局（零长尾空等），同时支持多进程并行共享 MPS GPU。
- MCTS 算法严格对齐 OpenSpiel MCTSBot：PUCT、Dirichlet 根噪声、机会节点采样、
  连动同方视角正确回传、温度采样与根访问分布提取。
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from typing import Any

import numpy as np
import torch

from rl.bjg_net import N_BOARD, BOARD_SHAPE, obs_batch_to_tensors
from rl.bjg_spiel import BjgHeuristicBot
from rl.common import load_bot_factory

try:
    from bjg_fast import FastSpielState as _FastSpielState
    from bjg_fast.mcts import FastMCTSPool as _FastMCTSPool, OBS_LEN as _OBS_LEN
except Exception:
    _FastSpielState = None
    _FastMCTSPool = None
    _OBS_LEN = 1678

JP, MING = 0, 1


class _Node:
    __slots__ = ("player", "prior", "n", "w", "children", "is_chance", "expanded")

    def __init__(self, player: int, prior: float = 0.0, is_chance: bool = False):
        self.player = player
        self.prior = prior
        self.n = 0
        self.w = 0.0
        self.children: dict[int, _Node] = {}
        self.is_chance = is_chance
        self.expanded = False


class _Slot:
    """单局流式状态机槽位。"""
    __slots__ = (
        "state", "fast_state", "initial", "history", "samples", "decisions",
        "opp_side", "opp_bot", "opp_label", "eff_noise", "eff_temp_moves",
        "root", "sims_done", "cur_sims", "cur_full", "noise_applied",
        "pending_path", "pending_state", "pending_obs_key", "pending_legal",
    )

    def __init__(self):
        self.state = None
        self.fast_state = None
        self.root = None
        self.sims_done = 0
        self.cur_sims = 0
        self.cur_full = True
        self.noise_applied = False
        self.pending_path = None
        self.pending_state = None
        self.pending_obs_key = None
        self.pending_legal = None


class BatchedMCTSRunner:
    """同进程 B 局并发批量 MCTS 自博弈引擎（直连 MPS/CPU），支持 KataGo Playout Cap Randomization。"""

    def __init__(self, game, net, device: torch.device, rng: np.random.RandomState,
                 batch_games: int = 16, sims: int = 128, temp_moves: int = 28,
                 uct_c: float = 1.5, noise: tuple[float, float] | None = (0.3, 0.2),
                 cache_size: int = 60000, fast_sims: int = 0, fast_prob: float = 0.0,
                 use_fp16: bool = True):
        self.game = game
        self.net = net
        self.device = device
        self.use_fp16 = bool(use_fp16 and device.type == "mps")
        self.p_w = net.policy[3].weight.detach().float().cpu().numpy()
        self.p_b = net.policy[3].bias.detach().float().cpu().numpy()
        if self.use_fp16:
            self.net = net.to(device=device, dtype=torch.float16)
        self.rng = rng
        self.batch_games = batch_games
        self.sims = sims
        self.fast_sims = fast_sims
        self.fast_prob = fast_prob
        self.temp_moves = temp_moves
        self.uct_c = uct_c
        self.noise = noise
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple, tuple[np.ndarray, float]] = OrderedDict()
        self.infer_calls = 0
        self.cache_hits = 0
        self.total_sims = 0

    def clear_cache(self) -> None:
        self._cache.clear()

    def _cache_get(self, key):
        v = self._cache.get(key)
        if v is not None:
            self._cache.move_to_end(key)
            self.cache_hits += 1
        return v

    def _cache_put(self, key, val):
        self._cache[key] = val
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def _init_slot(self, slot: _Slot, opp_spec: tuple[str, str | None] | None) -> None:
        st = self.game.new_initial_state()
        slot.state = st
        slot.fast_state = _FastSpielState(bombard=False) if _FastSpielState is not None else None
        slot.initial = st.engine.serialize()
        slot.history = []
        slot.samples = []
        slot.decisions = 0
        if opp_spec is not None:
            opp_name, opp_file = opp_spec
            slot.opp_side = int(self.rng.randint(2))
            slot.opp_label = opp_name
            seed = int(self.rng.randint(1 << 30))
            if opp_file is None:
                slot.opp_bot = BjgHeuristicBot(slot.opp_side, seed=seed)
            else:
                slot.opp_bot = load_bot_factory(opp_file)(slot.opp_side, seed)
            slot.eff_noise = (min(self.noise[0], 0.15), self.noise[1]) if self.noise else None
            slot.eff_temp_moves = min(self.temp_moves, 14)
        else:
            slot.opp_side = None
            slot.opp_bot = None
            slot.opp_label = "self"
            slot.eff_noise = self.noise
            slot.eff_temp_moves = self.temp_moves
        slot.root = None
        slot.sims_done = -1
        slot.noise_applied = False
        slot.pending_path = None

    def _apply_real(self, slot: _Slot, a: int) -> None:
        slot.history.append(a)
        slot.state.apply_action(a)
        if slot.fast_state is not None:
            slot.fast_state.apply_action(a)
        # MCTS 子树复用：沿真实动作向下继承已有子树
        if slot.root is not None:
            slot.root = slot.root.children.get(a)

    def _advance_non_ai(self, slot: _Slot) -> bool:
        """推进所有机会节点和对手 Bot 步。返回 True 表示对局已终局。"""
        st = slot.state
        while not st.is_terminal():
            if st.is_chance_node():
                outs, ps = zip(*st.chance_outcomes())
                a = int(self.rng.choice(outs, p=ps))
                self._apply_real(slot, a)
                continue
            p = st.current_player()
            if p == slot.opp_side:
                a = int(slot.opp_bot.step(st))
                self._apply_real(slot, a)
                continue
            return False
        return True

    def _apply_dirichlet(self, node: _Node, noise: tuple[float, float] | None) -> None:
        if not noise or not node.children:
            return
        eps, alpha = noise
        if eps <= 0:
            return
        ch = list(node.children.values())
        d = self.rng.dirichlet([alpha] * len(ch))
        for c, dv in zip(ch, d):
            c.prior = (1.0 - eps) * c.prior + eps * float(dv)

    def _backup(self, path: list[_Node], leaf_val_jp: float) -> None:
        """按 JP 绝对视角 leaf_val_jp ∈ [-1, 1] 回传整条路径。"""
        for i in range(len(path) - 1, -1, -1):
            node = path[i]
            node.n += 1
            if i > 0:
                parent_p = path[i - 1].player
                if parent_p == JP:
                    node.w += leaf_val_jp
                elif parent_p == MING:
                    node.w -= leaf_val_jp

    def _expand_node(self, node: _Node, legal: tuple[int, ...], sub_logits: np.ndarray,
                     is_root: bool, noise: tuple[float, float] | None) -> None:
        sub = sub_logits - sub_logits.max()
        e = np.exp(sub)
        probs = e / e.sum()
        p = node.player
        node.children = {int(a): _Node(p, float(pr)) for a, pr in zip(legal, probs)}
        node.expanded = True
        if is_root:
            self._apply_dirichlet(node, noise)

    def _prepare_turn(self, slot: _Slot) -> None:
        """为新一步决策初始化/复用 root，并决定本步是全量步还是 KataGo 快速步。"""
        st = slot.fast_state if slot.fast_state is not None else slot.state
        if self.fast_sims > 0 and self.fast_prob > 0.0 and self.rng.rand() < self.fast_prob:
            slot.cur_sims = self.fast_sims
            slot.cur_full = False
        else:
            slot.cur_sims = self.sims
            slot.cur_full = True
        if slot.root is None:
            slot.root = _Node(st.current_player(), 1.0)
            slot.sims_done = 0
            slot.noise_applied = False
        else:
            # 复用已有子树访问数（最多折抵一半模拟预算，确保仍做充分新探索）
            slot.root.player = st.current_player()
            slot.sims_done = min(slot.root.n, slot.cur_sims // 2)
            slot.noise_applied = False
            if slot.cur_full and slot.root.expanded:
                self._apply_dirichlet(slot.root, slot.eff_noise)
                slot.noise_applied = True

    def _select_leaf(self, slot: _Slot):
        """从 root 做一次 PUCT 下探直到未展开叶节点或终局（优先使用 C++ FastSpielState 提速 80~450×）。
        若命中缓存/终局则原地完成回传并返回 None；需要 GPU 评估则返回 obs_np。"""
        st = slot.fast_state.clone() if slot.fast_state is not None else slot.state.clone()
        node = slot.root
        path = [node]
        uct_c = self.uct_c

        while True:
            if st.is_terminal():
                ret_jp = float(st.returns()[JP])
                self._backup(path, ret_jp)
                slot.sims_done += 1
                return None

            if st.is_chance_node():
                outs, ps = zip(*st.chance_outcomes())
                idx = int(self.rng.choice(len(outs), p=ps))
                a = int(outs[idx])
                st.apply_action(a)
                child = node.children.get(a)
                if child is None:
                    child = _Node(st.current_player() if not st.is_terminal() else -1,
                                  float(ps[idx]),
                                  is_chance=(not st.is_terminal() and st.is_chance_node()))
                    node.children[a] = child
                node = child
                path.append(node)
                continue

            if not node.expanded:
                player = st.current_player()
                node.player = player
                obs = np.asarray(st.observation_tensor(player), np.float32)
                legal = tuple(st.legal_actions(player))
                ckey = (obs.tobytes(), legal)
                cached = self._cache_get(ckey)
                if cached is not None:
                    sub_logits, val = cached
                    self._expand_node(node, legal, sub_logits,
                                      is_root=(node is slot.root),
                                      noise=(slot.eff_noise if slot.cur_full else None))
                    val_jp = val if player == JP else -val
                    self._backup(path, val_jp)
                    slot.sims_done += 1
                    return None
                # 缓存未命中：挂起等待本轮 GPU 批量评估
                slot.pending_path = path
                slot.pending_state = st
                slot.pending_obs_key = ckey
                slot.pending_legal = legal
                return obs

            # 已展开决策节点：PUCT 选子
            sqrt_n = math.sqrt(max(1, node.n))
            best_a = -1
            best_score = -1e18
            best_child = None
            for a, ch in node.children.items():
                q = (ch.w / ch.n) if ch.n > 0 else 0.0
                sc = q + uct_c * ch.prior * sqrt_n / (ch.n + 1)
                if sc > best_score:
                    best_score = sc
                    best_a = a
                    best_child = ch
            st.apply_action(best_a)
            if not st.is_terminal():
                best_child.player = st.current_player()
                best_child.is_chance = st.is_chance_node()
            node = best_child
            path.append(node)

    def _commit_move(self, slot: _Slot) -> None:
        """完成当前步搜索，采样动作并推进真实对局状态。"""
        st = slot.fast_state if slot.fast_state is not None else slot.state
        player = st.current_player()
        root = slot.root
        obs = np.asarray(st.observation_tensor(player), np.float32)
        actions = list(root.children.keys())
        counts = np.array([root.children[a].n for a in actions], dtype=np.float64)
        total = counts.sum()
        if total <= 0:
            probs = np.ones(len(actions), dtype=np.float64) / len(actions)
            dist = {int(a): float(1.0 / len(actions)) for a in actions}
        else:
            t = 1.0 if slot.decisions < slot.eff_temp_moves else 1e-6
            if t <= 1e-3:
                probs = np.zeros(len(actions), dtype=np.float64)
                probs[int(np.argmax(counts))] = 1.0
            else:
                w = np.power(np.maximum(counts, 1e-12), 1.0 / t)
                probs = w / w.sum()
            dist = {int(a): float(c / total) for a, c in zip(actions, counts)}
        chosen = int(actions[int(self.rng.choice(len(actions), p=probs))])
        if slot.cur_full:
            slot.samples.append((obs, dist, player))
        self.total_sims += slot.sims_done
        self._apply_real(slot, chosen)
        slot.decisions += 1
        slot.sims_done = -1  # 标记需要调用 _prepare_turn 开始下一步

    def _harvest_game(self, slot: _Slot):
        returns = slot.state.returns()
        opp_side_name = None if slot.opp_side is None else ("JP" if slot.opp_side == JP else "MING")
        rec = {
            "initial": slot.initial,
            "history": slot.history,
            "returns": [float(x) for x in returns],
            "opp": slot.opp_label,
            "opp_side": opp_side_name,
        }
        return (slot.samples, float(returns[JP]), slot.decisions, rec)

    def _apply_vloss(self, path: list[_Node], sign: int) -> None:
        """Virtual Loss：同一局在尾段凑批时临时压低已选路径，避免多个叶子重复撞同一节点。"""
        for i in range(1, len(path)):
            node = path[i]
            node.n += sign
            node.w -= sign

    def _launch_gpu(self, eval_obs: list[np.ndarray]):
        """非阻塞提交一批叶节点到 MPS GPU（Metal 异步队列立即返回，不等待计算完成）。"""
        self.infer_calls += len(eval_obs)
        board, glob = obs_batch_to_tensors(eval_obs)
        with torch.inference_mode():
            if self.use_fp16:
                return self.net.forward_embed(
                    board.to(self.device, dtype=torch.float16),
                    glob.to(self.device, dtype=torch.float16),
                )
            return self.net.forward_embed(
                board.to(self.device), glob.to(self.device),
            )

    def _finish_gpu(self, p_emb_gpu, values_gpu, eval_items) -> None:
        """取回已完成批次的 128 维隐向量与价值，在 CPU 做稀疏合法动作投影、展开并回传。"""
        with torch.inference_mode():
            if self.use_fp16:
                p_emb_np = p_emb_gpu.float().cpu().numpy()
                vals_np = values_gpu.float().cpu().numpy()
            else:
                p_emb_np = p_emb_gpu.cpu().numpy()
                vals_np = values_gpu.cpu().numpy()

        p_w, p_b = self.p_w, self.p_b
        for i, (slot, path, obs_key, leg, used_vl) in enumerate(eval_items):
            if used_vl:
                self._apply_vloss(path, -1)
            leg_idx = np.asarray(leg, dtype=np.int64)
            sub_logits = p_w[leg_idx] @ p_emb_np[i] + p_b[leg_idx]
            val = float(vals_np[i])
            self._cache_put(obs_key, (sub_logits, val))
            leaf = path[-1]
            if not leaf.expanded:
                self._expand_node(leaf, leg, sub_logits,
                                  is_root=(leaf is slot.root),
                                  noise=(slot.eff_noise if slot.cur_full else None))
            val_jp = val if leaf.player == JP else -val
            self._backup(path, val_jp)
            slot.sims_done += 1

    def _launch_gpu_arr(self, obs_arr: np.ndarray, n_leaves: int):
        """零拷贝非阻塞提交连续 float32[N, OBS_LEN] 数组到 MPS GPU。"""
        self.infer_calls += n_leaves
        t = torch.from_numpy(obs_arr[:n_leaves])
        board = t[:, :N_BOARD].reshape(n_leaves, *BOARD_SHAPE)
        glob = t[:, N_BOARD:]
        with torch.inference_mode():
            if self.use_fp16:
                return self.net.forward_embed(
                    board.to(self.device, dtype=torch.float16),
                    glob.to(self.device, dtype=torch.float16),
                )
            return self.net.forward_embed(
                board.to(self.device), glob.to(self.device),
            )

    def _generate_games_cpp(self, n_games: int, opp_specs: list[tuple[str, str | None] | None]):
        """C++17 原生批量 MCTS 树 + A/B 双缓冲异步 MPS FP16 流水线（零 Python 节点分配、零 obs.tobytes）。"""
        self.infer_calls = 0
        self.cache_hits = 0
        self.total_sims = 0
        B = min(self.batch_games, n_games)
        pool = _FastMCTSPool(n_slots=B, cache_size=max(65536, self.cache_size),
                             seed=int(self.rng.randint(1 << 30)))
        slots = [_Slot() for _ in range(B)]
        next_idx = 0

        def _spawn_game(slot_idx: int) -> None:
            nonlocal next_idx
            spec = opp_specs[next_idx] if next_idx < len(opp_specs) else None
            next_idx += 1
            self._init_slot(slots[slot_idx], spec)
            pool.reset_slot(slot_idx)

        for i in range(B):
            _spawn_game(i)

        def _apply_real_cpp(slot_idx: int, a: int) -> None:
            sl = slots[slot_idx]
            sl.history.append(a)
            sl.state.apply_action(a)
            sl.fast_state.apply_action(a)
            pool.advance_root(slot_idx, a)

        def _advance_non_ai_cpp(slot_idx: int) -> bool:
            sl = slots[slot_idx]
            st = sl.state
            while not st.is_terminal():
                if st.is_chance_node():
                    outs, ps = zip(*st.chance_outcomes())
                    a = int(self.rng.choice(outs, p=ps))
                    _apply_real_cpp(slot_idx, a)
                    continue
                p = st.current_player()
                if p == sl.opp_side:
                    a = int(sl.opp_bot.step(st))
                    _apply_real_cpp(slot_idx, a)
                    continue
                return False
            return True

        def _prepare_turn_cpp(slot_idx: int) -> None:
            sl = slots[slot_idx]
            if self.fast_sims > 0 and self.fast_prob > 0.0 and self.rng.rand() < self.fast_prob:
                sl.cur_sims = self.fast_sims
                sl.cur_full = False
            else:
                sl.cur_sims = self.sims
                sl.cur_full = True
            eps = sl.eff_noise[0] if (sl.eff_noise and sl.cur_full) else 0.0
            alpha = sl.eff_noise[1] if sl.eff_noise else 0.2
            pool.init_slot(slot_idx, sl.fast_state, sl.cur_sims, sl.cur_full,
                           self.uct_c, eps, alpha)
            sl.sims_done = 0

        def _commit_move_cpp(slot_idx: int) -> None:
            sl = slots[slot_idx]
            fst = sl.fast_state
            player = fst.current_player()
            acts, counts = pool.get_root_policy(slot_idx)
            n_act = len(acts)
            if n_act == 0:
                acts = np.asarray(fst.legal_actions(player), dtype=np.int32)
                counts = np.ones(len(acts), dtype=np.int32)
                n_act = len(acts)
            counts_f = counts.astype(np.float64)
            total = counts_f.sum()
            if total <= 0:
                probs = np.ones(n_act, dtype=np.float64) / n_act
                dist = {int(a): float(1.0 / n_act) for a in acts}
            else:
                t = 1.0 if sl.decisions < sl.eff_temp_moves else 1e-6
                if t <= 1e-3:
                    probs = np.zeros(n_act, dtype=np.float64)
                    probs[int(np.argmax(counts_f))] = 1.0
                else:
                    w = np.power(np.maximum(counts_f, 1e-12), 1.0 / t)
                    probs = w / w.sum()
                dist = {int(a): float(c / total) for a, c in zip(acts, counts_f)}
            chosen = int(acts[int(self.rng.choice(n_act, p=probs))])
            if sl.cur_full:
                obs = fst.observation_tensor(player)
                sl.samples.append((obs, dist, player))
            _apply_real_cpp(slot_idx, chosen)
            sl.decisions += 1
            sl.sims_done = -1

        # A/B 双缓冲：两组完全独立的预分配 C 缓冲区，GPU 算 A 组时 CPU 零拷贝收集 B 组
        if self.device.type == "mps" and B >= 8:
            mid = B // 2
            groups = [list(range(0, mid)), list(range(mid, B))]
            target_batch = mid
        else:
            groups = [list(range(B))]
            target_batch = B

        max_l = max(64, target_batch * 4)
        max_leg = max(65536, max_l * 256)
        bufs = []
        for _ in range(len(groups)):
            bufs.append((
                np.empty((max_l, _OBS_LEN), dtype=np.float32),
                np.empty(max_leg, dtype=np.int32),
                np.empty(max_l + 1, dtype=np.int32),
                np.empty(max_l, dtype=np.int32),
            ))

        p_w, p_b = self.p_w, self.p_b

        def _finish_cpp(g_idx, p_emb_gpu, values_gpu, n_leaves):
            _, leg_acts, leg_offs, tokens = bufs[g_idx]
            with torch.inference_mode():
                if self.use_fp16:
                    p_emb_np = p_emb_gpu.float().cpu().numpy()
                    vals_np = values_gpu.float().cpu().numpy()
                else:
                    p_emb_np = p_emb_gpu.cpu().numpy()
                    vals_np = values_gpu.cpu().numpy()
            offs = leg_offs[:n_leaves + 1]
            total_leg = int(offs[n_leaves])
            if total_leg > 0:
                acts_slice = leg_acts[:total_leg]
                counts_per_leaf = np.diff(offs)
                leaf_idx = np.repeat(np.arange(n_leaves, dtype=np.int32), counts_per_leaf)
                # 向量化稀疏合法动作投影（零 Python 循环！）
                sub_logits = np.einsum("ij,ij->i", p_w[acts_slice], p_emb_np[leaf_idx], optimize=False) + p_b[acts_slice]
            else:
                sub_logits = np.empty(0, dtype=np.float32)
            pool.apply_evals(tokens[:n_leaves], n_leaves, sub_logits, offs, vals_np)

        finished = []
        in_flight = None  # (g_idx, p_emb_gpu, values_gpu, n_leaves)

        try:
            while len(finished) < n_games and (any(groups) or in_flight is not None):
                progressed = False
                for g_idx, g_ids in enumerate(groups):
                    if not g_ids:
                        continue
                    progressed = True
                    # 防止复写仍在 GPU 上执行的同组缓冲区
                    if in_flight is not None and in_flight[0] == g_idx:
                        _finish_cpp(*in_flight)
                        in_flight = None

                    # 推进就绪或未初始化的槽位
                    active_ids = []
                    for sid in list(g_ids):
                        sl = slots[sid]
                        while True:
                            if sl.sims_done < 0:
                                if _advance_non_ai_cpp(sid):
                                    finished.append(self._harvest_game(sl))
                                    if next_idx < n_games:
                                        _spawn_game(sid)
                                        continue
                                    else:
                                        g_ids.remove(sid)
                                        break
                                _prepare_turn_cpp(sid)
                            if pool.is_ready(sid):
                                _commit_move_cpp(sid)
                                continue
                            active_ids.append(sid)
                            break

                    n_leaves = 0
                    if active_ids:
                        k_per = max(1, min(4, target_batch // max(1, len(active_ids))))
                        obs_b, leg_b, off_b, tok_b = bufs[g_idx]
                        n_leaves = pool.collect_leaves(
                            active_ids, len(active_ids), k_per,
                            obs_b, leg_b, off_b, tok_b,
                        )

                    if in_flight is not None:
                        _finish_cpp(*in_flight)
                        in_flight = None

                    if n_leaves > 0:
                        p_emb_gpu, values_gpu = self._launch_gpu_arr(bufs[g_idx][0], n_leaves)
                        in_flight = (g_idx, p_emb_gpu, values_gpu, n_leaves)

                if not progressed and in_flight is not None:
                    _finish_cpp(*in_flight)
                    in_flight = None

            if in_flight is not None:
                _finish_cpp(*in_flight)

            st_stats = pool.stats()
            self.total_sims = st_stats["total_sims"]
            self.cache_hits = st_stats["cache_hits"]
        finally:
            pool.close()

        return finished, self.infer_calls, self.cache_hits

    def generate_games(self, n_games: int, opp_specs: list[tuple[str, str | None] | None]):
        """流式生成 n_games 局完整对局：优先使用 C++17 原生批量 MCTS 树 + A/B 双缓冲 MPS。"""
        if _FastMCTSPool is not None and _FastSpielState is not None:
            return self._generate_games_cpp(n_games, opp_specs)
        self.infer_calls = 0
        self.cache_hits = 0
        self.total_sims = 0
        next_idx = 0
        B = min(self.batch_games, n_games)
        slots = [_Slot() for _ in range(B)]
        for s in slots:
            spec = opp_specs[next_idx] if next_idx < len(opp_specs) else None
            next_idx += 1
            self._init_slot(s, spec)

        # MPS 设备且并发局数 >= 8 时启用 A/B 双缓冲异步流水线
        if self.device.type == "mps" and B >= 8:
            mid = B // 2
            groups = [slots[:mid], slots[mid:]]
            target_batch = mid
        else:
            groups = [slots]
            target_batch = B

        finished = []
        in_flight = None  # (p_emb_gpu, values_gpu, eval_items)

        while len(finished) < n_games and (any(groups) or in_flight is not None):
            progressed = False
            for g_slots in groups:
                if not g_slots:
                    continue
                progressed = True
                eval_obs = []
                eval_items = []
                k_per_slot = max(1, min(4, target_batch // max(1, len(g_slots))))

                # 1. 趁 GPU 在后台异步计算另一组 in_flight 时，CPU 并行收集本组叶节点！
                for slot in list(g_slots):
                    picked_for_slot = 0
                    while picked_for_slot < k_per_slot:
                        if slot.sims_done < 0:
                            if self._advance_non_ai(slot):
                                finished.append(self._harvest_game(slot))
                                if next_idx < n_games:
                                    spec = opp_specs[next_idx] if next_idx < len(opp_specs) else None
                                    next_idx += 1
                                    self._init_slot(slot, spec)
                                    continue
                                else:
                                    g_slots.remove(slot)
                                    break
                            self._prepare_turn(slot)
                        if slot.sims_done + picked_for_slot >= slot.cur_sims:
                            if picked_for_slot == 0:
                                self._commit_move(slot)
                                continue
                            break
                        if picked_for_slot > 0 and not slot.root.expanded:
                            break
                        obs = self._select_leaf(slot)
                        if obs is not None:
                            path = slot.pending_path
                            used_vl = k_per_slot > 1
                            if used_vl:
                                self._apply_vloss(path, +1)
                            eval_obs.append(obs)
                            eval_items.append((slot, path, slot.pending_obs_key, slot.pending_legal, used_vl))
                            slot.pending_path = None
                            slot.pending_state = None
                            picked_for_slot += 1

                # 2. 回收上一组已完成（或接近完成）的 GPU 结果并展开回传
                if in_flight is not None:
                    self._finish_gpu(*in_flight)
                    in_flight = None

                # 3. 立刻非阻塞提交本组到 MPS GPU，进入下一组乒乓重叠！
                if eval_obs:
                    p_emb_gpu, values_gpu = self._launch_gpu(eval_obs)
                    in_flight = (p_emb_gpu, values_gpu, eval_items)

            if not progressed and in_flight is not None:
                self._finish_gpu(*in_flight)
                in_flight = None

        if in_flight is not None:
            self._finish_gpu(*in_flight)

        return finished, self.infer_calls, self.cache_hits


class FastAZBot:
    """联赛/实战专用高速单局 AlphaZero Bot：
    C++17 FastMCTSPool + 单局 Virtual Loss (batch=8) + 稀疏合法动作策略头 + 跨步 C++ 状态缓存。
    仍在单核 CPU 运行（不抢训练 MPS GPU），实测比 OpenSpiel Python MCTSBot 快 2.7×~3.0×。
    """

    def __init__(self, player_id: int, net, seed: int = 42, sims: int = 48,
                 uct_c: float = 1.5, vl_batch: int = 8):
        self._player_id = int(player_id)
        self.net = net
        self.sims = int(sims)
        self.uct_c = float(uct_c)
        self.vl_batch = max(1, min(int(vl_batch), max(1, sims // 4)))
        self.p_w = net.policy[3].weight.detach().float().cpu().numpy()
        self.p_b = net.policy[3].bias.detach().float().cpu().numpy()
        self._pool = _FastMCTSPool(n_slots=1, cache_size=16384, seed=int(seed))
        self._slot_arr = np.array([0], dtype=np.int32)
        max_l = max(16, self.vl_batch * 2)
        self._obs_b = np.empty((max_l, _OBS_LEN), dtype=np.float32)
        self._leg_b = np.empty(max_l * 256, dtype=np.int32)
        self._off_b = np.empty(max_l + 1, dtype=np.int32)
        self._tok_b = np.empty(max_l, dtype=np.int32)

    def player_id(self) -> int:
        return self._player_id

    def restart_at(self, state) -> None:
        self._pool.reset_slot(0)

    def step(self, state) -> int:
        fst = (state if isinstance(state, _FastSpielState)
               else _FastSpielState.from_python_engine(state.engine))
        self._pool.reset_slot(0)
        self._pool.init_slot(0, fst, self.sims, False, self.uct_c, 0.0, 0.2)
        p_w, p_b = self.p_w, self.p_b
        with torch.inference_mode():
            while not self._pool.is_ready(0):
                n = self._pool.collect_leaves(
                    self._slot_arr, 1, self.vl_batch,
                    self._obs_b, self._leg_b, self._off_b, self._tok_b,
                )
                if n <= 0:
                    break
                t = torch.from_numpy(self._obs_b[:n])
                p_emb, vals = self.net.forward_embed(
                    t[:, :N_BOARD].reshape(n, *BOARD_SHAPE), t[:, N_BOARD:]
                )
                p_emb_np = p_emb.numpy()
                vals_np = vals.numpy()
                offs = self._off_b[:n + 1]
                tot_leg = int(offs[n])
                if tot_leg > 0:
                    acts_sl = self._leg_b[:tot_leg]
                    lidx = np.repeat(np.arange(n, dtype=np.int32), np.diff(offs))
                    sub_logits = np.einsum("ij,ij->i", p_w[acts_sl], p_emb_np[lidx], optimize=False) + p_b[acts_sl]
                else:
                    sub_logits = np.empty(0, dtype=np.float32)
                self._pool.apply_evals(self._tok_b[:n], n, sub_logits, offs, vals_np)
        acts, counts = self._pool.get_root_policy(0)
        if len(acts) == 0:
            legal = fst.legal_actions(fst.current_player())
            return int(legal[0])
        return int(acts[int(np.argmax(counts))])

    def __del__(self):
        if getattr(self, "_pool", None) is not None:
            self._pool.close()
            self._pool = None
