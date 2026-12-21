"""碧蹄馆 AlphaZero 式训练器（OpenSpiel MCTSBot + PyTorch Hex-ResNet）。

- 自博弈：官方 mcts.MCTSBot（PUCT、Dirichlet 根噪声、dont_return_chance_node），
  评估器为 LRU 缓存的网络推理；温度前期探索、后期贪心。
- 训练目标：根访问分布交叉熵（仅合法动作）+ 终局 ±1 价值 MSE（按视角）。
- 评估：MCTS Bot vs 随机/启发式基线（官方 evaluate_bots，双方执子），
  另附裸网络快评。
- 断点续训：checkpoint.pt 含网络/优化器/迭代数/回放缓冲/随机状态/统计。

用法示例（项目根目录）：
  .venv/bin/python rl/az_train.py --smoke            # 冒烟：2局+20步训练+快评
  .venv/bin/python rl/az_train.py --iters 300 --games-per-iter 4 --sims 64
  .venv/bin/python rl/az_train.py --resume runs_az/.../checkpoint.pt --iters 600
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

import pyspiel  # noqa: E402
from open_spiel.python.algorithms import mcts  # noqa: E402
from open_spiel.python.utils import lru_cache  # noqa: E402

from rl.az_batched import BatchedMCTSRunner, FastAZBot  # noqa: E402
from rl.bjg_env import N_ACTIONS  # noqa: E402
try:
    from bjg_fast import FastSpielState as _FastSpielState
except Exception:
    _FastSpielState = None
from rl.bjg_net import BjgNet, count_params, obs_batch_to_tensors  # noqa: E402
from rl.bjg_spiel import (load_game, BjgRandomBot, BjgHeuristicBot,  # noqa: E402
                          OBS_SHAPE)
from rl.common import (  # noqa: E402
    atomic_json_save, atomic_torch_save, cpu_state_dict,
    fetch_league_state, load_bot_factory, pick_device, scan_bot_plugins,
)

N_OBS = OBS_SHAPE[0]
_OBS_BYTES = N_OBS * 4

JP, MING = 0, 1


# ---------------------------------------------------------------- 评估器
class NetworkEvaluator(mcts.Evaluator):
    """官方 MCTS 评估器契约：evaluate → np.ndarray(num_players,)，prior → 合法动作列表。

    H3：缓存键只用 obs 字节；值存全量 logits + value，prior 时按当前
    legal_actions 过滤再 softmax —— 同一 obs 若对应不同合法集（如 combat
    子相位守方不在 obs 中）也不会互相污染。
    """

    def __init__(self, game, net, cache_size=20000, remote_conn=None):
        self._game = game
        self._net = net
        self._remote_conn = remote_conn
        self._cache = lru_cache.LRUCache(cache_size)
        self.infer_calls = 0
        self.cache_hits = 0

    def _key(self, state):
        player = state.current_player()
        obs = np.asarray(state.observation_tensor(player), np.float32)
        return obs.tobytes()

    def _infer(self, key):
        self.infer_calls += 1
        obs = np.frombuffer(key, np.float32).copy()
        board, glob = obs_batch_to_tensors([obs])
        with torch.inference_mode():
            logits, value = self._net(board, glob)
        return logits[0].numpy().copy(), float(value[0])

    def _infer_remote(self, obs_bytes, legal_tuple):
        self.infer_calls += 1
        self._remote_conn.send((obs_bytes, np.asarray(legal_tuple, dtype=np.int64)))
        return self._remote_conn.recv()

    def _get(self, state):
        if self._remote_conn is not None:
            player = state.current_player()
            obs_bytes = np.asarray(state.observation_tensor(player), np.float32).tobytes()
            legal_tuple = tuple(state.legal_actions(player))
            ckey = (obs_bytes, legal_tuple)
            out = self._cache.make(ckey, lambda: self._infer_remote(obs_bytes, legal_tuple))
            self.cache_hits = self._cache.info().hits
            return out, legal_tuple
        key = self._key(state)
        out = self._cache.make(key, lambda: self._infer(key))
        self.cache_hits = self._cache.info().hits
        return out, None

    def evaluate(self, state):
        assert not state.is_terminal()
        assert not state.is_chance_node()
        (_, value), _ = self._get(state)
        return (np.array([value, -value]) if state.current_player() == JP
                else np.array([-value, value]))

    def prior(self, state):
        if state.is_chance_node():
            return state.chance_outcomes()
        (logits, _), cached_legal = self._get(state)
        if cached_legal is not None:
            legal = cached_legal
            sub = logits
        else:
            legal = state.legal_actions(state.current_player())
            sub = logits[np.asarray(legal, dtype=np.int64)]
        e = np.exp(sub - sub.max())
        probs = e / e.sum()
        return [(int(a), float(p)) for a, p in zip(legal, probs)]


# ---------------------------------------------------------------- 对局机器人
class AZBot(pyspiel.Bot):
    """自博弈/评估用：网络驱动 MCTS，支持温度采样与访问分布提取。"""

    def __init__(self, game, player_id, net, rng, sims=64, uct_c=1.5,
                 dirichlet=None, temperature=1.0, remote_conn=None):
        pyspiel.Bot.__init__(self)
        self._player_id = player_id
        self._rng = rng
        self._temperature = temperature
        self._evaluator = NetworkEvaluator(game, net, remote_conn=remote_conn)
        self._bot = mcts.MCTSBot(
            game, uct_c, sims, self._evaluator,
            solve=False,
            random_state=rng,
            child_selection_fn=mcts.SearchNode.puct_value,
            dirichlet_noise=dirichlet,
            dont_return_chance_node=True)

    def player_id(self):
        return self._player_id

    def restart_at(self, state):
        pass

    def set_temperature(self, t):
        self._temperature = t

    def search(self, state):
        """返回 (根访问分布 dict, 采样动作)。在决策节点自动切换 C++ FastSpielState 提速 3×+。"""
        search_state = state
        if _FastSpielState is not None and hasattr(state, "engine") and not state.is_chance_node():
            search_state = _FastSpielState.from_python_engine(state.engine)
        root = self._bot.mcts_search(search_state)
        counts = np.array([c.explore_count for c in root.children], np.float64)
        actions = [c.action for c in root.children]
        t = self._temperature
        if t <= 1e-3:
            probs = np.zeros_like(counts)
            probs[int(np.argmax(counts))] = 1.0
        else:
            w = np.power(np.maximum(counts, 1e-12), 1.0 / t)
            probs = w / w.sum()
        a = int(self._rng.choice(len(actions), p=probs))
        total = counts.sum()
        dist = {int(act): float(c / total) for act, c in zip(actions, counts)}
        return dist, actions[a]

    def step(self, state):
        return self.search(state)[1]


class GreedyNetBot(pyspiel.Bot):
    """裸网络贪心（无搜索），用于廉价快评。"""

    def __init__(self, player_id, net, remote_conn=None):
        pyspiel.Bot.__init__(self)
        self._player_id = player_id
        self._net = net
        self._remote_conn = remote_conn

    def player_id(self):
        return self._player_id

    def restart_at(self, state):
        pass

    def step(self, state):
        legal = state.legal_actions(self._player_id)
        obs = np.asarray(state.observation_tensor(self._player_id), np.float32)
        if self._remote_conn is not None:
            self._remote_conn.send((obs.tobytes(), np.asarray(legal, dtype=np.int64)))
            sub_logits, _ = self._remote_conn.recv()
            return int(legal[int(np.argmax(sub_logits))])
        prior, _ = self._net.infer(obs, legal)
        return max(legal, key=lambda a: prior[a])


# ---------------------------------------------------------------- 回放缓冲
class ReplayBuffer:
    def __init__(self, capacity=150000):
        self.capacity = capacity
        self.obs: deque = deque()
        self.acts: deque = deque()
        self.probs: deque = deque()
        self.vals: deque = deque()

    def __len__(self):
        return len(self.obs)

    def add_game(self, samples, result_jp):
        """samples: [(obs, dist_dict, pov_player)]；result_jp ∈ {+1,-1}（无平局）。"""
        for obs, dist, pov in samples:
            z = result_jp if pov == JP else -result_jp
            acts = np.fromiter(dist.keys(), np.int32, len(dist))
            probs = np.fromiter(dist.values(), np.float32, len(dist))
            if len(self.obs) >= self.capacity:
                self.obs.popleft(); self.acts.popleft()
                self.probs.popleft(); self.vals.popleft()
            self.obs.append(np.asarray(obs, np.float32))
            self.acts.append(acts); self.probs.append(probs)
            self.vals.append(np.float32(z))

    def sample(self, batch, rng):
        idx = rng.randint(0, len(self.obs), size=batch)
        obs = np.stack([self.obs[i] for i in idx])
        max_k = max(1, max(len(self.acts[i]) for i in idx))
        act_ids = np.zeros((batch, max_k), np.int64)
        target_p = np.zeros((batch, max_k), np.float32)
        pad_mask = np.zeros((batch, max_k), dtype=np.bool_)
        vals = np.zeros(batch, np.float32)
        for b, i in enumerate(idx):
            acts_i = self.acts[i]
            k = len(acts_i)
            act_ids[b, :k] = acts_i
            target_p[b, :k] = self.probs[i]
            pad_mask[b, :k] = True
            vals[b] = self.vals[i]
        board, glob = obs_batch_to_tensors(list(obs))
        return (board, glob, torch.from_numpy(act_ids),
                torch.from_numpy(target_p), torch.from_numpy(pad_mask),
                torch.from_numpy(vals))

    def trim_to(self, n):
        """只保留最近 n 条样本（淘汰早期低质量对局）。"""
        while len(self.obs) > n:
            self.obs.popleft(); self.acts.popleft()
            self.probs.popleft(); self.vals.popleft()

    def state_dict(self):
        return {"obs": list(self.obs), "acts": list(self.acts),
                "probs": list(self.probs), "vals": list(self.vals)}

    def load_state_dict(self, d):
        self.obs = deque(d["obs"]); self.acts = deque(d["acts"])
        self.probs = deque(d["probs"]); self.vals = deque(d["vals"])


def _refresh_pfsp_pool(out_dir: Path, league_url: str, opp_prob: float):
    """从 rl/bots/ 与联赛实时 Elo 构建 PFSP 梯度陪练池。
    返回 (candidates, probs, ai_elo)，candidates 元素为 (name, bot_file_or_None, elo)。"""
    import re

    # 1. 拉取联赛实时 Elo 与单边耗时（失败则回退到默认 1000）
    elo_map = {"StrongHeuristic": 1000.0}
    side_s_map = {"StrongHeuristic": 0.05}
    ai_elo = 1000.0
    st = fetch_league_state(league_url, timeout=3.0)
    if st is not None:
        latest_it = -1
        for s in st.get("standings", []):
            elo_map[s["name"]] = float(s["elo"])
            if s.get("avg_side_s") is not None:
                side_s_map[s["name"]] = float(s["avg_side_s"])
            m = re.match(r"iter_(\d+)$", s["name"])
            if m and s.get("games", 0) >= 6:
                it = int(m.group(1))
                if it > latest_it:
                    latest_it = it
                    ai_elo = float(s["elo"])

    # 2. 扫描 StrongHeuristic + rl/bots/*.py（共用 rl.common.scan_bot_plugins）
    candidates = [("StrongHeuristic", None, elo_map.get("StrongHeuristic", 1000.0))]
    for info in scan_bot_plugins():
        bname = info["name"]
        candidates.append((bname, str(info["path"]), elo_map.get(bname, ai_elo + 150.0)))

    # 3. PFSP 甜区权重 + 速度偏好：同等 Elo 优先抽高速强 Bot，避免 3s+ 慢 Bot 阻塞同批 GPU 队列
    target_diff = -40.0
    sigma = 140.0
    weights = []
    for name, _, elo in candidates:
        diff = elo - ai_elo
        w = 0.005 + math.exp(-((diff - target_diff) ** 2) / (2.0 * sigma * sigma))
        side_s = side_s_map.get(name, 1.5)
        w *= 1.0 / max(1.0, side_s)
        weights.append(w)
    total_w = sum(weights)
    probs = [w / total_w for w in weights]

    # 持久化供外部查看/看板展示
    try:
        atomic_json_save({
            "ts": round(time.time(), 1),
            "opp_prob": opp_prob,
            "ai_elo": round(ai_elo, 1),
            "pool": [
                {"name": name, "elo": round(elo, 1), "prob": round(p, 4)}
                for (name, _, elo), p in sorted(
                    zip(candidates, probs), key=lambda x: -x[1]
                )
            ],
        }, out_dir / "pfsp_state.json")
    except Exception:
        pass

    return candidates, probs, ai_elo


# ---------------------------------------------------------------- 自博弈 / 训练 / 评估
def self_play(game, net, rng, sims, temp_moves, uct_c, noise, opp_prob=0.0,
              records=None, opp_spec=None, remote_conn=None):
    opp_side, opp_bot, opp_label = None, None, "self"
    if opp_spec is not None:
        opp_name, opp_bot_file = opp_spec
        opp_side = int(rng.randint(2))
        opp_label = opp_name
        seed = int(rng.randint(1 << 30))
        if opp_bot_file is None:
            opp_bot = BjgHeuristicBot(opp_side, seed=seed)
        else:
            factory = load_bot_factory(opp_bot_file)
            opp_bot = factory(opp_side, seed)
    elif opp_prob > 0.0 and rng.rand() < opp_prob:
        opp_side = int(rng.randint(2))
        opp_label = "StrongHeuristic"
        opp_bot = BjgHeuristicBot(opp_side, seed=int(rng.randint(1 << 30)))
    # 陪练局适度收紧探索噪声与温度步数（Bot 本身已提供充分局面对抗多样性），避免开局自爆送分
    eff_noise = (min(noise[0], 0.15), noise[1]) if (opp_side is not None and noise is not None) else noise
    eff_temp_moves = min(temp_moves, 14) if opp_side is not None else temp_moves
    bot = AZBot(game, JP, net, rng, sims=sims, uct_c=uct_c,
                dirichlet=eff_noise, temperature=1.0, remote_conn=remote_conn)
    state = game.new_initial_state()
    initial = state.engine.serialize()
    history = []
    samples = []
    decisions = 0
    while not state.is_terminal():
        if state.is_chance_node():
            outcomes, probs = zip(*state.chance_outcomes())
            a = int(rng.choice(outcomes, p=probs))
            history.append(a)
            state.apply_action(a)
            continue
        player = state.current_player()
        if player == opp_side:
            a = opp_bot.step(state)
            history.append(int(a))
            state.apply_action(a)
            continue
        bot._player_id = player
        bot.set_temperature(1.0 if decisions < eff_temp_moves else 1e-6)
        obs = np.asarray(state.observation_tensor(player), np.float32)
        dist, action = bot.search(state)
        samples.append((obs, dist, player))
        history.append(int(action))
        state.apply_action(action)
        decisions += 1
    returns = state.returns()
    if records is not None:
        opp_side_name = None if opp_side is None else ("JP" if opp_side == JP else "MING")
        records.append({"initial": initial, "history": history,
                        "returns": [float(x) for x in returns],
                        "opp": opp_label,
                        "opp_side": opp_side_name})
    return samples, float(returns[JP]), decisions, bot._evaluator


def train_steps(net, opt, buffer, rng, n_steps, batch, device):
    net.train()
    prev_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(True)
    stats = {"loss": 0.0, "ploss": 0.0, "vloss": 0.0}
    p_head = net.policy[3]
    for _ in range(n_steps):
        board, glob, act_ids, target_p, pad_mask, vals = buffer.sample(batch, rng)
        board, glob = board.to(device), glob.to(device)
        act_ids = act_ids.to(device)
        target_p, pad_mask, vals = (target_p.to(device), pad_mask.to(device),
                                    vals.to(device))
        # 稀疏合法动作 Masked log_softmax：仅在当前合法动作 [B, max_k] 上算策略投影与梯度，
        # 数学上与全量 20,879 维 masked_fill 完全等价，显存带宽降 135×、策略头算力降 300×！
        p_emb, value = net.forward_embed(board, glob)
        w_sel = F.embedding(act_ids, p_head.weight)                 # [B, max_k, 128]
        b_sel = p_head.bias[act_ids]                                # [B, max_k]
        logits_sel = (w_sel * p_emb.unsqueeze(1)).sum(dim=-1) + b_sel
        masked_logits = logits_sel.masked_fill(~pad_mask, -1e9)
        logp = F.log_softmax(masked_logits, dim=-1)
        valid = target_p.sum(dim=-1) > 0
        ploss = -(target_p[valid] * logp[valid]).sum(dim=-1).mean()
        vloss = F.mse_loss(value, vals)
        loss = ploss + vloss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        stats["loss"] += loss.item(); stats["ploss"] += ploss.item()
        stats["vloss"] += vloss.item()
    net.eval()
    torch.set_grad_enabled(prev_grad)
    return {k: v / n_steps for k, v in stats.items()}


def _eval_one(game, net, seed, sims, opponent, model_side, greedy, uct_c, remote_conn=None):
    """单局评估（可在工作进程执行）。返回 (win, detail, record)。"""
    rng = np.random.RandomState(seed)
    opp_side = MING - model_side
    if greedy:
        model_bot = GreedyNetBot(model_side, net, remote_conn=remote_conn)
    elif remote_conn is None:
        model_bot = FastAZBot(model_side, net, seed=int(rng.randint(1 << 30)),
                              sims=sims, uct_c=uct_c, vl_batch=8)
    else:
        model_bot = AZBot(game, model_side, net, rng, sims=sims,
                          uct_c=uct_c, dirichlet=None, temperature=1e-6,
                          remote_conn=remote_conn)
    if opponent == "random":
        opp_bot = BjgRandomBot(opp_side, rng=np.random.RandomState(
            rng.randint(1 << 30)))
    else:
        opp_bot = BjgHeuristicBot(opp_side, seed=int(rng.randint(1 << 30)))
    bots = [None, None]
    bots[model_side] = model_bot
    bots[opp_side] = opp_bot
    state = game.new_initial_state()
    initial = state.engine.serialize()
    history = []
    while not state.is_terminal():
        if state.is_chance_node():
            outs, ps = zip(*state.chance_outcomes())
            a = int(rng.choice(outs, p=ps))
        else:
            a = int(bots[state.current_player()].step(state))
        history.append(a)
        state.apply_action(a)
    ret = np.asarray(state.returns())
    record = {"initial": initial, "history": history,
              "returns": [float(x) for x in ret],
              "opp": opponent, "greedy": bool(greedy),
              "model_side": "JP" if model_side == JP else "MING"}
    won = bool(ret[model_side] > 0)
    detail = {"side": record["model_side"], "win": won}
    return won, detail, record


def eval_matches(game, net, rng, sims, n_games, opponent, uct_c=1.5,
                 greedy=False, records=None):
    """n_games 局，双方各执子一半（串行版）。返回 (胜, 负, 明细)。"""
    wins = 0
    details = []
    for g in range(n_games):
        model_side = JP if g % 2 == 0 else MING
        won, detail, record = _eval_one(
            game, net, int(rng.randint(1 << 30)), sims, opponent,
            model_side, greedy, uct_c)
        wins += int(won)
        details.append(detail)
        if records is not None:
            records.append(record)
    return wins, n_games - wins, details


# ---------------------------------------------------------------- 集中式 MPS 批量推理服务
def _mps_server_proc(worker_conns, ctrl_conn, ch, blocks):
    """独立 MPS GPU 推理服务进程：聚合多 CPU worker 的叶节点评估为 batch=8~16 一次打进 GPU。"""
    import multiprocessing.connection as mpc
    torch.set_grad_enabled(False)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = BjgNet(ch=ch, n_blocks=blocks).to(device).eval()
    max_batch = min(16, max(1, len(worker_conns)))
    watch = [ctrl_conn] + list(worker_conns)

    while True:
        ready = mpc.wait(watch, timeout=0.05)
        if not ready:
            continue
        if ctrl_conn in ready:
            msg = ctrl_conn.recv()
            if msg == "STOP":
                break
            if isinstance(msg, tuple) and msg[0] == "RELOAD":
                ck = torch.load(msg[1], map_location="cpu", weights_only=False)
                net.load_state_dict(ck["net"])
                net.to(device).eval()
                ctrl_conn.send("OK")
            ready = [c for c in ready if c is not ctrl_conn]
            if not ready:
                continue

        # 收集当前所有就绪 worker 请求
        batch_conns = []
        obs_list = []
        legal_list = []
        for c in ready:
            obs_b, leg = c.recv()
            batch_conns.append(c)
            obs_list.append(np.frombuffer(obs_b, np.float32).copy())
            legal_list.append(leg)
            if len(batch_conns) >= max_batch:
                break

        # 3.5ms 合并窗口：每个 worker 步间 Python 耗时约 4ms，3.5ms 足以凑齐 batch=12~16 打满 M4 GPU
        if len(batch_conns) < max_batch:
            deadline = time.perf_counter() + 0.0035
            seen = set(batch_conns)
            while len(batch_conns) < max_batch and time.perf_counter() < deadline:
                rem = [c for c in worker_conns if c not in seen]
                if not rem:
                    break
                left = max(0.0001, deadline - time.perf_counter())
                more = mpc.wait(rem, timeout=min(0.001, left))
                if not more:
                    break
                for c in more:
                    obs_b, leg = c.recv()
                    batch_conns.append(c)
                    seen.add(c)
                    obs_list.append(np.frombuffer(obs_b, np.float32).copy())
                    legal_list.append(leg)
                    if len(batch_conns) >= max_batch:
                        break

        board, glob = obs_batch_to_tensors(obs_list)
        with torch.inference_mode():
            logits, values = net(board.to(device), glob.to(device))
            logits_np = logits.cpu().numpy()
            vals_np = values.cpu().numpy()

        for i, c in enumerate(batch_conns):
            leg = legal_list[i]
            c.send((logits_np[i, leg].copy(), float(vals_np[i])))


def _mps_worker_proc(job_q, res_q, infer_conn):
    """轻量纯 CPU 自博弈/评估 worker：零本地卷积开销，叶节点全部通过 Pipe 发给 MPS GPU 批推理。"""
    try:
        os.nice(5)  # 留出前台交互响应余量给 macOS 正常使用
    except Exception:
        pass
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    game = load_game()
    while True:
        item = job_q.get()
        if item is None:
            break
        kind, idx, payload = item
        if kind == "sp":
            seed, sims, temp_moves, uct_c, noise, opp_prob, _ver, opp_spec = payload
            rng = np.random.RandomState(seed)
            records = []
            samples, result_jp, decisions, ev = self_play(
                game, None, rng, sims, temp_moves, uct_c, noise,
                opp_prob=opp_prob, records=records, opp_spec=opp_spec,
                remote_conn=infer_conn)
            res_q.put(("sp", idx, (samples, result_jp, decisions, records[0],
                                   ev.infer_calls, ev.cache_hits)))
        elif kind == "eval":
            seed, sims, opponent, model_side, greedy, uct_c, _ver = payload
            out = _eval_one(game, None, seed, sims, opponent, model_side,
                            greedy, uct_c, remote_conn=infer_conn)
            res_q.put(("eval", idx, out))


class MPSWorkerPool:
    def __init__(self, n_workers, ch, blocks):
        ctx = mp.get_context("spawn")
        self.n_workers = n_workers
        self.job_q = ctx.Queue()
        self.res_q = ctx.Queue()
        self._sp_buf = deque()
        self._inflight_sp = 0
        srv_conns, cli_conns = [], []
        for _ in range(n_workers):
            sc, cc = ctx.Pipe(duplex=True)
            srv_conns.append(sc)
            cli_conns.append(cc)
        self.ctrl_parent, ctrl_child = ctx.Pipe(duplex=True)
        self.server = ctx.Process(
            target=_mps_server_proc,
            args=(srv_conns, ctrl_child, ch, blocks),
            daemon=True,
        )
        self.server.start()
        self.workers = []
        for cc in cli_conns:
            p = ctx.Process(
                target=_mps_worker_proc,
                args=(self.job_q, self.res_q, cc),
                daemon=True,
            )
            p.start()
            self.workers.append(p)

    def reload_weights(self, weight_path):
        self.ctrl_parent.send(("RELOAD", str(weight_path)))
        self.ctrl_parent.recv()

    def fill_sp(self, make_one_arg):
        """保持所有 worker 100% 持续流式运转，彻底消除长尾空等。"""
        while self._inflight_sp < self.n_workers:
            self.job_q.put(("sp", 0, make_one_arg()))
            self._inflight_sp += 1

    def collect_sp(self, n, make_one_arg):
        self.fill_sp(make_one_arg)
        out = []
        while len(out) < n:
            if self._sp_buf:
                out.append(self._sp_buf.popleft())
                continue
            kind, idx, val = self.res_q.get()
            if kind == "sp":
                self._inflight_sp -= 1
                out.append(val)
                # 立刻补充下一局，保持 GPU batch 始终满载
                self.fill_sp(make_one_arg)
        return out

    def run_eval(self, items):
        for i, payload in enumerate(items):
            self.job_q.put(("eval", i, payload))
        out = [None] * len(items)
        got = 0
        while got < len(items):
            kind, idx, val = self.res_q.get()
            if kind == "eval":
                out[idx] = val
                got += 1
            elif kind == "sp":
                self._inflight_sp -= 1
                self._sp_buf.append(val)
        return out

    def close(self):
        for _ in self.workers:
            self.job_q.put(None)
        for p in self.workers:
            p.join(timeout=2)
        try:
            self.ctrl_parent.send("STOP")
            self.server.join(timeout=2)
        except Exception:
            pass


# ---------------------------------------------------------------- 并行工作进程
_W = {}


def _batched_worker_init(out_dir, ch, blocks):
    try:
        os.nice(5)
    except Exception:
        pass
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    device = pick_device("auto")
    _W["out_dir"] = Path(out_dir)
    _W["game"] = load_game()
    _W["device"] = device
    _W["ch"] = ch
    _W["blocks"] = blocks
    _W["net"] = BjgNet(ch=ch, n_blocks=blocks).to(device).eval()
    _W["version"] = None


def _batched_worker_net(version):
    if version != _W["version"]:
        ck = torch.load(_W["out_dir"] / f"weights_{version}.pt",
                        map_location="cpu", weights_only=False)
        _W["net"].load_state_dict(ck["net"])
        _W["net"].to(_W["device"]).eval()
        _W["version"] = version
    return _W["net"]


def _batched_eval_worker(args):
    seed, sims, opponent, model_side, greedy, uct_c, version = args
    # 评估单局用 CPU（batch=1 时 CPU AMX 更快且不抢 MPS）
    ck = torch.load(_W["out_dir"] / f"weights_{version}.pt",
                    map_location="cpu", weights_only=False)
    ev_net = _W.get("cpu_net")
    if ev_net is None:
        ev_net = BjgNet(ch=_W["ch"], n_blocks=_W["blocks"]).eval()
        _W["cpu_net"] = ev_net
    ev_net.load_state_dict(ck["net"])
    return _eval_one(_W["game"], ev_net, seed, sims, opponent, model_side,
                     greedy, uct_c)


def _batched_sp_worker(args):
    seed, sims, temp_moves, uct_c, noise, version, opp_specs, batch_games, fast_sims, fast_prob = args
    net = _batched_worker_net(version)
    rng = np.random.RandomState(seed)
    runner = BatchedMCTSRunner(
        _W["game"], net, _W["device"], rng,
        batch_games=batch_games, sims=sims,
        temp_moves=temp_moves, uct_c=uct_c, noise=noise,
        fast_sims=fast_sims, fast_prob=fast_prob,
    )
    games, inf, hits = runner.generate_games(len(opp_specs), opp_specs)
    return games, inf, hits


def _worker_init(out_dir, ch, blocks):
    try:
        os.nice(5)  # 低优先级，打满空闲 CPU 同时保证 macOS 前台流畅
    except Exception:
        pass
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)  # worker 只推理，禁建 autograd 图
    _W["out_dir"] = Path(out_dir)
    _W["game"] = load_game()
    _W["net"] = BjgNet(ch=ch, n_blocks=blocks)
    _W["net"].eval()
    _W["version"] = None


def _worker_net(version):
    """按版本加载独立权重文件（每版本一次），无覆盖竞态。"""
    if version != _W["version"]:
        ck = torch.load(_W["out_dir"] / f"weights_{version}.pt",
                        map_location="cpu", weights_only=False)
        _W["net"].load_state_dict(ck["net"])
        _W["version"] = version
    return _W["net"]


def _sp_worker(args):
    seed, sims, temp_moves, uct_c, noise, opp_prob, version, opp_spec = args
    net = _worker_net(version)
    rng = np.random.RandomState(seed)
    records = []
    samples, result_jp, decisions, ev = self_play(
        _W["game"], net, rng, sims, temp_moves, uct_c, noise,
        opp_prob=opp_prob, records=records, opp_spec=opp_spec)
    return samples, result_jp, decisions, records[0], ev.infer_calls, ev.cache_hits


def _eval_worker(args):
    seed, sims, opponent, model_side, greedy, uct_c, version = args
    net = _worker_net(version)
    return _eval_one(_W["game"], net, seed, sims, opponent, model_side,
                     greedy, uct_c)


def _write_weights(out_dir, net, version):
    path = out_dir / f"weights_{version}.pt"
    atomic_torch_save({"net": cpu_state_dict(net)}, path)
    # 只保留最近 3 个自博弈权重文件（流水线最多用到当前+上一个）
    sp_files = sorted(out_dir.glob("weights_sp*.pt"),
                      key=lambda p: int(p.stem.split("_sp")[1]))
    for old in sp_files[:-3]:
        if old != path:
            old.unlink(missing_ok=True)
    ev_files = sorted(out_dir.glob("weights_eval*.pt"),
                      key=lambda p: int(p.stem.split("_eval")[1]))
    for old in ev_files[:-1]:
        if old != path:
            old.unlink(missing_ok=True)


def save_checkpoint(path, net, opt, it, buffer, rng_np, rng_py, stats):
    atomic_torch_save({
        "net": cpu_state_dict(net), "opt": opt.state_dict(), "iter": it,
        "buffer": buffer.state_dict(),
        "rng_np": rng_np.get_state(),
        "rng_py": rng_py.getstate() if hasattr(rng_py, "getstate") else None,
        "torch_rng": torch.get_rng_state(),
        "stats": stats,
    }, path)


def load_checkpoint(path, net, opt, buffer, rng_np, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["net"])
    net.to(device)
    if opt is not None and ck.get("opt"):
        opt.load_state_dict(ck["opt"])
        for st in opt.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(device)
    buffer.load_state_dict(ck["buffer"])
    if ck.get("rng_np") is not None:
        rng_np.set_state(ck["rng_np"])
    if ck.get("torch_rng") is not None:
        torch.set_rng_state(ck["torch_rng"].cpu())
    return int(ck.get("iter", 0)), ck.get("stats", {})


# ---------------------------------------------------------------- 主循环
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--games-per-iter", type=int, default=4)
    ap.add_argument("--sims", type=int, default=128,
                    help="自博弈搜索预算（生成训练数据）")
    ap.add_argument("--train-sims", type=int, default=None,
                    help="兼容旧参数名：--sims 的别名（显式给出时覆盖 --sims）")
    ap.add_argument("--eval-sims", type=int, default=128,
                    help="评估用搜索预算")
    ap.add_argument("--steps-per-iter", type=int, default=32)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--uct-c", type=float, default=1.5)
    ap.add_argument("--noise-eps", type=float, default=0.3)
    ap.add_argument("--noise-alpha", type=float, default=0.2)
    ap.add_argument("--temp-moves", type=int, default=28)
    ap.add_argument("--opp-prob", type=float, default=0.25,
                    help="自博弈中混入陪练对手的对局比例（H2 破坍缩）")
    ap.add_argument("--pfsp", action="store_true",
                    help="启用 PFSP 梯度陪练池（按联赛实时 Elo 从 rl/bots/ + StrongHeuristic 加权抽样）")
    ap.add_argument("--league-url", type=str, default="http://127.0.0.1:8050/api/state",
                    help="PFSP 读取实时 Elo 的联赛看板 API 地址")
    ap.add_argument("--buffer", type=int, default=150000)
    ap.add_argument("--min-buffer", type=int, default=8000,
                    help="buffer 达到此样本量前仅积累对局不更新权重，防止小样本过拟合冲毁热启动权重")
    ap.add_argument("--reset-buffer", action="store_true",
                    help="续训时清空旧样本（特征语义变化时用），容量仍由 --buffer 决定")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-games", type=int, default=10)
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--snapshot-every", type=int, default=20,
                    help="每 N 轮保存纯权重轻量快照供 Elo 天梯联赛用（0=关闭）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4,
                    help="并行自对弈进程数；0=串行旧路径")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--train-device", type=str, default="auto",
                    help="网络反向传播训练设备: auto(优先MPS)/mps/cpu（自博弈worker仍在CPU）")
    ap.add_argument("--mps-infer", action="store_true",
                    help="启用集中式 MPS GPU 批量推理服务（多 CPU worker 聚合 batch=8~16 打满 GPU）")
    ap.add_argument("--batched-mps", action="store_true",
                    help="启用同进程多局批量 MCTS 直连 MPS GPU（零 Pipe 通信，每 worker 并发 batch-games 局）")
    ap.add_argument("--batch-games", type=int, default=8,
                    help="--batched-mps 模式下每个 worker 同进程并发对局数")
    ap.add_argument("--fast-sims", type=int, default=0,
                    help="KataGo Playout Cap Randomization 快速步模拟数（0=关闭，推荐 48）")
    ap.add_argument("--fast-prob", type=float, default=0.0,
                    help="KataGo Playout Cap Randomization 快速步概率（推荐 0.65，仅全量步录策略）")
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.iters = 3
        args.games_per_iter = 2
        args.sims = 16
        args.eval_sims = 16
        args.steps_per_iter = 10
        args.batch = 32
        args.eval_every = 3
        args.eval_games = 4
        args.checkpoint_every = 3

    torch.set_num_threads(args.threads)
    device = pick_device(args.train_device)
    rng = np.random.RandomState(args.seed)
    torch.manual_seed(args.seed)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else ROOT / "runs_az" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"
    tb_writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(log_dir=str(out_dir / "tb"))
    except Exception:
        tb_writer = None

    def log(rec):
        rec["t"] = round(time.time() - T0, 1)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    T0 = time.time()
    game = load_game()
    net = BjgNet(ch=args.ch, n_blocks=args.blocks).to(device)
    net.eval()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    buffer = ReplayBuffer(args.buffer)
    start_iter = 0
    stats_hist = {}
    if args.resume:
        start_iter, stats_hist = load_checkpoint(
            args.resume, net, opt, buffer, rng, device)
        # 检查点里的旧 lr 不沿用，以本次命令行为准（平台期降 lr 微调）
        for pg in opt.param_groups:
            pg["lr"] = args.lr
        n_before = len(buffer)
        if args.reset_buffer:
            buffer.trim_to(0)  # 特征语义变化：旧样本全弃
        buffer.trim_to(args.buffer)  # 容量调小时立即淘汰最旧样本
        log({"event": "resume", "from": args.resume, "iter": start_iter,
             "buffer": len(buffer), "trimmed": n_before - len(buffer),
             "lr": args.lr})
    # 语义修正：--train-sims 是 --sims 的兼容别名（自博弈预算）；
    # 评估统一用 --eval-sims（默认128）。
    if args.train_sims is not None:
        args.sims = args.train_sims
    eval_sims = args.eval_sims
    log({"event": "start", "args": vars(args), "params": count_params(net),
         "out": str(out_dir)})

    noise = (args.noise_eps, args.noise_alpha)
    total_games = int(stats_hist.get("games", 0))
    total_decisions = 0
    jp_wins = int(stats_hist.get("jp_wins_sp", 0))

    # 并行自对弈池：--batched-mps（同进程零 Pipe 直连 MPS GPU）优先，其次 --mps-infer，默认 CPU mp.Pool
    pool = None
    mps_pool = None
    batched_pool = None
    if args.workers > 0 and args.batched_mps:
        ctx = mp.get_context("spawn")
        batched_pool = ctx.Pool(args.workers, initializer=_batched_worker_init,
                                initargs=(str(out_dir), args.ch, args.blocks))
    elif args.workers > 0 and args.mps_infer and torch.backends.mps.is_available():
        mps_pool = MPSWorkerPool(args.workers, args.ch, args.blocks)
    elif args.workers > 0:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(args.workers, initializer=_worker_init,
                        initargs=(str(out_dir), args.ch, args.blocks))

    pfsp_cache = {"iter": -999, "cands": None, "probs": None, "ai_elo": 1000.0}

    def sample_opp_specs(version):
        """为本轮每局生成陪练对手规格（PFSP 模式按 Elo 梯度抽样，只录 NN 步）。"""
        if not args.pfsp or args.opp_prob <= 0.0:
            return [None] * args.games_per_iter
        if pfsp_cache["cands"] is None or (version - pfsp_cache["iter"]) >= 5:
            cands, probs, ai_elo = _refresh_pfsp_pool(out_dir, args.league_url, args.opp_prob)
            pfsp_cache.update(iter=version, cands=cands, probs=probs, ai_elo=ai_elo)
            top3 = ", ".join(
                f"{n}({int(round(e))}):{int(round(p*100))}%"
                for (n, _, e), p in sorted(zip(cands, probs), key=lambda x: -x[1])[:4]
            )
            log({"event": "pfsp", "iter": version, "ai_elo": round(ai_elo, 1),
                 "n_bots": len(cands), "top_weights": top3})
        cands, probs = pfsp_cache["cands"], pfsp_cache["probs"]
        specs = []
        for _ in range(args.games_per_iter):
            if rng.rand() < args.opp_prob:
                idx = int(rng.choice(len(cands), p=probs))
                specs.append((cands[idx][0], cands[idx][1]))
            else:
                specs.append(None)
        return specs

    def make_one_sp_arg(version):
        specs = sample_opp_specs(version)
        w_opp_prob = 0.0 if args.pfsp else args.opp_prob
        return (int(rng.randint(1 << 30)), args.sims, args.temp_moves,
                args.uct_c, noise, w_opp_prob, f"sp{version}", specs[0])

    def make_sp_args(version):
        sp_version = f"sp{version}"
        _write_weights(out_dir, net, sp_version)
        specs = sample_opp_specs(version)
        w_opp_prob = 0.0 if args.pfsp else args.opp_prob
        sp_args = [(int(rng.randint(1 << 30)), args.sims, args.temp_moves,
                    args.uct_c, noise, w_opp_prob, sp_version, specs[i])
                   for i in range(args.games_per_iter)]
        return sp_version, sp_args

    def submit_batched_play(version):
        """将 games_per_iter 均匀切分给 args.workers 个同进程 MPS 批量 MCTS worker。"""
        sp_version = f"sp{version}"
        _write_weights(out_dir, net, sp_version)
        specs = sample_opp_specs(version)
        chunks = [specs[i::args.workers] for i in range(args.workers)]
        jobs = [
            (int(rng.randint(1 << 30)), args.sims, args.temp_moves,
             args.uct_c, noise, sp_version, ch, min(args.batch_games, len(ch)),
             args.fast_sims, args.fast_prob)
            for ch in chunks if ch
        ]
        return batched_pool.map_async(_batched_sp_worker, jobs)

    def submit_play(version):
        """派发一迭代的自对弈任务；权重按版本独立写盘，worker 按版本加载。"""
        _, sp_args = make_sp_args(version)
        return pool.map_async(_sp_worker, sp_args)

    # 初始化流式 MPS 推理池 / 同进程批量 MPS 池 / CPU pool
    if mps_pool is not None:
        sp_ver = f"sp{start_iter}"
        _write_weights(out_dir, net, sp_ver)
        mps_pool.reload_weights(out_dir / f"weights_{sp_ver}.pt")
        mps_pool.fill_sp(lambda: make_one_sp_arg(start_iter))
    pending = (submit_batched_play(start_iter) if batched_pool is not None
               else (submit_play(start_iter) if pool is not None else None))
    for it in range(start_iter + 1, args.iters + 1):
        t_it = time.time()
        infer_calls = cache_hits = 0
        iter_decisions = 0
        sp_records = []
        t_wait = time.time()
        if batched_pool is not None:
            raw_chunks = pending.get()
            results = []
            for games_chunk, inf_c, hits_c in raw_chunks:
                infer_calls += inf_c
                cache_hits += hits_c
                for samples, result_jp, decisions, rec in games_chunk:
                    results.append((samples, result_jp, decisions, rec, 0, 0))
        elif mps_pool is not None:
            results = mps_pool.collect_sp(args.games_per_iter, lambda: make_one_sp_arg(it - 1))
        elif pool is not None:
            results = pending.get()
        else:
            results = []
            specs = sample_opp_specs(it - 1)
            w_opp_prob = 0.0 if args.pfsp else args.opp_prob
            for i in range(args.games_per_iter):
                recs = []
                samples, result_jp, decisions, ev = self_play(
                    game, net, rng, args.sims, args.temp_moves, args.uct_c,
                    noise, opp_prob=w_opp_prob, records=recs, opp_spec=specs[i])
                results.append((samples, result_jp, decisions, recs[0],
                                ev.infer_calls, ev.cache_hits))
        wait_s = time.time() - t_wait
        for samples, result_jp, decisions, rec, inf, hits in results:
            buffer.add_game(samples, result_jp)
            total_games += 1
            total_decisions += decisions
            iter_decisions += decisions
            jp_wins += int(result_jp > 0)
            infer_calls += inf
            cache_hits += hits
            sp_records.append(rec)
        games_dir = out_dir / "games"
        games_dir.mkdir(parents=True, exist_ok=True)
        with open(games_dir / f"selfplay_iter{it:04d}.jsonl", "w") as f:
            for rec in sp_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        t_play = time.time() - t_it
        # 先派发下一迭代自对弈（当前权重），再做本迭代训练步 → 重叠
        if batched_pool is not None and it < args.iters:
            pending = submit_batched_play(it)
        elif pool is not None and it < args.iters:
            pending = submit_play(it)
        t_tr = time.time()
        if len(buffer) >= args.min_buffer:
            losses = train_steps(net, opt, buffer, rng, args.steps_per_iter,
                                 args.batch, device)
            if mps_pool is not None:
                sp_ver = f"sp{it}"
                _write_weights(out_dir, net, sp_ver)
                mps_pool.reload_weights(out_dir / f"weights_{sp_ver}.pt")
        else:
            losses = {"loss": 0.0, "ploss": 0.0, "vloss": 0.0}
        t_train = time.time() - t_tr
        iter_wall = time.time() - t_it
        rec = {"event": "iter", "iter": it, "buffer": len(buffer),
               "games": total_games, "jp_winrate_sp": round(jp_wins / total_games, 3),
               "play_s": round(t_play, 1), "wait_s": round(wait_s, 1),
               "train_s": round(t_train, 1), "iter_s": round(iter_wall, 1),
               "sims_per_s": round(iter_decisions * args.sims / max(iter_wall, 1e-9)),
               "infer": infer_calls, "cache_hits": cache_hits,
               **{k: round(v, 4) for k, v in losses.items()}}
        log(rec)
        if tb_writer is not None:
            if len(buffer) >= args.min_buffer:
                tb_writer.add_scalar("loss/total", rec["loss"], it)
                tb_writer.add_scalar("loss/policy", rec["ploss"], it)
                tb_writer.add_scalar("loss/value", rec["vloss"], it)
            tb_writer.add_scalar("selfplay/jp_winrate", rec["jp_winrate_sp"], it)
            tb_writer.add_scalar("selfplay/buffer_size", rec["buffer"], it)
            tb_writer.add_scalar("perf/sims_per_s", rec["sims_per_s"], it)
            tb_writer.add_scalar("perf/iter_s", rec["iter_s"], it)
            tb_writer.add_scalar("perf/cache_hit_rate",
                                 cache_hits / max(infer_calls + cache_hits, 1), it)
            tb_writer.flush()
        if it % args.checkpoint_every == 0 or it == args.iters:
            save_checkpoint(out_dir / "checkpoint.pt", net, opt, it, buffer,
                            rng, None, {"jp_wins_sp": jp_wins,
                                        "games": total_games})
        if args.snapshot_every > 0 and (it % args.snapshot_every == 0 or it == args.iters):
            sp = out_dir / "snapshots" / f"net_iter{it:04d}.pt"
            atomic_torch_save({"net": cpu_state_dict(net), "iter": it}, sp)
        if it % args.eval_every == 0 or it == args.iters:
            t_ev = time.time()
            ev_rec = {"event": "eval", "iter": it}
            eval_jobs, job_meta = [], []
            ev_version = f"eval{it}"
            for opp in ("random", "heuristic"):
                for g in range(args.eval_games):
                    model_side = JP if g % 2 == 0 else MING
                    eval_jobs.append((int(rng.randint(1 << 30)), eval_sims,
                                      opp, model_side, False, args.uct_c,
                                      ev_version))
                    job_meta.append(opp)
            for g in range(max(2, args.eval_games // 2)):
                model_side = JP if g % 2 == 0 else MING
                eval_jobs.append((int(rng.randint(1 << 30)), eval_sims,
                                  "heuristic", model_side, True, args.uct_c,
                                  ev_version))
                job_meta.append("greedy")
            if batched_pool is not None:
                _write_weights(out_dir, net, ev_version)
                ev_results = batched_pool.map(_batched_eval_worker, eval_jobs)
            elif mps_pool is not None:
                _write_weights(out_dir, net, ev_version)
                mps_pool.reload_weights(out_dir / f"weights_{ev_version}.pt")
                ev_results = mps_pool.run_eval(eval_jobs)
            elif pool is not None:
                _write_weights(out_dir, net, ev_version)
                ev_results = pool.map(_eval_worker, eval_jobs)
            else:
                ev_net = BjgNet(ch=args.ch, n_blocks=args.blocks)
                ev_net.load_state_dict(cpu_state_dict(net))
                ev_net.eval()
                ev_results = [_eval_one(game, ev_net, *j[:-1]) for j in eval_jobs]
            wins_by = {"random": 0, "heuristic": 0, "greedy": 0}
            cnt_by = {"random": 0, "heuristic": 0, "greedy": 0}
            det_by = {"random": [], "heuristic": []}
            eval_records = []
            for meta, (won, detail, record) in zip(job_meta, ev_results):
                wins_by[meta] += int(won)
                cnt_by[meta] += 1
                if meta in det_by:
                    det_by[meta].append(detail)
                eval_records.append(record)
            for opp in ("random", "heuristic"):
                w, n = wins_by[opp], cnt_by[opp]
                ev_rec[f"vs_{opp}"] = f"{w}:{n - w}"
                ev_rec[f"vs_{opp}_detail"] = det_by[opp]
                side_w = {}
                for side in ("JP", "MING"):
                    ds = [d for d in det_by[opp] if d["side"] == side]
                    side_w[side] = f"{sum(d['win'] for d in ds)}/{len(ds)}"
                ev_rec[f"vs_{opp}_by_side"] = side_w
            gw, gn = wins_by["greedy"], cnt_by["greedy"]
            ev_rec["greedy_vs_heuristic"] = f"{gw}:{gn - gw}"
            ev_rec["eval_s"] = round(time.time() - t_ev, 1)
            log(ev_rec)
            if tb_writer is not None:
                for opp in ("random", "heuristic"):
                    w, n = wins_by[opp], cnt_by[opp]
                    if n > 0:
                        tb_writer.add_scalar(f"eval/vs_{opp}", w / n, it)
                    for side in ("JP", "MING"):
                        ds = [d for d in det_by[opp] if d["side"] == side]
                        if ds:
                            tb_writer.add_scalar(f"eval/vs_{opp}_{side}",
                                                 sum(d["win"] for d in ds) / len(ds), it)
                if gn > 0:
                    tb_writer.add_scalar("eval/greedy_vs_heuristic", gw / gn, it)
                tb_writer.flush()
            try:
                from rl.az_dashboard import convert as _az_dash_convert
                _az_dash_convert(log_path, out_dir / "az_analysis")
            except Exception:
                pass
            with open(games_dir / f"eval_iter{it:04d}.jsonl", "w") as f:
                for record in eval_records:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if batched_pool is not None:
        batched_pool.close()
        batched_pool.join()
    if mps_pool is not None:
        mps_pool.close()
    if pool is not None:
        pool.close()
        pool.join()
    if tb_writer is not None:
        tb_writer.close()
    log({"event": "done", "games": total_games,
         "decisions": total_decisions,
         "wall_s": round(time.time() - T0, 1)})


if __name__ == "__main__":
    main()