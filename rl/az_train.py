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

from rl.bjg_env import N_ACTIONS  # noqa: E402
from rl.bjg_net import BjgNet, count_params, obs_batch_to_tensors  # noqa: E402
from rl.bjg_spiel import (load_game, BjgRandomBot, BjgHeuristicBot,  # noqa: E402
                          OBS_SHAPE)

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

    def __init__(self, game, net, cache_size=20000):
        self._game = game
        self._net = net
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

    def _get(self, state):
        key = self._key(state)
        out = self._cache.make(key, lambda: self._infer(key))
        self.cache_hits = self._cache.info().hits
        return out

    def evaluate(self, state):
        assert not state.is_terminal()
        assert not state.is_chance_node()
        _, value = self._get(state)
        return (np.array([value, -value]) if state.current_player() == JP
                else np.array([-value, value]))

    def prior(self, state):
        if state.is_chance_node():
            return state.chance_outcomes()
        logits, _ = self._get(state)
        legal = state.legal_actions(state.current_player())
        sub = logits[np.asarray(legal, dtype=np.int64)]
        e = np.exp(sub - sub.max())
        probs = e / e.sum()
        return [(int(a), float(p)) for a, p in zip(legal, probs)]


# ---------------------------------------------------------------- 对局机器人
class AZBot(pyspiel.Bot):
    """自博弈/评估用：网络驱动 MCTS，支持温度采样与访问分布提取。"""

    def __init__(self, game, player_id, net, rng, sims=64, uct_c=1.5,
                 dirichlet=None, temperature=1.0):
        pyspiel.Bot.__init__(self)
        self._player_id = player_id
        self._rng = rng
        self._temperature = temperature
        self._evaluator = NetworkEvaluator(game, net)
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
        """返回 (根访问分布 dict, 采样动作)。"""
        root = self._bot.mcts_search(state)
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

    def __init__(self, player_id, net):
        pyspiel.Bot.__init__(self)
        self._player_id = player_id
        self._net = net

    def player_id(self):
        return self._player_id

    def restart_at(self, state):
        pass

    def step(self, state):
        legal = state.legal_actions(self._player_id)
        obs = np.asarray(state.observation_tensor(self._player_id), np.float32)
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
        target = np.zeros((batch, N_ACTIONS), np.float32)
        legal_mask = np.zeros((batch, N_ACTIONS), dtype=np.bool_)
        vals = np.zeros(batch, np.float32)
        for b, i in enumerate(idx):
            acts_i = self.acts[i]
            target[b, acts_i] = self.probs[i]
            legal_mask[b, acts_i] = True
            vals[b] = self.vals[i]
        board, glob = obs_batch_to_tensors(list(obs))
        return (board, glob, torch.from_numpy(target),
                torch.from_numpy(legal_mask), torch.from_numpy(vals))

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


# ---------------------------------------------------------------- 自博弈 / 训练 / 评估
def self_play(game, net, rng, sims, temp_moves, uct_c, noise, opp_prob=0.0,
              records=None):
    bot = AZBot(game, JP, net, rng, sims=sims, uct_c=uct_c,
                dirichlet=noise, temperature=1.0)
    opp_side, opp_bot = None, None
    if opp_prob > 0.0 and rng.rand() < opp_prob:
        opp_side = int(rng.randint(2))
        opp_bot = BjgHeuristicBot(opp_side, seed=int(rng.randint(1 << 30)))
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
        bot.set_temperature(1.0 if decisions < temp_moves else 1e-6)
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
                        "opp": "heuristic" if opp_side is not None else "self",
                        "opp_side": opp_side_name})
    return samples, float(returns[JP]), decisions, bot._evaluator


def train_steps(net, opt, buffer, rng, n_steps, batch, device):
    net.train()
    prev_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(True)
    stats = {"loss": 0.0, "ploss": 0.0, "vloss": 0.0}
    for _ in range(n_steps):
        board, glob, target, legal_mask, vals = buffer.sample(batch, rng)
        board, glob = board.to(device), glob.to(device)
        target, legal_mask, vals = (target.to(device), legal_mask.to(device),
                                    vals.to(device))
        logits, value = net(board, glob)
        # Masked log_softmax：仅在当前状态合法动作集合上计算交叉熵，与 MCTS prior() 严格一致
        masked_logits = logits.masked_fill(~legal_mask, -1e9)
        logp = F.log_softmax(masked_logits, dim=-1)
        valid = target.sum(dim=-1) > 0
        ploss = -(target[valid] * logp[valid]).sum(dim=-1).mean()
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


def _eval_one(game, net, seed, sims, opponent, model_side, greedy, uct_c):
    """单局评估（可在工作进程执行）。返回 (win, detail, record)。"""
    rng = np.random.RandomState(seed)
    opp_side = MING - model_side
    if greedy:
        model_bot = GreedyNetBot(model_side, net)
    else:
        model_bot = AZBot(game, model_side, net, rng, sims=sims,
                          uct_c=uct_c, dirichlet=None, temperature=1e-6)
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


# ---------------------------------------------------------------- 并行工作进程
_W = {}


def _worker_init(out_dir, ch, blocks):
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
    seed, sims, temp_moves, uct_c, noise, opp_prob, version = args
    net = _worker_net(version)
    rng = np.random.RandomState(seed)
    records = []
    samples, result_jp, decisions, ev = self_play(
        _W["game"], net, rng, sims, temp_moves, uct_c, noise,
        opp_prob=opp_prob, records=records)
    return samples, result_jp, decisions, records[0], ev.infer_calls, ev.cache_hits


def _eval_worker(args):
    seed, sims, opponent, model_side, greedy, uct_c, version = args
    net = _worker_net(version)
    return _eval_one(_W["game"], net, seed, sims, opponent, model_side,
                     greedy, uct_c)


def _write_weights(out_dir, net, version):
    path = out_dir / f"weights_{version}.pt"
    tmp = str(path) + ".tmp"
    torch.save({"net": net.state_dict()}, tmp)
    os.replace(tmp, path)
    # 只保留最近 3 个自博弈权重文件（流水线最多用到当前+上一个）
    sp_files = sorted(out_dir.glob("weights_sp*.pt"),
                      key=lambda p: int(p.stem.split("_sp")[1]))
    for old in sp_files[:-3]:
        old.unlink(missing_ok=True)
    ev_files = sorted(out_dir.glob("weights_eval*.pt"),
                      key=lambda p: int(p.stem.split("_eval")[1]))
    for old in ev_files[:-1]:
        old.unlink(missing_ok=True)


def save_checkpoint(path, net, opt, it, buffer, rng_np, rng_py, stats):
    tmp = str(path) + ".tmp"
    torch.save({
        "net": net.state_dict(), "opt": opt.state_dict(), "iter": it,
        "buffer": buffer.state_dict(),
        "rng_np": rng_np.get_state(),
        "rng_py": rng_py.getstate() if hasattr(rng_py, "getstate") else None,
        "torch_rng": torch.get_rng_state(),
        "stats": stats,
    }, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, net, opt, buffer, rng_np, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    net.load_state_dict(ck["net"])
    if opt is not None and ck.get("opt"):
        opt.load_state_dict(ck["opt"])
    buffer.load_state_dict(ck["buffer"])
    if ck.get("rng_np") is not None:
        rng_np.set_state(ck["rng_np"])
    if ck.get("torch_rng") is not None:
        torch.set_rng_state(ck["torch_rng"])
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
                    help="自博弈中混入启发式对手的对局比例（H2 破坍缩）")
    ap.add_argument("--buffer", type=int, default=150000)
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
    device = torch.device("cpu")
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

    # 并行自对弈池（spawn；worker 单线程，主进程训练用 args.threads 线程）
    pool = None
    if args.workers > 0:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(args.workers, initializer=_worker_init,
                        initargs=(str(out_dir), args.ch, args.blocks))

    def submit_play(version):
        """派发一迭代的自对弈任务；权重按版本独立写盘，worker 按版本加载。"""
        sp_version = f"sp{version}"
        _write_weights(out_dir, net, sp_version)
        sp_args = [(int(rng.randint(1 << 30)), args.sims, args.temp_moves,
                    args.uct_c, noise, args.opp_prob, sp_version)
                   for _ in range(args.games_per_iter)]
        return pool.map_async(_sp_worker, sp_args)

    # 流水线：第 it 迭代的训练步与第 it+1 迭代的自对弈重叠
    pending = submit_play(start_iter) if pool is not None else None
    for it in range(start_iter + 1, args.iters + 1):
        t_it = time.time()
        infer_calls = cache_hits = 0
        iter_decisions = 0
        sp_records = []
        t_wait = time.time()
        if pool is not None:
            results = pending.get()
        else:
            results = []
            for _ in range(args.games_per_iter):
                recs = []
                samples, result_jp, decisions, ev = self_play(
                    game, net, rng, args.sims, args.temp_moves, args.uct_c,
                    noise, opp_prob=args.opp_prob, records=recs)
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
        if pool is not None and it < args.iters:
            pending = submit_play(it)
        t_tr = time.time()
        losses = train_steps(net, opt, buffer, rng, args.steps_per_iter,
                             args.batch, device)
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
            snap_dir = out_dir / "snapshots"
            snap_dir.mkdir(parents=True, exist_ok=True)
            sp = snap_dir / f"net_iter{it:04d}.pt"
            tmp_sp = str(sp) + ".tmp"
            torch.save({"net": net.state_dict(), "iter": it}, tmp_sp)
            os.replace(tmp_sp, sp)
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
            if pool is not None:
                _write_weights(out_dir, net, ev_version)
                ev_results = pool.map(_eval_worker, eval_jobs)
            else:
                ev_results = [_eval_one(game, net, *j[:-1]) for j in eval_jobs]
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