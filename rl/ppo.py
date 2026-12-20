#!/usr/bin/env python3
"""碧蹄馆 PPO 自博弈训练器（torch，本机 CPU/MPS）。

设计：
- 双方共用一张网络（obs 含 side_to_move 位，195 维）；
- 40446 固定动作头，非法动作 logits 置 -inf（action mask）；
- GAE(lambda) + clip PPO，终局 ±1 奖励按行动方视角；
- 对手池防循环：self / random / heuristic / 历史 checkpoint 按概率混合；
- 定期保存 ckpt_iter_*.pt 与 ckpt_latest.pt，评估写 eval_log.jsonl。

用法：
  .venv/bin/python rl/ppo.py --hours 8 --workers 4 --eval-every 10
  .venv/bin/python rl/ppo.py --iters 200 --games-per-iter 16   # 冒烟
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "rl"))

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402
import torch.nn as nn                                # noqa: E402

from bjg_core import Game                            # noqa: E402
from bjg_env import ACTIONS, ACTION_INDEX, N_ACTIONS, N_OBS, encode_obs   # noqa: E402
from agents import RandomAgent, HeuristicAgent       # noqa: E402

RUNS = ROOT / "runs"


def action_id(a) -> int:
    key = (a.kind, a.unit, tuple(a.path), a.target,
           tuple(a.cell) if a.cell is not None else None, a.choice)
    return ACTION_INDEX[key]


class Policy(nn.Module):
    def __init__(self, hidden: int = 256, obs_dim: int = N_OBS):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU())
        self.policy = nn.Linear(hidden, N_ACTIONS)
        self.value = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        h = self.body(obs)
        logits = self.policy(h)
        logits = logits.masked_fill(mask == 0, -1e9)
        return logits, self.value(h).squeeze(-1)


# ---------------- 对局收集 ----------------
def _ids_and_mask(g: Game):
    ids, mask = [], np.zeros(N_ACTIONS, dtype=np.int8)
    for a in g.legal_actions():
        i = action_id(a)
        ids.append(i)
        mask[i] = 1
    return ids, mask


def play_game(seed: int, policy: Policy, opp_kind: str, opp_agent,
              device: str, max_steps: int = 1200) -> dict:
    """policy 控制随机指定的一方（交替 JP/MING），对手按 opp_kind。"""
    g = Game(seed, opts={"bombard": False})
    pol_side = "JP" if seed % 2 == 0 else "MING"
    traj = []                      # (obs, mask, action, logp, value, side)
    steps = 0
    while g.state.phase != "gameover" and steps < max_steps:
        side = g.state.side_to_move
        ids, mask = _ids_and_mask(g)
        if not ids:
            break
        if side == pol_side:
            obs = encode_obs(g)
            with torch.no_grad():
                ot = torch.from_numpy(obs).unsqueeze(0).to(device)
                mt = torch.from_numpy(mask).unsqueeze(0).to(device)
                logits, val = policy(ot, mt)
                probs = torch.softmax(logits[0], dim=-1)
                aid = int(torch.multinomial(probs, 1).item())
                logp = float(torch.log_softmax(logits[0], dim=-1)[aid].item())
            traj.append((obs, mask, aid, logp, float(val.item()), side))
            act = ACTIONS[aid]
        else:
            if opp_kind == "self":
                with torch.no_grad():
                    ot = torch.from_numpy(encode_obs(g)).unsqueeze(0).to(device)
                    mt = torch.from_numpy(mask).unsqueeze(0).to(device)
                    logits, _ = policy(ot, mt)
                    probs = torch.softmax(logits[0], dim=-1)
                    aid = int(torch.multinomial(probs, 1).item())
                act = ACTIONS[aid]
            else:
                act = opp_agent.choose(g.legal_actions(), side, g)
        g.step(act)
        steps += 1
    winner = g.state.winner
    # 终局奖励按 traj 每步行动方视角
    obs_b = np.stack([t[0] for t in traj]) if traj else np.zeros((0, N_OBS), np.float32)
    mask_b = np.stack([t[1] for t in traj]) if traj else np.zeros((0, N_ACTIONS), np.int8)
    act_b = np.array([t[2] for t in traj], np.int64)
    logp_b = np.array([t[3] for t in traj], np.float32)
    val_b = np.array([t[4] for t in traj], np.float32)
    side_b = [t[5] for t in traj]
    adv_b = np.zeros(len(traj), np.float32)
    ret_b = np.zeros(len(traj), np.float32)
    if winner is not None and traj:
        gamma, lam = 0.995, 0.95
        # GAE 只在己方决策点链上计算：对手步视为环境转移，
        # bootstrap 取下一个己方决策点的 value；终局步 next_v=0。
        # 同侧决策点交替出现（行动阶段轮流激活），traj 已按时间序。
        last_gae = 0.0
        rewards = np.zeros(len(traj), np.float32)
        rewards[-1] = 1.0 if winner == side_b[-1] else -1.0
        for i in range(len(traj) - 1, -1, -1):
            next_v = val_b[i + 1] if i + 1 < len(traj) else 0.0
            delta = rewards[i] + gamma * next_v - val_b[i]
            last_gae = delta + gamma * lam * last_gae
            adv_b[i] = last_gae
        ret_b = adv_b + val_b
    return {"obs": obs_b, "mask": mask_b, "act": act_b, "logp": logp_b,
            "val": val_b, "adv": adv_b, "ret": ret_b,
            "winner": winner, "steps": steps, "pol_side": pol_side,
            # 无胜负(步数上限截断/无合法动作)的对局 advantage 全零，
            # 若参与更新会经熵项单向压缩探索，必须剔除
            "valid": winner is not None and len(traj) > 0}


def _worker_collect(args):
    """子进程：加载 policy state_dict 收集 n 局。"""
    state, games, opp_mix, seed0, device = args
    torch.set_num_threads(1)
    # 隐层宽度从存档推断，兼容不同宽度的 checkpoint
    pol = Policy(hidden=state["body.0.weight"].shape[0]).to(device)
    pol.load_state_dict(state)
    pol.eval()
    rnd, heur = RandomAgent(seed0), HeuristicAgent(seed0)
    out = []
    for k in range(games):
        r = random.Random(seed0 + k).random()
        if r < opp_mix["random"]:
            kind, agent = "random", rnd
        elif r < opp_mix["random"] + opp_mix["heuristic"]:
            kind, agent = "heuristic", heur
        else:
            kind, agent = "self", None
        out.append(play_game(seed0 + k, pol, kind, agent, device))
    return out


# ---------------- PPO 更新 ----------------
def ppo_update(pol: Policy, opt, data: dict, device: str,
               epochs: int = 3, minibatch: int = 2048, clip: float = 0.2,
               ent_coef: float = 0.02) -> dict:
    n = len(data["act"])
    if n == 0:
        return {"loss": 0.0}
    obs = torch.from_numpy(data["obs"]).to(device)
    mask = torch.from_numpy(data["mask"]).to(device)
    act = torch.from_numpy(data["act"]).to(device)
    old_logp = torch.from_numpy(data["logp"]).to(device)
    adv = torch.from_numpy(data["adv"]).to(device)
    ret = torch.from_numpy(data["ret"]).to(device)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    idx = np.arange(n)
    tot_loss, tot_pg, tot_v, tot_ent, nb = 0.0, 0.0, 0.0, 0.0, 0
    for _ in range(epochs):
        np.random.shuffle(idx)
        for s in range(0, n, minibatch):
            b = torch.from_numpy(idx[s:s + minibatch]).to(device)
            logits, val = pol(obs[b], mask[b])
            logp_all = torch.log_softmax(logits, dim=-1)
            logp = logp_all.gather(1, act[b].unsqueeze(1)).squeeze(1)
            ratio = torch.exp(logp - old_logp[b])
            a_b = adv[b]
            pg = -torch.min(ratio * a_b,
                            torch.clamp(ratio, 1 - clip, 1 + clip) * a_b).mean()
            v = 0.5 * (val - ret[b]).pow(2).mean()
            probs = torch.softmax(logits, dim=-1)
            ent = -(probs * logp_all).sum(-1).mean()
            loss = pg + v - ent_coef * ent
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.detach()); tot_pg += float(pg.detach())
            tot_v += float(v.detach()); tot_ent += float(ent.detach()); nb += 1
    return {"loss": tot_loss / nb, "pg": tot_pg / nb, "vf": tot_v / nb,
            "ent": tot_ent / nb}


# ---------------- 评估 ----------------
def evaluate(pol: Policy, device: str, games: int = 20, seed0: int = 90000) -> dict:
    res = {"vs_random": [0, 0], "vs_heuristic": [0, 0]}
    timeouts = 0
    rnd, heur = RandomAgent(1), HeuristicAgent(1)
    for k in range(games):
        for name, agent in (("vs_random", rnd), ("vs_heuristic", heur)):
            g = Game(seed0 + k, opts={"bombard": False})
            pol_side = "JP" if k % 2 == 0 else "MING"
            steps = 0
            while g.state.phase != "gameover" and steps < 1200:
                side = g.state.side_to_move
                if side == pol_side:
                    ids, mask = _ids_and_mask(g)
                    with torch.no_grad():
                        ot = torch.from_numpy(encode_obs(g)).unsqueeze(0).to(device)
                        mt = torch.from_numpy(mask).unsqueeze(0).to(device)
                        logits, _ = pol(ot, mt)
                        aid = int(torch.argmax(logits[0]).item())
                    g.step(ACTIONS[aid])
                else:
                    g.step(agent.choose(g.legal_actions(), side, g))
                steps += 1
            if g.state.winner == pol_side:
                res[name][0] += 1
            else:
                res[name][1] += 1
            if g.state.winner is None:
                timeouts += 1
    res["timeouts"] = timeouts
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=0, help="按时长跑（与 --iters 二选一）")
    p.add_argument("--iters", type=int, default=0)
    p.add_argument("--games-per-iter", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-games", type=int, default=20)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--opp-random", type=float, default=0.2)
    p.add_argument("--opp-heuristic", type=float, default=0.3)
    p.add_argument("--resume", default="")
    p.add_argument("--hidden", type=int, default=256,
                   help="隐层宽度（加宽实验用；--resume 时以存档宽度为准）")
    p.add_argument("--runs-dir", default="runs",
                   help="输出目录（checkpoint/评估日志），相对项目根或绝对路径")
    p.add_argument("--ent-coef", type=float, default=0.02)
    p.add_argument("--min-entropy", type=float, default=1.0,
                   help="熵低于此值连续5迭代→回滚最近评估checkpoint并重置优化器")
    a = p.parse_args()

    torch.set_num_threads(max(1, os.cpu_count() // 2))
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    global RUNS
    RUNS = Path(a.runs_dir)
    if not RUNS.is_absolute():
        RUNS = ROOT / RUNS
    RUNS.mkdir(parents=True, exist_ok=True)

    hidden = a.hidden
    resume_state = None
    if a.resume:
        resume_state = torch.load(a.resume, map_location=a.device)
        hidden = resume_state["body.0.weight"].shape[0]
    pol = Policy(hidden=hidden).to(a.device)
    if resume_state is not None:
        pol.load_state_dict(resume_state)
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr)

    deadline = time.time() + a.hours * 3600 if a.hours > 0 else math.inf
    max_iters = a.iters if a.iters > 0 else 10**9
    opp_mix = {"random": a.opp_random, "heuristic": a.opp_heuristic}
    ctx = get_context("spawn")
    pool = ctx.Pool(a.workers) if a.workers > 1 else None
    t0 = time.time()
    it = 0
    low_ent_streak = 0
    last_eval_ck = None
    try:
        while it < max_iters and time.time() < deadline:
            it += 1
            state = {k: v.cpu() for k, v in pol.state_dict().items()}
            per = max(1, a.games_per_iter // max(1, a.workers))
            jobs = [(state, per, opp_mix, a.seed + it * 1000 + w * 97, a.device)
                    for w in range(max(1, a.workers))]
            batches = pool.map(_worker_collect, jobs) if pool else \
                [_worker_collect(j) for j in jobs]
            games = [g for b in batches for g in b]
            valid = [g for g in games if g["valid"]]
            wins = sum(1 for g in games if g["winner"] == g["pol_side"])
            jp_wins = sum(1 for g in games if g["winner"] == "JP")
            avg_steps = sum(g["steps"] for g in games) / len(games)
            if valid:
                data = {k: np.concatenate([g[k] for g in valid])
                        for k in ("obs", "mask", "act", "logp", "val", "adv", "ret")}
                stats = ppo_update(pol, opt, data, a.device, ent_coef=a.ent_coef)
            else:
                stats = {"loss": 0.0, "pg": 0.0, "vf": 0.0, "ent": 0.0}
            line = {"iter": it, "games": len(games), "valid_games": len(valid),
                    "pol_winrate": wins / len(games),
                    "jp_winrate": jp_wins / len(games), "avg_steps": round(avg_steps, 1),
                    "elapsed_min": round((time.time() - t0) / 60, 1), **stats}
            print(json.dumps(line, ensure_ascii=False), flush=True)
            # 熵坍缩保护：连续5迭代熵过低→回滚到最近评估checkpoint、重置优化器
            if valid and stats["ent"] < a.min_entropy:
                low_ent_streak += 1
            else:
                low_ent_streak = 0
            if low_ent_streak >= 5 and last_eval_ck is not None:
                pol.load_state_dict(torch.load(last_eval_ck, map_location=a.device))
                opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
                low_ent_streak = 0
                print(json.dumps({"iter": it, "rollback": str(last_eval_ck)}),
                      flush=True)
            if it % a.eval_every == 0 or it == max_iters:
                ev = evaluate(pol, a.device, a.eval_games)
                ck = RUNS / f"ckpt_iter_{it}.pt"
                last_eval_ck = ck
                torch.save(pol.state_dict(), ck)
                torch.save(pol.state_dict(), RUNS / "ckpt_latest.pt")
                ev_line = {"iter": it, "eval": ev, "ckpt": str(ck)}
                print(json.dumps(ev_line, ensure_ascii=False), flush=True)
                with open(RUNS / "eval_log.jsonl", "a") as f:
                    f.write(json.dumps(ev_line, ensure_ascii=False) + "\n")
            else:
                torch.save(pol.state_dict(), RUNS / "ckpt_latest.pt")
    finally:
        if pool:
            pool.close()
            pool.join()
        torch.save(pol.state_dict(), RUNS / "ckpt_latest.pt")
    print("训练结束", flush=True)


if __name__ == "__main__":
    main()