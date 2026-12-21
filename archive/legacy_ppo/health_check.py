"""run5 终局体检：走位目的性 + 分侧战绩 + 终局原因分布。

用法: PYTHONPATH= .venv/bin/python tools/health_check.py [--ckpt runs/ckpt_latest.pt]
口径:
- 回头路 = 本次移动终点 == 该单位上一次移动的起点 (A→B→A 原地打转)
- 推进/远离 = 移动前后到黄星 D.STAR 的六角距离减小/增大; 其余为横移
- 进场(从场外入场)那一步不计推进/远离, 只计移动次数
- 走位诊断用模型自弈(双方同一模型), 种子 90000..90039, 贪心/采样各一遍
- 分侧战绩用 vs_heuristic 贪心, 种子 90000..90039, 偶数局模型执JP/奇数执MING
"""
import argparse
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "rl"))

import numpy as np
import torch

from bjg_core import Game, data as D, hex as H
from bjg_env import ACTIONS, N_ACTIONS, encode_obs
from ppo import Policy, action_id
from agents import HeuristicAgent


def ids_and_mask(g):
    ids, mask = [], np.zeros(N_ACTIONS, dtype=np.int8)
    for a in g.legal_actions():
        i = action_id(a)
        ids.append(i)
        mask[i] = 1
    return ids, mask


def pick(pol, g, greedy):
    ids, mask = ids_and_mask(g)
    if not ids:
        return None
    with torch.no_grad():
        ot = torch.from_numpy(encode_obs(g)).unsqueeze(0)
        mt = torch.from_numpy(mask).unsqueeze(0)
        logits, _ = pol(ot, mt)
        if greedy:
            aid = int(torch.argmax(logits[0]).item())
        else:
            probs = torch.softmax(logits[0], dim=-1)
            aid = int(torch.multinomial(probs, 1).item())
    return ACTIONS[aid]


def movement_diag(pol, seeds, greedy):
    moves = back = adv = away = 0
    steps_total = 0
    reasons = collections.Counter()
    winners = collections.Counter()
    for seed in seeds:
        g = Game(seed, opts={"bombard": False})
        last_start = {}   # uid -> 上一次移动起点
        steps = 0
        while g.state.phase != "gameover" and steps < 1200:
            a = pick(pol, g, greedy)
            if a is None:
                break
            u = g.state.units.get(a.unit)
            pre_cell = tuple(u.cell) if (u is not None and u.cell is not None) else None
            evs = g.step(a)
            steps += 1
            for ev in evs:
                if ev.kind != "move":
                    continue
                uid = ev.payload["unit"]
                path = [tuple(p) for p in ev.payload["path"]]
                end = path[-1]
                moves += 1
                if pre_cell is not None:
                    if uid in last_start and end == last_start[uid]:
                        back += 1
                    d0 = H.distance(pre_cell, D.STAR)
                    d1 = H.distance(end, D.STAR)
                    if d1 < d0:
                        adv += 1
                    elif d1 > d0:
                        away += 1
                    last_start[uid] = pre_cell
                else:
                    last_start[uid] = path[0]
        steps_total += steps
        winners[g.state.winner or "none"] += 1
        reasons[g.state.win_reason or "none"] += 1
    n = max(moves, 1)
    print(f"  移动{moves}次 回头路{back/n:.0%} 推进{adv/n:.0%} 远离{away/n:.0%} "
          f"平均步数{steps_total/len(seeds):.0f}")
    print(f"  胜方分布 {dict(winners)} 终局原因 {dict(reasons)}")


def side_record(pol, seeds):
    rec = {"JP": [0, 0], "MING": [0, 0]}   # 模型执该侧 [胜,负]
    reasons = collections.Counter()
    for k, seed in enumerate(seeds):
        pol_side = "JP" if k % 2 == 0 else "MING"
        opp = HeuristicAgent(90000 + k)
        g = Game(seed, opts={"bombard": False})
        steps = 0
        while g.state.phase != "gameover" and steps < 1200:
            side = g.state.side_to_move
            if side == pol_side:
                a = pick(pol, g, greedy=True)
                if a is None:
                    break
            else:
                a = opp.choose(g.legal_actions(), side, g)
            g.step(a)
            steps += 1
        w = g.state.winner
        if w == pol_side:
            rec[pol_side][0] += 1
        elif w is not None:
            rec[pol_side][1] += 1
        reasons[f"{w}:{g.state.win_reason}"] += 1
    print(f"  模型执JP(日军): {rec['JP'][0]}胜{rec['JP'][1]}负 / "
          f"模型执MING(明军): {rec['MING'][0]}胜{rec['MING'][1]}负")
    print(f"  终局明细 {dict(reasons)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "ckpt_latest.pt"))
    ap.add_argument("--games", type=int, default=40)
    args = ap.parse_args()
    torch.set_num_threads(2)
    st = torch.load(args.ckpt, map_location="cpu")
    pol = Policy(obs_dim=st["body.0.weight"].shape[1],
                 hidden=st["body.0.weight"].shape[0])
    pol.load_state_dict(st)
    pol.eval()
    seeds = list(range(90000, 90000 + args.games))
    print(f"ckpt={args.ckpt} 种子={seeds[0]}..{seeds[-1]}")
    print("[走位诊断·模型自弈·贪心]")
    movement_diag(pol, seeds, greedy=True)
    print("[走位诊断·模型自弈·采样]")
    movement_diag(pol, seeds, greedy=False)
    print("[分侧战绩·vs启发式·贪心]")
    side_record(pol, seeds)


if __name__ == "__main__":
    main()