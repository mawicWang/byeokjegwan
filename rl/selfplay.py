"""self-play 冒烟：随机/启发式基线对局统计 + 动作掩码一致性校验。

运行：.venv/bin/python rl/selfplay.py --games 1000 --agent random
      .venv/bin/python rl/selfplay.py --games 200 --agent heuristic
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from bjg_env import BjgEnv, ACTIONS, action_id          # noqa: E402
from agents import RandomAgent, HeuristicAgent          # noqa: E402


def run_games(n: int, agent_name: str, seed0: int = 0, check_mask: bool = True):
    env = BjgEnv()
    agents = {"JP": None, "MING": None}
    wins: dict[str, int] = {}
    reasons: dict[str, int] = {}
    steps_total = 0
    t0 = time.time()
    for i in range(n):
        obs, info = env.reset(seed=seed0 + i)
        g = env.game
        for side in agents:
            agents[side] = (RandomAgent(seed0 + i) if agent_name == "random"
                            else HeuristicAgent(seed0 + i))
        n_steps = 0
        while True:
            mask = info["action_mask"]
            legal_ids = info["legal_ids"]
            if check_mask:
                # 掩码与引擎合法列表一一对应
                engine_ids = sorted(action_id(a) for a in g.legal_actions())
                assert sorted(legal_ids) == engine_ids, (i, n_steps)
                assert all(mask[j] == (j in set(legal_ids)) for j in legal_ids)
            side = info["side_to_move"]
            a = agents[side].choose(g.legal_actions(), side, g)
            aid = action_id(a)
            assert mask[aid] == 1, (i, n_steps, a.to_dict())
            obs, reward, terminated, truncated, info = env.step(aid)
            n_steps += 1
            if terminated or truncated:
                assert terminated, f"game {i} truncated at {n_steps}"
                wins[info["winner"]] = wins.get(info["winner"], 0) + 1
                reasons[info["win_reason"]] = reasons.get(info["win_reason"], 0) + 1
                break
        steps_total += n_steps
    dt = time.time() - t0
    print(f"games={n} agent={agent_name} time={dt:.1f}s "
          f"avg_steps={steps_total / n:.1f}")
    print("wins:", wins)
    print("reasons:", reasons)
    return wins


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--agent", choices=["random", "heuristic"], default="random")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-mask-check", action="store_true")
    args = p.parse_args()
    run_games(args.games, args.agent, args.seed, not args.no_mask_check)


if __name__ == "__main__":
    main()