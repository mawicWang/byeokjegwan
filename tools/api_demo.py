#!/usr/bin/env python3
"""经 TCP API 驱动一局棋，Godot UI 实时同步显示（多客户端广播）。

用法：
  python3 tools/api_demo.py --port <UI核心服务端口> [--seed 7] [--delay 0.7] [--agent heuristic|random]

端口见游戏启动日志 "[bjg-server] listening 127.0.0.1:N"。
脚本与 UI 共享同一对局：脚本每步 act 后 obs+events 广播，UI 棋子/高亮/日志随之刷新。
决策用本地 Game 镜像（每步 serialize/load 与服务端同步，含 RNG 状态），
与 rl/selfplay.py 的代理喂局方式一致。
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "rl"))

from bjg_core import Game                            # noqa: E402
from agents import RandomAgent, HeuristicAgent      # noqa: E402


class Client:
    def __init__(self, port: int):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        self.buf = b""

    def request(self, obj: dict) -> dict:
        self.sock.sendall((json.dumps(obj) + "\n").encode())
        while True:
            while b"\n" not in self.buf:
                chunk = self.sock.recv(65536)
                if not chunk:
                    raise ConnectionError("核心服务断开")
                self.buf += chunk
            line, self.buf = self.buf.split(b"\n", 1)
            msg = json.loads(line)
            if msg.get("sync"):
                continue    # 广播推送帧，不是本次请求的响应
            return msg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--delay", type=float, default=0.7)
    p.add_argument("--agent", choices=["random", "heuristic"], default="heuristic")
    a = p.parse_args()

    cli = Client(a.port)
    cli.request({"cmd": "hello", "seed": a.seed})
    resp = cli.request({"cmd": "new", "seed": a.seed})
    obs = resp["obs"]
    agents = {"JP": HeuristicAgent(a.seed) if a.agent == "heuristic" else RandomAgent(a.seed),
              "MING": HeuristicAgent(a.seed) if a.agent == "heuristic" else RandomAgent(a.seed)}
    steps = 0
    print(f"开局 seed={a.seed} agent={a.agent}，UI 应同步刷新", flush=True)
    while obs.get("phase") != "gameover" and steps < 3000:
        # 本地镜像与服务端完全同步（含 RNG），供代理决策
        st = cli.request({"cmd": "serialize"})["state"]
        g = Game.deserialize(st)
        legal = g.legal_actions()
        if not legal:
            print("无合法动作，停止", flush=True)
            break
        side = g.state.side_to_move
        act = agents[side].choose(legal, side, g)
        resp = cli.request({"cmd": "act", "action": act.to_dict()})
        if not resp.get("ok"):
            print("非法动作:", resp.get("error"), flush=True)
            break
        obs = resp["obs"]
        steps += 1
        for e in resp.get("events", []):
            if e["kind"] == "combat":
                print(f"[{steps}] 战斗 {e.get('attacker')}→{e.get('defender')} "
                      f"总攻{e.get('total')} 骰{e.get('die')} "
                      f"{'攻方胜' if e.get('attacker_win') else '守方胜'}", flush=True)
            elif e["kind"] == "morale":
                print(f"[{steps}] 战意轨→{e.get('value')}（{e.get('reason')}）", flush=True)
            elif e["kind"] == "eliminate":
                print(f"[{steps}] {e.get('unit')} 阵亡", flush=True)
        time.sleep(a.delay)
    print(f"终局 winner={obs.get('winner')} reason={obs.get('win_reason')} steps={steps}",
          flush=True)


if __name__ == "__main__":
    main()