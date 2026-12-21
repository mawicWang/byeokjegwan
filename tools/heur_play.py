#!/usr/bin/env python3
"""强启发式 HeuristicAgent 接入 Godot UI 进行人机实战。

用法：
  PYTHONPATH= .venv/bin/python -u tools/heur_play.py --port N --side MING
"""
from __future__ import annotations

import argparse
import json
import random
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

from bjg_core import Game  # noqa: E402
from rl.agents import HeuristicAgent  # noqa: E402


class Client:
    def __init__(self, port: int):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=30)
        self.sock.settimeout(None)
        self.buf = b""

    def _read_msg(self):
        while b"\n" not in self.buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("核心服务断开")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line)

    def request(self, obj: dict) -> dict:
        self.sock.sendall((json.dumps(obj, ensure_ascii=False) + "\n").encode())
        while True:
            msg = self._read_msg()
            if not msg.get("sync"):
                return msg

    def wait_push(self):
        while True:
            msg = self._read_msg()
            if msg.get("sync") and msg.get("obs"):
                return msg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--side", choices=["JP", "MING", "BOTH"], default="MING")
    p.add_argument("--delay", type=float, default=0.45)
    a = p.parse_args()

    cli = Client(a.port)
    cli.request({"cmd": "hello"})
    agent = HeuristicAgent(seed=random.randrange(1, 10**9))
    print(f"强启发式已接入：side={a.side}", flush=True)

    gi = 0
    while True:
        gi += 1
        print(f"—— 第 {gi} 局开始（你执{'日军 JP' if a.side == 'MING' else '明军 MING'} vs 强启发式）——", flush=True)
        cli.request({"cmd": "new", "seed": random.randrange(1, 10**9)})
        time.sleep(0.4)
        while True:
            st = cli.request({"cmd": "serialize"})
            gm = Game.deserialize(st["state"])
            if gm.state.phase == "gameover":
                print(f"对局结束 winner={gm.state.winner} reason={gm.state.win_reason}", flush=True)
                time.sleep(3.0)
                break
            side = gm.state.side_to_move
            if a.side == "BOTH" or side == a.side:
                act = agent.choose(gm.legal_actions(), side, gm)
                resp = cli.request({"cmd": "act", "action": act.to_dict()})
                if not resp.get("ok"):
                    print("动作非法:", resp.get("error"), flush=True)
                    return
                time.sleep(a.delay)
            else:
                cli.wait_push()


if __name__ == "__main__":
    main()
