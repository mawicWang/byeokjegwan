#!/usr/bin/env python3
"""训练模型作为一方，经 TCP API 与 UI 实时对弈（人操另一方）。

用法：
  .venv/bin/python tools/model_play.py --port <服务端口> --ckpt runs/ckpt_latest.pt --side JP

端口见游戏启动日志。脚本只在轮到 --side 方时落子（贪心），其余时间等待 UI 广播。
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

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402

from bjg_core import Game                            # noqa: E402
from bjg_env import ACTIONS, N_ACTIONS, encode_obs   # noqa: E402
from ppo import Policy, action_id                    # noqa: E402


class Client:
    def __init__(self, port: int):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=30)
        self.sock.settimeout(None)   # 人类思考可能超过30秒，等待不设超时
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
        self.sock.sendall((json.dumps(obj) + "\n").encode())
        while True:
            msg = self._read_msg()
            if not msg.get("sync"):
                return msg

    def wait_push(self):
        """等待广播帧（含人类玩家推进后的 obs）。"""
        while True:
            msg = self._read_msg()
            if msg.get("sync") and msg.get("obs"):
                return msg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--ckpt", default=str(ROOT / "runs" / "ckpt_latest.pt"))
    p.add_argument("--side", choices=["JP", "MING", "BOTH"], default="JP",
                   help="BOTH=模型执双方自动观战")
    p.add_argument("--delay", type=float, default=0.6)
    p.add_argument("--games", type=int, default=1,
                   help="连续播放局数（BOTH观战用），0=无限循环")
    p.add_argument("--reload", action="store_true",
                   help="每局开始重新加载 ckpt（跟随训练最新进度）")
    p.add_argument("--sample", action="store_true",
                   help="按策略概率采样而非贪心，棋局更多样")
    a = p.parse_args()

    torch.set_num_threads(2)
    state = torch.load(a.ckpt, map_location="cpu")
    pol = Policy(obs_dim=state["body.0.weight"].shape[1],
                 hidden=state["body.0.weight"].shape[0])
    pol.load_state_dict(state)
    pol.eval()

    cli = Client(a.port)
    cli.request({"cmd": "hello"})
    print(f"模型玩家已接入：{a.side}，ckpt={a.ckpt}", flush=True)
    import random as _rd
    rng = _rd.Random()
    gi = 0
    while a.games == 0 or gi < a.games:
        gi += 1
        if a.reload:
            try:
                state = torch.load(a.ckpt, map_location="cpu")
                pol = Policy(obs_dim=state["body.0.weight"].shape[1],
                             hidden=state["body.0.weight"].shape[0])
                pol.load_state_dict(state)
                pol.eval()
            except Exception as e:      # 训练正在写盘时可能读到半个文件，沿用旧权重
                print(f"ckpt 重载失败（沿用上一份）：{e}", flush=True)
        if a.side == "BOTH":
            cli.request({"cmd": "new", "seed": rng.randrange(1, 10**9)})
            total = "∞" if a.games == 0 else str(a.games)
            print(f"—— 第 {gi}/{total} 局开始 ——", flush=True)
            time.sleep(1.0)
        steps = 0
        while True:
            st = cli.request({"cmd": "serialize"})
            g = Game.deserialize(st["state"])
            if g.state.phase == "gameover":
                print(f"对局结束 winner={g.state.winner} "
                      f"reason={g.state.win_reason} steps={steps}", flush=True)
                break
            if a.side == "BOTH" or g.state.side_to_move == a.side:
                ids, mask = [], np.zeros(N_ACTIONS, np.int8)
                for act in g.legal_actions():
                    i = action_id(act)
                    ids.append(i)
                    mask[i] = 1
                if not ids:
                    return
                with torch.no_grad():
                    ot = torch.from_numpy(encode_obs(g)).unsqueeze(0)
                    mt = torch.from_numpy(mask).unsqueeze(0)
                    logits, _ = pol(ot, mt)
                    if a.sample:
                        probs = torch.softmax(logits[0], dim=0)
                        aid = int(torch.multinomial(probs, 1).item())
                    else:
                        aid = int(torch.argmax(logits[0]).item())
                resp = cli.request({"cmd": "act", "action": ACTIONS[aid].to_dict()})
                if not resp.get("ok"):
                    print("模型动作非法:", resp.get("error"), flush=True)
                    return
                steps += 1
                time.sleep(a.delay)
            else:
                cli.wait_push()      # 等人类在 UI 落子后的广播
        if a.games == 0 or gi < a.games:
            time.sleep(2.0)          # 终局画面停留片刻
    print("播放完毕，模型玩家退出", flush=True)


if __name__ == "__main__":
    main()