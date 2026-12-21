#!/usr/bin/env python3
"""AZ 模型作为一方/双方，经 TCP API 与 Godot UI 实时对弈观战。

用法（端口见游戏启动日志或 core/server.py 进程参数）：
  .venv/bin/python tools/az_play.py --port N --side BOTH --games 0 --reload

与旧 tools/model_play.py 的区别：加载 AZ 检查点（BjgNet），
出招用官方 MCTSBot + 网络评估器（与训练/评估同一套），温度采样保证局局不同。
"""
from __future__ import annotations

import argparse
import random as _rd
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402

from rl.bjg_env import ACTIONS                       # noqa: E402
from rl.bjg_net import BjgNet                        # noqa: E402
from rl.bjg_spiel import load_game                   # noqa: E402
from rl.az_batched import FastAZBot                   # noqa: E402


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
        import json
        return json.loads(line)

    def request(self, obj: dict) -> dict:
        import json
        self.sock.sendall((json.dumps(obj) + "\n").encode())
        while True:
            msg = self._read_msg()
            if not msg.get("sync"):
                return msg

    def wait_push(self):
        while True:
            msg = self._read_msg()
            if msg.get("sync") and msg.get("obs"):
                return msg


def load_net(ckpt_path: str, ch: int, blocks: int) -> BjgNet:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = BjgNet(ch=ch, n_blocks=blocks)
    net.load_state_dict(ck["net"])
    net.eval()
    return net, int(ck.get("iter", 0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--ckpt", default=str(ROOT / "runs_az" / "main" / "checkpoint.pt"))
    p.add_argument("--side", choices=["JP", "MING", "BOTH"], default="BOTH")
    p.add_argument("--delay", type=float, default=0.6)
    p.add_argument("--games", type=int, default=0, help="0=无限循环")
    p.add_argument("--sims", type=int, default=64, help="每步 MCTS 模拟数；0=裸网络采样")
    p.add_argument("--temp", type=float, default=1.0, help="前若干决策的采样温度")
    p.add_argument("--temp-moves", type=int, default=16)
    p.add_argument("--late-temp", type=float, default=0.35)
    p.add_argument("--reload", action="store_true", default=True,
                   help="每局重载 ckpt 跟随训练进度（默认开）")
    p.add_argument("--no-reload", dest="reload", action="store_false")
    p.add_argument("--ch", type=int, default=64)
    p.add_argument("--blocks", type=int, default=4)
    a = p.parse_args()

    torch.set_num_threads(2)
    net, it = load_net(a.ckpt, a.ch, a.blocks)
    print(f"AZ 模型已加载：iter={it} ckpt={a.ckpt}", flush=True)

    game = load_game()
    rng = np.random.RandomState()
    bots = {pid: FastAZBot(pid, net, seed=int(rng.randint(1 << 30)),
                           sims=max(a.sims, 1), vl_batch=8)
            for pid in (0, 1)}

    cli = Client(a.port)
    cli.request({"cmd": "hello"})
    print(f"观战客户端已接入：side={a.side} sims={a.sims}", flush=True)
    seed_rng = _rd.Random()
    gi = 0
    while a.games == 0 or gi < a.games:
        gi += 1
        if a.reload and gi > 1:
            try:
                net, it = load_net(a.ckpt, a.ch, a.blocks)
                # 重建机器人：评估器与 LRU 缓存都绑定旧网络，必须整体换新
                bots = {pid: FastAZBot(pid, net, seed=int(rng.randint(1 << 30)),
                                       sims=max(a.sims, 1), vl_batch=8)
                        for pid in (0, 1)}
                print(f"—— 第 {gi} 局（重载 iter={it}）——", flush=True)
            except Exception as e:
                print(f"ckpt 重载失败（沿用上一份）：{e}", flush=True)
        else:
            print(f"—— 第 {gi} 局开始 ——", flush=True)
        cli.request({"cmd": "new", "seed": seed_rng.randrange(1, 10**9)})
        # 清除之前回放客户端留在 Godot 里的横幅，恢复正常人机交互提示条
        st0 = cli.request({"cmd": "serialize"})
        initial_state = st0["state"]
        cli.request({"cmd": "load", "state": initial_state, "banner": ""})
        time.sleep(0.5)
        decisions = 0
        steps = 0
        while True:
            st = cli.request({"cmd": "serialize"})
            bs = game.new_initial_state({"engine": st["state"],
                                         "pending_action": -1})
            if bs.is_terminal():
                s = bs.engine.state
                print(f"对局结束 winner={s.winner} reason={s.win_reason} "
                      f"steps={steps}", flush=True)
                # 自动保存人机对局完整记录供复盘
                import json as _json
                hdir = Path(a.ckpt).resolve().parent / "human_games"
                hdir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                out_f = hdir / f"game_{stamp}_g{gi}.json"
                out_f.write_text(_json.dumps({
                    "timestamp": stamp, "ai_side": a.side, "iter": it,
                    "sims": a.sims, "winner": s.winner, "win_reason": s.win_reason,
                    "steps": steps, "final_state": st["state"],
                }, ensure_ascii=False))
                print(f"人机棋谱已保存：{out_f}", flush=True)
                break
            player = bs.current_player()
            side = "JP" if player == 0 else "MING"
            if a.side == "BOTH" or side == a.side:
                bot = bots[player]
                bot.set_temperature(a.temp if decisions < a.temp_moves
                                    else a.late_temp)
                if a.sims > 0:
                    aid = bot.step(bs)
                else:
                    legal = bs.legal_actions(player)
                    obs = np.asarray(bs.observation_tensor(player), np.float32)
                    prior, _ = net.infer(obs, legal)
                    probs = np.array([prior[x] for x in legal]) ** (1.0 / max(a.temp, 1e-6))
                    probs /= probs.sum()
                    aid = int(rng.choice(legal, p=probs))
                resp = cli.request({"cmd": "act",
                                    "action": ACTIONS[aid].to_dict()})
                if not resp.get("ok"):
                    print("模型动作非法:", resp.get("error"), flush=True)
                    return
                decisions += 1
                steps += 1
                time.sleep(a.delay)
            else:
                cli.wait_push()
        if a.games == 0 or gi < a.games:
            time.sleep(2.5)          # 终局画面停留片刻
    print("播放完毕，观战客户端退出", flush=True)


if __name__ == "__main__":
    main()