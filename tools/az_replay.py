#!/usr/bin/env python3
"""回放最新一轮评估的真实对局历史到 Godot UI（TCP 同步）。

只看最新最好的结果：
- 只读 games/ 里迭代号最大的 eval_iter*.jsonl；
- 模型获胜局优先（vs heuristic > vs random，搜索局 > 裸网贪心）；
  该轮无获胜局时退化为播全部并提示；
- 新一轮评估文件出现立即切换重播；同一轮内循环不重复；
- 播完等待新评估（--follow）。

用法：
  .venv/bin/python tools/az_replay.py --port N --follow
"""
from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

from rl.bjg_spiel import load_game  # noqa: E402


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
        self.sock.sendall((json.dumps(obj) + "\n").encode())
        while True:
            msg = self._read_msg()
            if not msg.get("sync"):
                return msg


def latest_eval(games_dir: Path):
    """返回 (迭代号, 路径)；无评估文件返回 (None, None)。"""
    best = None
    for path in games_dir.glob("eval_iter*.jsonl"):
        m = re.match(r"eval_iter(\d+)\.jsonl$", path.name)
        if not m:
            continue
        it = int(m.group(1))
        if best is None or it > best[0]:
            best = (it, path)
    return best if best else (None, None)


def load_ranked(path: Path):
    """读一轮评估记录，模型获胜局优先排序；无获胜局则全部。"""
    recs = []
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                recs.append((i, json.loads(line)))

    def is_win(rec):
        side = 0 if rec.get("model_side") == "JP" else 1
        return rec["returns"][side] > 0

    wins = [(i, r) for i, r in recs if is_win(r)]
    pool = wins if wins else recs

    def rank(item):
        i, r = item
        return (0 if r.get("opp") == "heuristic" else 1,
                1 if r.get("greedy") else 0, i)

    return sorted(pool, key=rank), bool(wins)


def newer_eval(games_dir: Path, cur_it: int):
    it, path = latest_eval(games_dir)
    return (it, path) if it is not None and it > cur_it else (None, None)


def play_game(cli, game, rec, delay, games_dir, cur_it, interrupt=True):
    """播一局；每步前检查是否有更新评估，有则立即中断返回 True。"""
    tag = rec.get("opp", "?")
    extra = f" model={rec.get('model_side', '?')}"
    if rec.get("greedy"):
        extra += " greedy"
    print(f"—— 回放 iter{cur_it} vs {tag}{extra} ——", flush=True)
    cli.request({"cmd": "load", "state": rec["initial"]})
    time.sleep(0.8)
    bs = game.new_initial_state({"engine": rec["initial"],
                                 "pending_action": -1})
    for act in rec["history"]:
        if interrupt and newer_eval(games_dir, cur_it)[0] is not None:
            print("发现更新评估，切换", flush=True)
            return True
        bs.apply_action(int(act))
        cli.request({"cmd": "load", "state": bs.engine.serialize()})
        time.sleep(delay)
    s = bs.engine.state
    print(f"回放结束 winner={s.winner} reason={s.win_reason}", flush=True)
    time.sleep(2.0)
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--run", default=str(ROOT / "runs_az" / "main1"))
    p.add_argument("--delay", type=float, default=0.35)
    p.add_argument("--follow", action="store_true", default=True)
    p.add_argument("--no-follow", dest="follow", action="store_false")
    a = p.parse_args()

    games_dir = Path(a.run) / "games"
    game = load_game()
    cli = Client(a.port)
    cli.request({"cmd": "hello"})
    print(f"最新评估回放已接入：dir={games_dir}", flush=True)

    cur_it, cur_path = latest_eval(games_dir)
    while cur_it is None:
        if not a.follow:
            print("尚无评估记录，退出", flush=True)
            return
        time.sleep(3.0)
        cur_it, cur_path = latest_eval(games_dir)

    while True:
        ranked, has_wins = load_ranked(cur_path)
        if not has_wins:
            print(f"iter{cur_it} 评估暂无模型获胜局，播全部对局", flush=True)
        played = set()
        for i, rec in ranked:
            if i in played:
                continue
            nit, npath = newer_eval(games_dir, cur_it)
            if nit is not None:
                cur_it, cur_path = nit, npath
                print(f"切换到新评估 iter{cur_it}", flush=True)
                break
            played.add(i)
            if play_game(cli, game, rec, a.delay, games_dir, cur_it):
                cur_it, cur_path = newer_eval(games_dir, cur_it)
                break
        else:
            # 本轮播完：等待新评估，不重复
            print(f"iter{cur_it} 已播完 {len(played)} 局，等待新评估…", flush=True)
            while True:
                nit, npath = newer_eval(games_dir, cur_it)
                if nit is not None:
                    cur_it, cur_path = nit, npath
                    print(f"切换到新评估 iter{cur_it}", flush=True)
                    break
                if not a.follow:
                    print("没有更多评估记录，退出", flush=True)
                    return
                time.sleep(3.0)


if __name__ == "__main__":
    main()