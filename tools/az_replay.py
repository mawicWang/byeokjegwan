#!/usr/bin/env python3
"""实时回放训练对局中「最新、最好」的战斗记录到 Godot UI（TCP 同步）。

特性：
- 直接从训练生成的 selfplay_iter*.jsonl（及 eval_iter*.jsonl）取现成对局重播，
  不跑 eval、不占用搜索算力。
- 无队列堆积：每播完一局立即重新扫描最新 iter，始终看最新最好的对局。
- 开播前提前剧透本局结局，并在终端和 Godot 提示条/日志中标明双方身份
  （AI / 启发式 / 随机）与迭代号。
- 支持随时热调回放速度：修改 <run>/replay_delay.txt（写入秒数如 0.08 或 0.3）
  即时生效，默认 0.15 秒/步（机会节点零延迟跳过）。

用法：
  PYTHONPATH= .venv/bin/python tools/az_replay.py --port N --run runs_az/main --delay 0.15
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

_REASON_CN = {
    "morale_below_1": "日军战意跌破1",
    "morale_above_8": "日军战意超过8",
    "takakage_dead": "小早川隆景阵亡",
    "ukita_dead": "宇喜多秀家阵亡",
    "lirusong_dead": "李如松阵亡",
    "turn8_track": "第8回合战意轨结算",
}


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


def _read_delay(run_dir: Path, default_delay: float) -> float:
    p = run_dir / "replay_delay.txt"
    if p.exists():
        try:
            v = float(p.read_text().strip())
            if 0.01 <= v <= 5.0:
                return v
        except Exception:
            pass
    return default_delay


def _latest_games_file(games_dir: Path):
    """返回最新一轮训练对局 (iter, path)；优先 selfplay_iter*.jsonl。"""
    best = None
    for path in games_dir.glob("selfplay_iter*.jsonl"):
        m = re.match(r"selfplay_iter(\d+)\.jsonl$", path.name)
        if not m:
            continue
        it = int(m.group(1))
        if best is None or it > best[0]:
            best = (it, path)
    return best if best else (None, None)


def _sides_label(rec: dict, it: int) -> tuple[str, str, bool]:
    """返回 (日军身份, 明军身份, AI是否获胜)。"""
    opp = rec.get("opp", "self")
    ret_jp = rec["returns"][0]
    if opp == "self":
        return f"AI(iter{it})", f"AI(iter{it})", True
    opp_name = "启发式" if opp == "heuristic" else "随机"
    opp_side = rec.get("opp_side")
    if opp_side == "JP":
        return opp_name, f"AI(iter{it})", (ret_jp < 0)
    if opp_side == "MING":
        return f"AI(iter{it})", opp_name, (ret_jp > 0)
    # 兼容旧记录未带 opp_side
    return f"AI/混合(iter{it})", opp_name, True


def _pick_best_game(path: Path, it: int, last_key: tuple | None):
    """从最新一轮训练对局中挑选最好的一局（不排队、避免连续重复同一局）。"""
    recs = []
    with open(path) as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if line:
                recs.append((idx, json.loads(line)))
    if not recs:
        return None

    def score(item):
        idx, r = item
        _, _, ai_win = _sides_label(r, it)
        opp = r.get("opp", "self")
        # 优先：AI 击败启发式 > AI 自博弈 > 其他；同档优先步数较充实的对局
        tier = 0 if (opp == "heuristic" and ai_win) else (1 if opp == "self" else 2)
        not_repeat = 0 if (it, idx) != last_key else 1
        return (not_repeat, tier, -len(r.get("history", [])), idx)

    recs.sort(key=score)
    return recs[0]


def _predict_outcome(game, rec: dict) -> tuple[str, str]:
    """快速推演终局，提前给出剧透（<2ms）。"""
    bs = game.new_initial_state({"engine": rec["initial"], "pending_action": -1})
    for act in rec["history"]:
        bs.apply_action(int(act))
    s = bs.engine.state
    w = "日军胜" if s.winner == "JP" else "明军胜"
    reason = _REASON_CN.get(s.win_reason, str(s.win_reason))
    return w, f"{reason} (T{s.turn} 战意{s.morale})"


def play_game(cli: Client, game, rec: dict, it: int, idx: int,
              run_dir: Path, default_delay: float):
    jp_lbl, ming_lbl, _ = _sides_label(rec, it)
    winner_cn, detail_cn = _predict_outcome(game, rec)
    delay = _read_delay(run_dir, default_delay)
    banner = (f"【回放 iter {it} #{idx + 1} | 日军:{jp_lbl} vs 明军:{ming_lbl} | "
              f"剧透: {winner_cn} · {detail_cn} | 速度 {delay:.2f}s】")
    print(banner, flush=True)
    cli.request({"cmd": "load", "state": rec["initial"], "banner": banner})
    time.sleep(0.6)
    bs = game.new_initial_state({"engine": rec["initial"], "pending_action": -1})
    for act in rec["history"]:
        was_chance = bs.is_chance_node()
        bs.apply_action(int(act))
        if was_chance:
            continue  # 机会节点不占回放停顿，动作更流畅
        delay = _read_delay(run_dir, default_delay)
        cli.request({"cmd": "load", "state": bs.engine.serialize(), "banner": banner})
        time.sleep(delay)
    # 确保终局画面同步
    cli.request({"cmd": "load", "state": bs.engine.serialize(), "banner": banner})
    time.sleep(1.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--run", default=str(ROOT / "runs_az" / "main"))
    p.add_argument("--delay", type=float, default=0.15)
    a = p.parse_args()

    run_dir = Path(a.run)
    games_dir = run_dir / "games"
    # 写默认速度文件，用户随时改数字即可实时调速
    delay_file = run_dir / "replay_delay.txt"
    run_dir.mkdir(parents=True, exist_ok=True)
    if not delay_file.exists():
        delay_file.write_text(f"{a.delay}\n")

    game = load_game()
    cli = Client(a.port)
    cli.request({"cmd": "hello"})
    wait_banner = f"【等待最新训练对局产出… 目录: {games_dir} | 调速: 改 {delay_file.name}】"
    print(wait_banner, flush=True)

    last_key = None
    while True:
        it, path = _latest_games_file(games_dir)
        if it is None:
            time.sleep(2.0)
            continue
        picked = _pick_best_game(path, it, last_key)
        if picked is None:
            time.sleep(2.0)
            continue
        idx, rec = picked
        last_key = (it, idx)
        play_game(cli, game, rec, it, idx, run_dir, a.delay)


if __name__ == "__main__":
    main()
