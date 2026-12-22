"""碧蹄馆核心服务：localhost TCP + JSON lines，多客户端共享同一对局。

Godot UI 通过 OS.create_process 启动本服务（python -u core/server.py --port N），
每行一个 JSON 请求，每行一个 JSON 响应。协议见 docs/架构设计.md。
外部脚本（tools/api_demo.py 等）可作为第二客户端接入同一端口：
任一方 act/new/load 推进状态后，obs+events 广播给所有客户端，UI 实时同步。

请求 cmd:
  hello                → 静态数据 + 几何 + 当前 obs
  new {seed, opts}     → 新对局 + obs（广播）
  act {action}         → step + events + obs（广播；非法动作返回 error）
  obs                  → 当前 obs
  serialize            → 完整存档
  load {state}         → 读档 + obs（广播）
  quit                 → 关闭服务（广播 bye）

服务仅绑定 127.0.0.1；全部客户端断连即退出（UI 进程生命周期兜底）。
"""
from __future__ import annotations

import argparse
import json
import select
import socket
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bjg_core import Game, IllegalAction, data as D, hex as H   # noqa: E402


def static_payload() -> dict:
    return {
        "units": D.UNITS,
        "unit_ids": D.UNIT_IDS,
        "terrain": D.TERRAIN,
        "rows": D.ROWS, "cols": D.COLS,
        "pixel": D.TERRAIN["pixel"],
        "initial": {
            "morale": D.INITIAL["morale"],
            "zhadashou": list(D.INITIAL["zhadashou"]),
            "tachibana_options": [list(c) for c in D.INITIAL["tachibana_options"]],
        },
    }


def _intify(obj):
    """Godot JSON 解析把所有数字变 float；整数值还原为 int。"""
    if isinstance(obj, float) and obj.is_integer():
        return int(obj)
    if isinstance(obj, dict):
        return {k: _intify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_intify(v) for v in obj]
    return obj


class Server:
    def __init__(self, port: int):
        self.game: Game | None = None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port))
        self.sock.listen(4)
        self.sock.setblocking(False)
        self.port = self.sock.getsockname()[1]
        self.clients: dict[socket.socket, bytes] = {}
        self.running = True
        self.ever_connected = False

    def _send(self, conn: socket.socket, obj: dict) -> None:
        try:
            conn.sendall((json.dumps(obj, ensure_ascii=False) + "\n").encode())
        except OSError:
            self.clients.pop(conn, None)

    def _broadcast(self, obj: dict, exclude: socket.socket | None = None) -> None:
        # sync 标记：主动推送帧；请求方已收到直发响应，排除以免重复（日志翻倍）
        msg = dict(obj, sync=True)
        for c in list(self.clients):
            if c is not exclude:
                self._send(c, msg)

    def handle(self, req: dict, conn: socket.socket | None = None) -> dict:
        cmd = req.get("cmd")
        if cmd == "hello":
            if self.game is None:
                self.game = Game(req.get("seed", 0), opts=req.get("opts"))
            return {"ok": True, "static": static_payload(), "obs": self.game.obs()}
        if cmd == "new":
            self.game = Game(req.get("seed", 0), opts=req.get("opts"))
            resp = {"ok": True, "obs": self.game.obs()}
            self._broadcast(resp, exclude=conn)
            return resp
        if cmd == "act":
            try:
                events = self.game.step(req["action"])
            except IllegalAction as e:
                return {"ok": False, "error": str(e), "obs": self.game.obs()}
            resp = {"ok": True, "events": [e.to_dict() for e in events],
                    "obs": self.game.obs()}
            self._broadcast(resp, exclude=conn)
            return resp
        if cmd == "obs":
            return {"ok": True, "obs": self.game.obs()}
        if cmd == "serialize":
            return {"ok": True, "state": self.game.serialize()}
        if cmd == "load":
            self.game = Game.deserialize(req["state"])
            resp = {"ok": True, "obs": self.game.obs()}
            if "banner" in req:
                resp["banner"] = req["banner"]
            self._broadcast(resp, exclude=conn)
            return resp
        if cmd == "reload_terrain":
            warnings = D.reload_terrain()
            import bjg_fast
            bjg_fast.reload_config()
            if self.game is not None:
                self.game._legal_cache = None
            resp = {"ok": True, "static": static_payload(), "warnings": warnings}
            if self.game is not None:
                resp["obs"] = self.game.obs()
            self._broadcast(resp, exclude=conn)
            return resp
        if cmd == "quit":
            self.running = False
            return {"ok": True, "bye": True}
        return {"ok": False, "error": f"unknown cmd {cmd}"}

    def serve(self):
        print(f"[bjg-server] listening 127.0.0.1:{self.port}", flush=True)
        while self.running:
            rlist = [self.sock] + list(self.clients)
            try:
                readable, _, _ = select.select(rlist, [], [], 1.0)
            except (OSError, ValueError):
                break
            for s in readable:
                if s is self.sock:
                    try:
                        conn, _ = self.sock.accept()
                    except OSError:
                        continue
                    conn.setblocking(False)
                    self.clients[conn] = b""
                    self.ever_connected = True
                    continue
                try:
                    chunk = s.recv(65536)
                except OSError:
                    chunk = b""
                if not chunk:
                    self.clients.pop(s, None)   # 客户端断连
                    continue
                self.clients[s] += chunk
                while b"\n" in self.clients[s]:
                    line, self.clients[s] = self.clients[s].split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        req = _intify(json.loads(line))
                        resp = self.handle(req, conn=s)
                    except Exception as e:     # 单请求错误不杀服务
                        traceback.print_exc()
                        resp = {"ok": False, "error": str(e)}
                    self._send(s, resp)
                    if resp.get("bye"):
                        self._broadcast({"ok": True, "bye": True})
                        self.running = False
            if self.ever_connected and not self.clients:
                break                          # 全部断连 → 退出
        for c in list(self.clients):
            try:
                c.close()
            except OSError:
                pass
        self.sock.close()
        print("[bjg-server] bye", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=0)
    args = p.parse_args()
    Server(args.port).serve()


if __name__ == "__main__":
    main()