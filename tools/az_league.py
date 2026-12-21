#!/usr/bin/env python3
"""碧蹄馆 · 实时 Elo 联赛天梯 + 赛季淘汰制 + Web 直播看板。

功能：
- 后台低优先级持续进行联赛对局（固定成对交换先后手 JP/MING，彻底消除阵营偏差）。
- 自动监测 runs_az/<run>/snapshots/ 与 checkpoint.pt，每 N 轮自动收录新选手快照（零中断训练）。
- 固定 32 席位（2 永久锚点 Random=0 / StrongHeuristic=1000 + 最多 30 席 AI 快照），
  满员后自动结算赛季并淘汰 Elo 垫底的老选手（保留锚点 + 最新 2 名新秀 + 高分棋王）。
- Bradley-Terry 最大似然估计实时计算精确 Elo 与 95% 置信区间 + 交手胜率矩阵（专抓原地打转/遗忘）。
- 内置零依赖 Web 直播看板：http://127.0.0.1:8050/（每 4 秒自动无刷新更新）。

用法：
  PYTHONPATH= .venv/bin/python -u tools/az_league.py --run runs_az/v2 --port 8050 --sims 48
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import threading
import time
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

from rl.az_batched import FastAZBot  # noqa: E402
from rl.bjg_net import BjgNet  # noqa: E402
from rl.bjg_spiel import BjgHeuristicBot, BjgRandomBot, load_game  # noqa: E402
from rl.common import (  # noqa: E402
    REASON_CN as _REASON_CN,
    atomic_json_save, atomic_torch_save, load_bot_factory, scan_bot_plugins,
)

ANCHOR_RANDOM = "Random"
ANCHOR_HEUR = "StrongHeuristic"
ANCHORS = {ANCHOR_HEUR}


# ---------------- Bradley-Terry Elo 估计 ----------------
_ELO_CACHE: dict[tuple, tuple[dict[str, float], dict[str, float]]] = {}


def fit_elo(players: list[str], matches: list[dict]) -> tuple[dict[str, float], dict[str, float]]:
    """正则化 Bradley-Terry MLE 拟合所有选手的 Elo 与约 95% 置信半径。
    锚定 StrongHeuristic = 1000（若无则居中 1000）。带轻量缓存避免高频 API 重复计算。"""
    if not players:
        return {}, {}
    cache_key = (tuple(players), len(matches))
    cached = _ELO_CACHE.get(cache_key)
    if cached is not None:
        return cached
    idx = {p: i for i, p in enumerate(players)}
    n = len(players)
    # 统计两两胜负矩阵（带 0.15 虚拟先验平局防止 100%/0% 胜率发散）
    wins = np.zeros((n, n), dtype=np.float64)
    totals = np.zeros((n, n), dtype=np.float64)
    for m in matches:
        jp, mg, w = m["jp"], m["ming"], m["winner"]
        if jp not in idx or mg not in idx or jp == mg:
            continue
        i, j = idx[jp], idx[mg]
        totals[i, j] += 1.0
        totals[j, i] += 1.0
        if w == "JP":
            wins[i, j] += 1.0
        else:
            wins[j, i] += 1.0

    # 对每个有对局的选手加微弱正则先验（相对均值 0，权重 0.2 局）
    s = np.zeros(n, dtype=np.float64)  # natural log strength; Elo = 400 / ln(10) * s
    prior = 0.2
    for _ in range(80):
        grad = np.zeros(n, dtype=np.float64)
        hess = np.zeros(n, dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if totals[i, j] <= 0:
                    continue
                p_ij = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, s[j] - s[i]))))
                grad[i] += wins[i, j] - totals[i, j] * p_ij
                hess[i] += totals[i, j] * p_ij * (1.0 - p_ij)
            # L2 正则先验防止孤立/全胜发散
            grad[i] -= prior * s[i]
            hess[i] += prior
        step = grad / np.maximum(hess, 1e-6)
        s += np.clip(step, -1.5, 1.5)
        s -= s.mean()
        if float(np.max(np.abs(step))) < 1e-6:
            break

    scale = 400.0 / math.log(10.0)
    elos_arr = s * scale
    if ANCHOR_HEUR in idx:
        elos_arr = elos_arr - elos_arr[idx[ANCHOR_HEUR]] + 1000.0
    else:
        elos_arr = elos_arr - elos_arr.mean() + 1000.0

    # Fisher 信息近似标准误 → 95% CI
    cis = {}
    for i, p in enumerate(players):
        info = prior
        for j in range(n):
            if totals[i, j] > 0:
                p_ij = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, s[j] - s[i]))))
                info += totals[i, j] * p_ij * (1.0 - p_ij)
        se = (1.0 / math.sqrt(max(info, 1e-6))) * scale
        cis[p] = round(1.96 * se, 1)

    elos = {p: round(float(elos_arr[i]), 1) for i, p in enumerate(players)}
    if len(_ELO_CACHE) > 8:
        _ELO_CACHE.clear()
    _ELO_CACHE[cache_key] = (elos, cis)
    return elos, cis


# ---------------- 多进程对局 Worker ----------------
_W_GAME = None
_W_NET_CACHE: OrderedDict[str, BjgNet] = OrderedDict()
_W_BOT_FACTORIES: dict[str, tuple[float, Any]] = {}
_W_CFG: dict[str, Any] = {}


def _worker_init(sims: int, ch: int, blocks: int) -> None:
    global _W_GAME, _W_CFG
    try:
        os.nice(10)
    except Exception:
        pass
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    _W_GAME = load_game()
    _W_CFG = {"sims": sims, "ch": ch, "blocks": blocks}


def _worker_get_net(name: str, snap_path: str) -> BjgNet:
    if name in _W_NET_CACHE:
        _W_NET_CACHE.move_to_end(name)
        return _W_NET_CACHE[name]
    ck = torch.load(snap_path, map_location="cpu", weights_only=False)
    net = BjgNet(ch=_W_CFG["ch"], n_blocks=_W_CFG["blocks"])
    net.load_state_dict(ck["net"])
    net.eval()
    _W_NET_CACHE[name] = net
    while len(_W_NET_CACHE) > 12:
        _W_NET_CACHE.popitem(last=False)
    return net


def _worker_make_bot(name: str, player_id: int, seed: int,
                     snap_path: str | None, bot_file: str | None,
                     sims_override: int | None = None):
    if name == ANCHOR_RANDOM:
        return BjgRandomBot(player_id, rng=np.random.RandomState(seed))
    if name == ANCHOR_HEUR:
        return BjgHeuristicBot(player_id, seed=seed)
    if bot_file:
        factory = load_bot_factory(bot_file)
        return factory(player_id, seed)
    net = _worker_get_net(name, snap_path)
    sims = sims_override if sims_override is not None else _W_CFG["sims"]
    return FastAZBot(player_id, net, seed=seed, sims=sims, uct_c=1.5, vl_batch=8)


def _worker_play_single(jp_name: str, ming_name: str,
                        jp_snap: str | None, jp_bot: str | None, jp_sims: int | None,
                        mg_snap: str | None, mg_bot: str | None, mg_sims: int | None,
                        season: int, seed: int) -> dict:
    rng = np.random.RandomState(seed)
    t0 = time.perf_counter()
    b_jp = _worker_make_bot(jp_name, 0, int(rng.randint(1 << 30)), jp_snap, jp_bot, jp_sims)
    b_mg = _worker_make_bot(ming_name, 1, int(rng.randint(1 << 30)), mg_snap, mg_bot, mg_sims)
    bots = [b_jp, b_mg]
    st = _W_GAME.new_initial_state()
    steps = 0
    side_time = [0.0, 0.0]
    side_steps = [0, 0]
    side_max_s = [0.0, 0.0]
    while not st.is_terminal():
        if st.is_chance_node():
            outs, ps = zip(*st.chance_outcomes())
            a = int(rng.choice(outs, p=ps))
        else:
            pid = st.current_player()
            ts0 = time.perf_counter()
            a = int(bots[pid].step(st))
            dt = time.perf_counter() - ts0
            side_time[pid] += dt
            side_steps[pid] += 1
            if dt > side_max_s[pid]:
                side_max_s[pid] = dt
            steps += 1
        st.apply_action(a)
    s = st.engine.state
    dur = time.perf_counter() - t0
    return {
        "ts": round(time.time(), 1),
        "dur_s": round(dur, 2),
        "season": season,
        "jp": jp_name,
        "ming": ming_name,
        "winner": s.winner,
        "reason": s.win_reason,
        "turn": s.turn,
        "morale": s.morale,
        "steps": steps,
        "jp_s": round(side_time[0], 3),
        "ming_s": round(side_time[1], 3),
        "jp_steps": side_steps[0],
        "ming_steps": side_steps[1],
        "jp_max_ms": round(side_max_s[0] * 1000.0, 1),
        "ming_max_ms": round(side_max_s[1] * 1000.0, 1),
    }


# ---------------- 联赛引擎 ----------------
class LeagueEngine:
    def __init__(self, run_dir: Path, sims: int = 48, max_roster: int = 32,
                 snapshot_every: int = 20, ch: int = 64, blocks: int = 4,
                 workers: int = 3, deep_sims: int = 192, deep_every: int = 9):
        self.run_dir = run_dir
        self.snap_dir = run_dir / "snapshots"
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.league_dir = run_dir / "league"
        self.league_dir.mkdir(parents=True, exist_ok=True)
        self.matches_path = self.league_dir / "matches.jsonl"
        self.state_path = self.league_dir / "league_state.json"

        self.sims = sims
        self.deep_sims = deep_sims
        self.deep_every = max(1, int(deep_every))
        self.max_roster = max_roster
        self.snapshot_every = snapshot_every
        self.ch = ch
        self.blocks = blocks
        self.workers = max(1, int(workers))

        self.game = load_game()
        self.rng = np.random.RandomState(int(time.time()) & 0x7FFFFFFF)
        self.py_rng = random.Random()
        self.lock = threading.Lock()

        self.active: list[str] = [ANCHOR_HEUR]
        self.relegated: list[dict] = []
        self.seasons: list[dict] = []
        self.season: int = 1
        self.snap_paths: dict[str, Path] = {}
        self.player_sims: dict[str, int] = {}  # 深搜选手自定义 sims（如 iter_0171_s192 -> 192）
        self.plugin_bots: dict[str, Any] = {}  # name -> make_bot(player_id, seed)
        self.plugin_files: dict[str, Path] = {}  # name -> Path
        self.plugin_meta: dict[str, dict] = {}  # name -> {file, desc, summary}
        self.matches: list[dict] = []
        self.net_cache: OrderedDict[str, BjgNet] = OrderedDict()
        self.active_matches: list[str] = []
        self.current_match: str = "初始化中…"

        self._load_persisted()
        self.harvest_snapshots()

    def _load_persisted(self) -> None:
        if self.state_path.exists():
            try:
                d = json.loads(self.state_path.read_text())
                self.season = int(d.get("season", 1))
                self.active = list(d.get("active", [ANCHOR_HEUR]))
                self.relegated = list(d.get("relegated", []))
                self.seasons = list(d.get("seasons", []))
            except Exception:
                pass
        # Random 已退役，不再占活跃席位与定级局数
        if ANCHOR_RANDOM in self.active:
            self.active.remove(ANCHOR_RANDOM)
            if not any(r.get("name") == ANCHOR_RANDOM for r in self.relegated):
                self.relegated.append({"name": ANCHOR_RANDOM, "season": self.season, "elo": 360.0, "games": 0})
            self._save_state()
        if ANCHOR_HEUR not in self.active:
            self.active.insert(0, ANCHOR_HEUR)
        if self.matches_path.exists():
            with open(self.matches_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            self.matches.append(json.loads(line))
                        except Exception:
                            pass

    def _save_state(self) -> None:
        atomic_json_save({
            "season": self.season,
            "active": self.active,
            "relegated": self.relegated,
            "seasons": self.seasons,
        }, self.state_path)

    def _append_match(self, rec: dict) -> None:
        with open(self.matches_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def harvest_snapshots(self) -> None:
        """收集已有快照 + 从 init_from_iter800.pt / checkpoint.pt 自动提取新快照。"""
        # 1. 热启动起点作为 iter_0000
        init_ck = self.run_dir / "init_from_iter800.pt"
        s0 = self.snap_dir / "net_iter0000.pt"
        if init_ck.exists() and not s0.exists():
            try:
                ck = torch.load(init_ck, map_location="cpu", weights_only=False)
                torch.save({"net": ck["net"], "iter": 0}, s0)
            except Exception:
                pass

        # 2. 若 checkpoint.pt 已到达新快照间隔且尚未落盘，自动提取轻量快照
        ck_path = self.run_dir / "checkpoint.pt"
        if ck_path.exists():
            try:
                ck = torch.load(ck_path, map_location="cpu", weights_only=False)
                it = int(ck.get("iter", 0))
                if it > 0 and it % self.snapshot_every == 0:
                    sp = self.snap_dir / f"net_iter{it:04d}.pt"
                    if not sp.exists():
                        tmp = str(sp) + ".tmp"
                        torch.save({"net": ck["net"], "iter": it}, tmp)
                        os.replace(tmp, sp)
            except Exception:
                pass

        # 3. 扫描 snapshots 目录，把新选手加入 active（含深搜版 iter_XXXX_s192）
        relegated_names = {r["name"] for r in self.relegated}
        snaps = sorted(self.snap_dir.glob("net_iter*.pt"))
        latest_it = -1
        for p in snaps:
            m = re.match(r"net_iter(\d+)\.pt$", p.name)
            if m:
                latest_it = max(latest_it, int(m.group(1)))
        for p in snaps:
            m = re.match(r"net_iter(\d+)\.pt$", p.name)
            if not m:
                continue
            it = int(m.group(1))
            name = f"iter_{it:04d}"
            self.snap_paths[name] = p
            if name not in self.active and name not in relegated_names:
                self.active.append(name)
                print(f"[league] 新选手入盟: {name} (当前活跃 {len(self.active)}/{self.max_roster})", flush=True)
                self._save_state()
            # 深搜版：最新快照、iter_0168 或满足 deep_every 间隔的近期快照（it >= 165）自动生成 _s{deep_sims} 参赛
            if self.deep_sims > self.sims and it >= 165 and (it % self.deep_every == 0 or it == 168 or it == latest_it):
                dname = f"iter_{it:04d}_s{self.deep_sims}"
                self.snap_paths[dname] = p
                self.player_sims[dname] = self.deep_sims
                if dname not in self.active and dname not in relegated_names:
                    self.active.append(dname)
                    print(f"[league] 深度搜索选手入盟: {dname} (sims={self.deep_sims})", flush=True)
                    self._save_state()

        # 4. 扫描外部算法选手插件目录 rl/bots/*.py（共用 rl.common.scan_bot_plugins）
        for info in scan_bot_plugins():
            bname = info["name"]
            self.plugin_bots[bname] = info["factory"]
            self.plugin_files[bname] = info["path"]
            self.plugin_meta[bname] = {
                "file": info["rel_file"],
                "summary": info["summary"],
                "desc": info["desc"],
            }
            if bname not in self.active and bname not in relegated_names:
                self.active.append(bname)
                print(f"[league] 外部算法选手入盟: {bname} ({info['path'].name})", flush=True)
                self._save_state()

    def _get_net(self, name: str) -> BjgNet:
        if name in self.net_cache:
            self.net_cache.move_to_end(name)
            return self.net_cache[name]
        p = self.snap_paths[name]
        ck = torch.load(p, map_location="cpu", weights_only=False)
        net = BjgNet(ch=self.ch, n_blocks=self.blocks)
        net.load_state_dict(ck["net"])
        net.eval()
        self.net_cache[name] = net
        while len(self.net_cache) > 16:
            self.net_cache.popitem(last=False)
        return net

    def _make_bot(self, name: str, player_id: int):
        seed = int(self.rng.randint(1 << 30))
        if name == ANCHOR_RANDOM:
            return BjgRandomBot(player_id, rng=np.random.RandomState(seed))
        if name == ANCHOR_HEUR:
            return BjgHeuristicBot(player_id, seed=seed)
        if name in self.plugin_bots:
            return self.plugin_bots[name](player_id, seed)
        net = self._get_net(name)
        sims = self.player_sims.get(name, self.sims)
        return FastAZBot(player_id, net, seed=seed, sims=sims, uct_c=1.5, vl_batch=8)

    def _play_single(self, jp_name: str, ming_name: str) -> dict:
        t0 = time.perf_counter()
        b_jp = self._make_bot(jp_name, 0)
        b_mg = self._make_bot(ming_name, 1)
        bots = [b_jp, b_mg]
        st = self.game.new_initial_state()
        steps = 0
        side_time = [0.0, 0.0]
        side_steps = [0, 0]
        side_max_s = [0.0, 0.0]
        while not st.is_terminal():
            if st.is_chance_node():
                outs, ps = zip(*st.chance_outcomes())
                a = int(self.rng.choice(outs, p=ps))
            else:
                pid = st.current_player()
                ts0 = time.perf_counter()
                a = int(bots[pid].step(st))
                dt = time.perf_counter() - ts0
                side_time[pid] += dt
                side_steps[pid] += 1
                if dt > side_max_s[pid]:
                    side_max_s[pid] = dt
                steps += 1
            st.apply_action(a)
        s = st.engine.state
        return {
            "ts": round(time.time(), 1),
            "dur_s": round(time.perf_counter() - t0, 2),
            "season": self.season,
            "jp": jp_name,
            "ming": ming_name,
            "winner": s.winner,
            "reason": s.win_reason,
            "turn": s.turn,
            "morale": s.morale,
            "steps": steps,
            "jp_s": round(side_time[0], 3),
            "ming_s": round(side_time[1], 3),
            "jp_steps": side_steps[0],
            "ming_steps": side_steps[1],
            "jp_max_ms": round(side_max_s[0] * 1000.0, 1),
            "ming_max_ms": round(side_max_s[1] * 1000.0, 1),
        }

    def _game_counts(self) -> dict[str, int]:
        cnt = {p: 0 for p in self.active}
        for m in self.matches:
            if m["jp"] in cnt:
                cnt[m["jp"]] += 1
            if m["ming"] in cnt:
                cnt[m["ming"]] += 1
        return cnt

    def _maybe_relegate(self) -> None:
        if len(self.active) <= self.max_roster:
            return
        cnt = self._game_counts()
        elos, _ = fit_elo(self.active, self.matches)
        ai_active = [p for p in self.active if p not in ANCHORS]
        nn_active = [p for p in ai_active if self._is_nn(p)]
        # 保护规则：永久锚点 StrongHeuristic + 最新 2 个 NN 快照 + 历史 Elo 最高的 2 个 NN 快照（保底 >=4 席给 AI）
        nn_newest = set(sorted(nn_active)[-2:])
        nn_top = set(sorted(nn_active, key=lambda p: elos.get(p, -9999.0), reverse=True)[:2])
        protected = set(ANCHORS) | nn_newest | nn_top
        eligible = [p for p in ai_active if p not in protected and cnt.get(p, 0) >= 10]
        if not eligible:
            return
        eligible.sort(key=lambda p: elos.get(p, 1000.0))
        target_drop = max(2, len(self.active) - (self.max_roster - 4))
        to_drop = eligible[:target_drop]
        if not to_drop:
            return
        # 记录本赛季归档
        ai_elos = [(p, elos.get(p, 1000.0)) for p in ai_active]
        ai_elos.sort(key=lambda x: x[1], reverse=True)
        champ, champ_elo = ai_elos[0]
        self.seasons.append({
            "season": self.season,
            "ts": round(time.time(), 1),
            "champion": champ,
            "champion_elo": champ_elo,
            "relegated": [{"name": p, "elo": elos.get(p, 1000.0), "games": cnt.get(p, 0)}
                          for p in to_drop],
        })
        for p in to_drop:
            self.active.remove(p)
            self.relegated.append({"name": p, "season": self.season,
                                   "elo": elos.get(p, 1000.0), "games": cnt.get(p, 0)})
            self.net_cache.pop(p, None)
        print(f"[league] 第 {self.season} 赛季结束！棋王={champ}({champ_elo:.0f})，淘汰={to_drop}", flush=True)
        self.season += 1
        self._save_state()

    def _h2h_counts(self) -> dict[tuple[str, str], int]:
        h2h: dict[tuple[str, str], int] = defaultdict(int)
        for m in self.matches:
            h2h[(m["jp"], m["ming"])] += 1
            h2h[(m["ming"], m["jp"])] += 1
        return h2h

    def _is_bot(self, name: str) -> bool:
        return name in self.plugin_bots

    def _is_nn(self, name: str) -> bool:
        return name not in ANCHORS and name not in self.plugin_bots

    def pick_pair(self, in_flight: dict[str, int] | None = None,
                  in_flight_pairs: set[tuple[str, str]] | None = None) -> tuple[str, str]:
        """智能配对：兼顾定级、跨类型交手（Bot ↔ AI 快照补齐矩阵）、相近 Elo 强强对话与锚定校准。"""
        cnt = self._game_counts()
        if in_flight:
            for p, k in in_flight.items():
                if p in cnt:
                    cnt[p] += k
        h2h = self._h2h_counts()
        if in_flight_pairs:
            for u, v in in_flight_pairs:
                h2h[(u, v)] += 1
                h2h[(v, u)] += 1

        elos, _ = fit_elo(self.active, self.matches)
        ai_active = [p for p in self.active if p not in ANCHORS]
        if not ai_active:
            return ANCHOR_HEUR, ANCHOR_RANDOM

        # 优先选（已完成+进行中）场次最少的非锚点选手
        ai_active.sort(key=lambda p: (cnt.get(p, 0), self.py_rng.random()))
        a = ai_active[0]
        c_a = cnt.get(a, 0)

        others = [p for p in self.active if p != a and p != ANCHOR_RANDOM]
        if not others:
            return a, ANCHOR_HEUR

        # 跨阵营池：Bot 优先找 AI 快照，AI 快照优先找 Bot
        cross_pool = [p for p in others if (self._is_nn(p) if self._is_bot(a) else self._is_bot(p))]

        # 定级阶段（前 8 局）：StrongHeuristic(4) -> 跨类型强手(2) -> 相近 Elo(2)，不再打 Random
        if c_a < 4:
            return a, ANCHOR_HEUR
        if c_a < 6 and cross_pool:
            cross_pool.sort(key=lambda p: (h2h[(a, p)], -elos.get(p, 1000.0)))
            return a, cross_pool[0]
        if c_a < 8:
            ea = elos.get(a, 1000.0)
            others.sort(key=lambda p: (h2h[(a, p)], abs(elos.get(p, 1000.0) - ea)))
            return a, others[0]

        # 常规联赛配对：
        # 30% 补齐零交手/跨类型对局（确保 Bot 和 AI 快照充分交手，Elo 图全连通）
        # 18% StrongHeuristic 锚定校准
        # 52% 相近 Elo 对手（Top-4 内优先选交手最少的，防止反复只打同一两人）
        r = self.py_rng.random()
        if r < 0.30:
            zero_cross = [p for p in cross_pool if h2h[(a, p)] == 0]
            if zero_cross:
                return a, self.py_rng.choice(zero_cross)
            zero_any = [p for p in others if h2h[(a, p)] == 0]
            if zero_any:
                return a, self.py_rng.choice(zero_any)
            pool = cross_pool if cross_pool else others
            pool.sort(key=lambda p: (h2h[(a, p)], self.py_rng.random()))
            return a, pool[0]
        if r < 0.48:
            return a, ANCHOR_HEUR

        ea = elos.get(a, 1000.0)
        others.sort(key=lambda p: abs(elos.get(p, 1000.0) - ea))
        pool = others[:min(4, len(others))]
        pool.sort(key=lambda p: (h2h[(a, p)], abs(elos.get(p, 1000.0) - ea)))
        return a, self.py_rng.choice(pool[:min(2, len(pool))])

    def _resolve_player_args(self, name: str) -> tuple[str | None, str | None, int | None]:
        snap = str(self.snap_paths[name]) if name in self.snap_paths else None
        botf = str(self.plugin_files[name]) if name in self.plugin_files else None
        sims = self.player_sims.get(name)
        return snap, botf, sims

    def run_forever(self) -> None:
        if self.workers <= 1:
            while True:
                try:
                    with self.lock:
                        self.harvest_snapshots()
                        self._maybe_relegate()
                        a, b = self.pick_pair()
                        self.active_matches = [f"{a}(日) vs {b}(明)"]
                        self.current_match = f"{a} vs {b}（双向各1局）"
                    m1 = self._play_single(a, b)
                    with self.lock:
                        self.matches.append(m1)
                        self._append_match(m1)
                        self.active_matches = [f"{b}(日) vs {a}(明)"]
                    m2 = self._play_single(b, a)
                    with self.lock:
                        self.matches.append(m2)
                        self._append_match(m2)
                    print(f"[league] S{self.season} {a}(JP) vs {b}(MING) -> {m1['winner']} ({m1['dur_s']}s) | "
                          f"{b}(JP) vs {a}(MING) -> {m2['winner']} ({m2['dur_s']}s)", flush=True)
                except Exception as e:
                    print(f"[league] match error: {e}", flush=True)
                    time.sleep(2.0)
            return

        print(f"[league] 启动多进程对局池: workers={self.workers} (sims={self.sims})", flush=True)
        pending_singles: deque[tuple[str, str]] = deque()
        futures: dict[Any, tuple[str, str]] = {}
        last_harvest = 0.0

        with ProcessPoolExecutor(
            max_workers=self.workers,
            initializer=_worker_init,
            initargs=(self.sims, self.ch, self.blocks),
        ) as ex:
            while True:
                try:
                    now = time.time()
                    if now - last_harvest > 5.0:
                        with self.lock:
                            self.harvest_snapshots()
                            self._maybe_relegate()
                        last_harvest = now

                    # 填满所有并行 worker 槽位
                    while len(futures) < self.workers:
                        if not pending_singles:
                            with self.lock:
                                inf_cnt: dict[str, int] = defaultdict(int)
                                inf_pairs: set[tuple[str, str]] = set()
                                for jp, mg in futures.values():
                                    inf_cnt[jp] += 1
                                    inf_cnt[mg] += 1
                                    inf_pairs.add((jp, mg))
                                a, b = self.pick_pair(inf_cnt, inf_pairs)
                            pending_singles.append((a, b))
                            pending_singles.append((b, a))

                        jp_name, mg_name = pending_singles.popleft()
                        with self.lock:
                            jp_snap, jp_bot, jp_sims = self._resolve_player_args(jp_name)
                            mg_snap, mg_bot, mg_sims = self._resolve_player_args(mg_name)
                            cur_season = self.season
                        seed = int(self.rng.randint(1 << 30))
                        fut = ex.submit(
                            _worker_play_single,
                            jp_name, mg_name, jp_snap, jp_bot, jp_sims,
                            mg_snap, mg_bot, mg_sims, cur_season, seed
                        )
                        futures[fut] = (jp_name, mg_name)

                    with self.lock:
                        self.active_matches = [f"{jp}(日) vs {mg}(明)" for jp, mg in futures.values()]
                        self.current_match = " | ".join(self.active_matches)

                    done, _ = wait(futures.keys(), return_when=FIRST_COMPLETED, timeout=5.0)
                    for fut in done:
                        jp_name, mg_name = futures.pop(fut)
                        try:
                            rec = fut.result()
                            with self.lock:
                                self.matches.append(rec)
                                self._append_match(rec)
                            print(
                                f"[league] S{rec['season']} {jp_name}(JP {rec['jp_s']}s) vs "
                                f"{mg_name}(MING {rec['ming_s']}s) -> {rec['winner']} ({rec['dur_s']}s)",
                                flush=True,
                            )
                        except Exception as e:
                            print(f"[league] worker match error ({jp_name} vs {mg_name}): {e}", flush=True)
                except Exception as e:
                    print(f"[league] pool loop error: {e}", flush=True)
                    time.sleep(2.0)

    def _player_bio(self, name: str, train_iters: dict[int, dict]) -> dict:
        """返回选手概述 {summary, desc, source}，供 hover 浮窗与详情页展示。"""
        if name == ANCHOR_RANDOM:
            return {
                "summary": "均匀随机合法动作基线（永久锚点，检验是否摆脱随机水平）",
                "desc": "在每个决策点从所有合法动作中均匀随机抽取，不含任何战术知识或搜索。作为联赛底线锚点永久保留。",
                "source": "rl/bjg_spiel.py (BjgRandomBot)",
            }
        if name == ANCHOR_HEUR:
            return {
                "summary": "强战术启发式考官（固定锚定 Elo = 1000 海平面基准）",
                "desc": "内置精确战斗胜率计算（含侧翼与牵制、路径+攻击边跨溪、山丘优劣与翻面战力）、雨天/无退路必杀加权、侧翼牵制卡位、抢占小丸山/望客岘、黄星 7 格争夺、主将斩首与保命、日军畏战阈值规避。固定锚定为 1000 Elo 基准线。",
                "source": "rl/agents.py (HeuristicAgent)",
            }
        if name in self.plugin_meta:
            pm = self.plugin_meta[name]
            return {"summary": pm["summary"], "desc": pm["desc"], "source": pm["file"]}
        m = re.match(r"iter_(\d+)(?:_s(\d+))?$", name)
        if m:
            it = int(m.group(1))
            use_sims = int(m.group(2)) if m.group(2) else self.sims
            if it == 0:
                return {
                    "summary": "热启动起点权重（由旧版 iter=800 无损裁去 pass 动作迁移）",
                    "desc": f"AlphaZero 空间保留 Hex-ResNet（3.22M 参数），联赛使用 sims={use_sims} MCTS（零温度贪心）。该版本为 runs_az/v2 的 iter 0 热启动基线，用于直观衡量后续新规则 + 强启发式训练带来的真实 Elo 涨幅。",
                    "source": "runs_az/v2/snapshots/net_iter0000.pt",
                }
            ti = train_iters.get(it)
            extra = (f"训练至第 {it} 轮（累计 {ti.get('games', '?')} 局，ploss={ti.get('ploss', '?')}，vloss={ti.get('vloss', '?')}）。"
                     if ti else f"训练至第 {it} 轮产出的轻量权重快照。")
            tag = f"深度搜索版（sims={use_sims}）" if m.group(2) else f"标准版（sims={use_sims}）"
            return {
                "summary": f"AlphaZero Hex-ResNet 第 {it} 轮快照 · {tag}",
                "desc": f"{extra} 联赛采用 sims={use_sims} 零温度 MCTS。架构：33 通道 6×8 odd-r 六角卷积残差塔 + 94 维视角旋转全局特征 + 空间保留策略/价值头。",
                "source": f"runs_az/v2/snapshots/net_iter{it:04d}.pt",
            }
        return {"summary": "联赛选手", "desc": "联赛参赛选手", "source": "-"}

    def _read_train_iters(self) -> tuple[dict, dict[int, dict]]:
        train_info = {"iter": 0, "games": 0, "ploss": None, "vloss": None,
                      "jp_wr": None, "avg_iter_s": None, "avg_sims_s": None, "evals": []}
        by_iter: dict[int, dict] = {}
        log_p = self.run_dir / "log.jsonl"
        if log_p.exists():
            try:
                recent_iters = []
                for line in open(log_p):
                    r = json.loads(line)
                    if r.get("event") == "iter":
                        train_info["iter"] = r["iter"]
                        train_info["games"] = r["games"]
                        train_info["ploss"] = r["ploss"]
                        train_info["vloss"] = r["vloss"]
                        train_info["jp_wr"] = r["jp_winrate_sp"]
                        recent_iters.append(r)
                        by_iter[int(r["iter"])] = r
                    elif r.get("event") == "eval":
                        train_info["evals"].append({
                            "iter": r["iter"],
                            "vs_random": r.get("vs_random"),
                            "vs_heuristic": r.get("vs_heuristic"),
                            "by_side": r.get("vs_heuristic_by_side", {}),
                            "greedy": r.get("greedy_vs_heuristic"),
                        })
                if recent_iters:
                    tail = recent_iters[-10:]
                    train_info["avg_iter_s"] = round(sum(x.get("iter_s", 0.0) for x in tail) / len(tail), 1)
                    train_info["avg_sims_s"] = round(sum(x.get("sims_per_s", 0.0) for x in tail) / len(tail))
                train_info["evals"] = train_info["evals"][-10:]
            except Exception:
                pass
        return train_info, by_iter

    def player_detail_json(self, name: str) -> dict:
        with self.lock:
            active = list(self.active)
            relegated = list(self.relegated)
            matches = list(self.matches)
        all_players = list(dict.fromkeys(active + [r["name"] for r in relegated]))
        elos, cis = fit_elo(all_players, matches)
        _, by_iter = self._read_train_iters()
        bio = self._player_bio(name, by_iter)

        jp_g = jp_w = mg_g = mg_w = 0
        win_reasons: dict[str, int] = defaultdict(int)
        loss_reasons: dict[str, int] = defaultdict(int)
        vs_map: dict[str, dict] = {}
        my_matches = []
        steps_list = []
        durs_list = []
        my_ts_list = []
        # 单边精确耗时统计（仅含已采集单边计时字段的新对局）
        side_s_all = []
        jp_side_s = []
        mg_side_s = []
        my_steps_all = []
        max_ms_all = []

        for m in matches:
            if m["jp"] != name and m["ming"] != name:
                continue
            as_jp = m["jp"] == name
            opp = m["ming"] if as_jp else m["jp"]
            won = (m["winner"] == "JP") if as_jp else (m["winner"] == "MING")
            if as_jp:
                jp_g += 1
                jp_w += int(won)
            else:
                mg_g += 1
                mg_w += int(won)
            rcn = _REASON_CN.get(m["reason"], str(m["reason"]))
            if won:
                win_reasons[rcn] += 1
            else:
                loss_reasons[rcn] += 1
            if "steps" in m:
                steps_list.append(m["steps"])
            if "dur_s" in m:
                durs_list.append(m["dur_s"])
            if "ts" in m:
                my_ts_list.append(m["ts"])

            my_s = m.get("jp_s") if as_jp else m.get("ming_s")
            opp_s = m.get("ming_s") if as_jp else m.get("jp_s")
            my_st = m.get("jp_steps") if as_jp else m.get("ming_steps")
            my_max = m.get("jp_max_ms") if as_jp else m.get("ming_max_ms")
            my_step_ms = round(my_s * 1000.0 / my_st, 1) if (my_s is not None and my_st) else None
            if my_s is not None and my_st:
                side_s_all.append(my_s)
                my_steps_all.append(my_st)
                if as_jp:
                    jp_side_s.append(my_s)
                else:
                    mg_side_s.append(my_s)
                if my_max is not None:
                    max_ms_all.append(my_max)

            if opp not in vs_map:
                vs_map[opp] = {"opp": opp, "opp_elo": elos.get(opp, 1000.0),
                               "g": 0, "w": 0, "jp_g": 0, "jp_w": 0, "mg_g": 0, "mg_w": 0,
                               "_durs": [], "_mys": [], "_myst": []}
            vm = vs_map[opp]
            vm["g"] += 1
            vm["w"] += int(won)
            if as_jp:
                vm["jp_g"] += 1; vm["jp_w"] += int(won)
            else:
                vm["mg_g"] += 1; vm["mg_w"] += int(won)
            if "dur_s" in m:
                vm["_durs"].append(m["dur_s"])
            if my_s is not None and my_st:
                vm["_mys"].append(my_s)
                vm["_myst"].append(my_st)

            my_matches.append({
                "season": m["season"], "side": "JP" if as_jp else "MING",
                "opp": opp, "won": won, "reason": rcn,
                "turn": m["turn"], "morale": m["morale"],
                "steps": m.get("steps"), "dur_s": m.get("dur_s"),
                "my_s": my_s, "opp_s": opp_s,
                "my_steps": my_st, "my_step_ms": my_step_ms, "my_max_ms": my_max,
            })

        total_g = jp_g + mg_g
        total_w = jp_w + mg_w
        vs_list = sorted(vs_map.values(), key=lambda x: (-x["opp_elo"], -x["g"]))
        for v in vs_list:
            v["wr"] = round(100.0 * v["w"] / max(v["g"], 1), 1)
            v["avg_dur_s"] = round(sum(v["_durs"]) / len(v["_durs"]), 2) if v["_durs"] else None
            v["avg_my_s"] = round(sum(v["_mys"]) / len(v["_mys"]), 2) if v["_mys"] else None
            v["avg_step_ms"] = round(sum(v["_mys"]) * 1000.0 / max(sum(v["_myst"]), 1), 1) if v["_myst"] else None
            del v["_durs"], v["_mys"], v["_myst"]

        # 最近出场间隔（取最近 20 次出场时间戳，过滤重启造成的 >300s 异常断点）
        recent_ts = my_ts_list[-20:]
        gaps = [recent_ts[i] - recent_ts[i - 1] for i in range(1, len(recent_ts))
                if 0 < recent_ts[i] - recent_ts[i - 1] < 300.0]
        avg_interval_s = round(sum(gaps) / len(gaps), 1) if gaps else None

        timing = {
            "timed_games": len(side_s_all),
            "avg_match_s": round(sum(durs_list) / len(durs_list), 2) if durs_list else None,
            "avg_side_s": round(sum(side_s_all) / len(side_s_all), 2) if side_s_all else None,
            "jp_avg_side_s": round(sum(jp_side_s) / len(jp_side_s), 2) if jp_side_s else None,
            "ming_avg_side_s": round(sum(mg_side_s) / len(mg_side_s), 2) if mg_side_s else None,
            "avg_my_steps": round(sum(my_steps_all) / len(my_steps_all), 1) if my_steps_all else None,
            "avg_step_ms": round(sum(side_s_all) * 1000.0 / max(sum(my_steps_all), 1), 1) if my_steps_all else None,
            "avg_max_step_ms": round(sum(max_ms_all) / len(max_ms_all), 1) if max_ms_all else None,
            "max_step_ms": round(max(max_ms_all), 1) if max_ms_all else None,
            "avg_interval_s": avg_interval_s,
        }

        releg_info = next((r for r in relegated if r["name"] == name), None)
        role = "Anchor" if name in ANCHORS else (
            "Bot" if name in self.plugin_bots else (
                "Relegated" if releg_info else "Active"))

        return {
            "name": name,
            "role": role,
            "active": name in active,
            "relegated_season": releg_info["season"] if releg_info else None,
            "elo": elos.get(name, 1000.0),
            "ci": cis.get(name, 0.0),
            "bio": bio,
            "games": total_g,
            "wins": total_w,
            "losses": total_g - total_w,
            "wr": round(100.0 * total_w / max(total_g, 1), 1),
            "jp": {"g": jp_g, "w": jp_w, "wr": round(100.0 * jp_w / max(jp_g, 1), 1) if jp_g else None},
            "ming": {"g": mg_g, "w": mg_w, "wr": round(100.0 * mg_w / max(mg_g, 1), 1) if mg_g else None},
            "avg_steps": round(sum(steps_list) / len(steps_list), 1) if steps_list else None,
            "avg_dur_s": timing["avg_match_s"],
            "timing": timing,
            "win_reasons": sorted(win_reasons.items(), key=lambda x: -x[1]),
            "loss_reasons": sorted(loss_reasons.items(), key=lambda x: -x[1]),
            "vs": vs_list,
            "recent": list(reversed(my_matches[-30:])),
        }

    def perf_json(self) -> dict:
        """读取 runs_az/<run>/log.jsonl 与 pfsp_state.json，输出训练速度与性能趋势监控数据。"""
        log_p = self.run_dir / "log.jsonl"
        by_iter: dict[int, dict] = {}
        last_games_per_iter = 8
        prev_games = None
        if log_p.exists():
            try:
                for line in open(log_p):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    ev = r.get("event")
                    if ev == "start":
                        gpi = r.get("args", {}).get("games_per_iter")
                        if gpi:
                            last_games_per_iter = int(gpi)
                    elif ev == "iter":
                        it = int(r["iter"])
                        games = int(r.get("games", 0))
                        # 推断本轮新增局数（兼容从 checkpoint 续训）
                        if prev_games is not None and games > prev_games:
                            dg = games - prev_games
                        else:
                            dg = last_games_per_iter
                        prev_games = games
                        iter_s = max(float(r.get("iter_s", 0.0)), 0.1)
                        play_s = max(float(r.get("play_s", 0.0)), 0.1)
                        train_s = float(r.get("train_s", 0.0))
                        infer = int(r.get("infer", 0))
                        hits = int(r.get("cache_hits", 0))
                        by_iter[it] = {
                            "iter": it,
                            "games": games,
                            "delta_games": dg,
                            "gpm": round(dg * 60.0 / iter_s, 1),
                            "gph": round(dg * 3600.0 / iter_s),
                            "sims_per_s": int(r.get("sims_per_s", 0)),
                            "pos_per_s": round(infer / play_s) if play_s > 0.5 else 0,
                            "play_s": round(float(r.get("play_s", 0.0)), 1),
                            "train_s": round(train_s, 1),
                            "iter_s": round(iter_s, 1),
                            "cache_pct": round(100.0 * hits / max(infer + hits, 1), 1),
                            "buffer": int(r.get("buffer", 0)),
                            "ploss": r.get("ploss"),
                            "vloss": r.get("vloss"),
                        }
            except Exception:
                pass
        series = [by_iter[k] for k in sorted(by_iter.keys())]
        # 过滤掉 eval 重叠回收帧（play_s<5s）与纯异常尖峰点，避免把速度曲线 Y 轴拉坏
        clean = [x for x in series if x["iter_s"] >= 2.0 and x["play_s"] >= 5.0]
        latest = clean[-1] if clean else (series[-1] if series else None)
        pfsp = None
        pfsp_p = self.run_dir / "pfsp_state.json"
        if pfsp_p.exists():
            try:
                pfsp = json.loads(pfsp_p.read_text())
            except Exception:
                pass
        return {
            "latest": latest,
            "series": clean[-120:],
            "recent": list(reversed(clean[-30:])),
            "pfsp": pfsp,
        }

    def snapshot_json(self) -> dict:
        with self.lock:
            active = list(self.active)
            relegated = list(self.relegated)
            seasons = list(self.seasons)
            season = self.season
            matches = list(self.matches)
            cur_match = self.current_match
            active_matches = list(self.active_matches)

        all_players = list(dict.fromkeys(active + [r["name"] for r in relegated]))
        elos, cis = fit_elo(all_players, matches)

        # 每位选手统计（总/JP/MING + 单边计时与出场频率）
        stats = {p: {"g": 0, "w": 0, "jp_g": 0, "jp_w": 0, "mg_g": 0, "mg_w": 0,
                     "side_s": 0.0, "side_g": 0, "side_steps": 0, "dur_s": 0.0, "dur_g": 0,
                     "ts": []}
                 for p in all_players}
        h2h = defaultdict(lambda: [0, 0])  # (a, b) -> [a_wins, total]
        for m in matches:
            jp, mg, w = m["jp"], m["ming"], m["winner"]
            if jp in stats:
                st = stats[jp]
                st["g"] += 1
                st["jp_g"] += 1
                if w == "JP":
                    st["w"] += 1
                    st["jp_w"] += 1
                if "dur_s" in m:
                    st["dur_s"] += m["dur_s"]; st["dur_g"] += 1
                if "jp_s" in m and m.get("jp_steps"):
                    st["side_s"] += m["jp_s"]; st["side_steps"] += m["jp_steps"]; st["side_g"] += 1
                if "ts" in m:
                    st["ts"].append(m["ts"])
            if mg in stats:
                st = stats[mg]
                st["g"] += 1
                st["mg_g"] += 1
                if w == "MING":
                    st["w"] += 1
                    st["mg_w"] += 1
                if "dur_s" in m:
                    st["dur_s"] += m["dur_s"]; st["dur_g"] += 1
                if "ming_s" in m and m.get("ming_steps"):
                    st["side_s"] += m["ming_s"]; st["side_steps"] += m["ming_steps"]; st["side_g"] += 1
                if "ts" in m:
                    st["ts"].append(m["ts"])
            if jp in stats and mg in stats:
                h2h[(jp, mg)][1] += 1
                h2h[(mg, jp)][1] += 1
                if w == "JP":
                    h2h[(jp, mg)][0] += 1
                else:
                    h2h[(mg, jp)][0] += 1

        ai_active = [p for p in active if p not in ANCHORS]
        best_ai = max(ai_active, key=lambda p: elos.get(p, -9999.0)) if ai_active else None
        newest_2 = set(sorted(ai_active)[-2:])

        train_info, by_iter = self._read_train_iters()
        standings = []
        for p in active:
            st = stats[p]
            role = "Anchor" if p in ANCHORS else (
                "Bot" if p in self.plugin_bots else (
                    "Champion" if p == best_ai and st["g"] >= 6 else (
                        "Rookie" if (p in newest_2 or st["g"] < 10) else "Active")))
            bio = self._player_bio(p, by_iter)
            avg_side_s = round(st["side_s"] / st["side_g"], 2) if st["side_g"] else None
            avg_step_ms = round(st["side_s"] * 1000.0 / st["side_steps"], 1) if st["side_steps"] else None
            avg_dur_s = round(st["dur_s"] / st["dur_g"], 1) if st["dur_g"] else None
            rts = st["ts"][-15:]
            gaps = [rts[i] - rts[i - 1] for i in range(1, len(rts)) if 0 < rts[i] - rts[i - 1] < 300.0]
            avg_int_s = round(sum(gaps) / len(gaps), 1) if gaps else None
            standings.append({
                "name": p, "elo": elos.get(p, 1000.0), "ci": cis.get(p, 0.0),
                "games": st["g"], "wins": st["w"], "losses": st["g"] - st["w"],
                "wr": round(100.0 * st["w"] / max(st["g"], 1), 1),
                "jp_wr": round(100.0 * st["jp_w"] / max(st["jp_g"], 1), 1) if st["jp_g"] else None,
                "mg_wr": round(100.0 * st["mg_w"] / max(st["mg_g"], 1), 1) if st["mg_g"] else None,
                "role": role,
                "summary": bio["summary"],
                "source": bio["source"],
                "avg_dur_s": avg_dur_s,
                "avg_side_s": avg_side_s,
                "avg_step_ms": avg_step_ms,
                "avg_interval_s": avg_int_s,
            })
        standings.sort(key=lambda x: x["elo"], reverse=True)

        # Elo 随 iter 演化曲线（所有 iter_XXXX 选手）
        elo_curve = []
        for p in sorted(all_players):
            m = re.match(r"iter_(\d+)$", p)
            if m and stats[p]["g"] > 0:
                elo_curve.append({
                    "iter": int(m.group(1)), "name": p,
                    "elo": elos[p], "ci": cis[p], "games": stats[p]["g"],
                    "active": p in active,
                })

        # 交手胜率矩阵（Top 8 活跃 AI + StrongHeuristic）
        top_ai = sorted(ai_active, key=lambda p: elos.get(p, 0.0), reverse=True)[:8]
        mat_players = [ANCHOR_HEUR] + top_ai
        matrix = []
        for a in mat_players:
            row = []
            for b in mat_players:
                if a == b:
                    row.append(None)
                else:
                    w, t = h2h[(a, b)]
                    row.append({"w": w, "t": t, "pct": round(100.0 * w / t, 0) if t > 0 else None})
            matrix.append(row)

        durs = [m["dur_s"] for m in matches[-30:] if "dur_s" in m]
        avg_match_s = round(sum(durs) / len(durs), 1) if durs else None
        # 近期实际吞吐（局/分钟）与选手平均等待间隔
        rec_ts = [m["ts"] for m in matches[-40:] if "ts" in m]
        throughput_gpm = None
        avg_player_interval_s = None
        if len(rec_ts) >= 2:
            # 排除重启断点，仅统计连续区间的吞吐
            dt_list = [rec_ts[i] - rec_ts[i - 1] for i in range(1, len(rec_ts)) if 0 <= rec_ts[i] - rec_ts[i - 1] < 120.0]
            if dt_list:
                sec_per_game = sum(dt_list) / len(dt_list)
                if sec_per_game > 0:
                    throughput_gpm = round(60.0 / sec_per_game, 1)
                    avg_player_interval_s = round(sec_per_game * max(1, len(active) - 1) / 2.0, 1)

        season_matches = sum(1 for m in matches if m.get("season") == season)

        recent = []
        for m in reversed(matches[-25:]):
            recent.append({
                "season": m["season"], "jp": m["jp"], "ming": m["ming"],
                "winner": m["winner"], "reason": _REASON_CN.get(m["reason"], m["reason"]),
                "turn": m["turn"], "morale": m["morale"], "dur_s": m.get("dur_s"),
                "jp_s": m.get("jp_s"), "ming_s": m.get("ming_s"),
            })

        return {
            "season": season,
            "season_matches": season_matches,
            "avg_match_s": avg_match_s,
            "workers": self.workers,
            "active_matches": active_matches,
            "throughput_gpm": throughput_gpm,
            "avg_player_interval_s": avg_player_interval_s,
            "max_roster": self.max_roster,
            "active_count": len(active),
            "relegated_count": len(relegated),
            "total_matches": len(matches),
            "current_match": cur_match,
            "best_ai": {"name": best_ai, "elo": elos.get(best_ai, 0.0)} if best_ai else None,
            "standings": standings,
            "elo_curve": elo_curve,
            "matrix_players": mat_players,
            "matrix": matrix,
            "recent": recent,
            "seasons": seasons[-10:],
            "relegated": relegated[-15:],
            "train": train_info,
        }


# ---------------- Web Dashboard HTML ----------------
DASHBOARD_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>碧蹄馆 · AlphaZero Elo 联赛直播看板</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --cyan:#39c5cf; --gold:#f0b429; --green:#3fb950; --red:#f85149; }
  * { box-sizing:border-box; }
  body { margin:0; padding:18px 22px; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Helvetica Neue",sans-serif; }
  h1 { margin:0 0 6px; font-size:22px; display:flex; align-items:center; gap:12px; }
  .sub { color:var(--muted); font-size:13px; margin-bottom:16px; }
  .live-dot { width:10px; height:10px; border-radius:50%; background:var(--green); display:inline-block; box-shadow:0 0 8px var(--green); }
  .kpis { display:grid; grid-template-columns:repeat(6, 1fr); gap:12px; margin-bottom:16px; }
  .kpi { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }
  .kpi .lbl { font-size:12px; color:var(--muted); }
  .kpi .val { font-size:22px; font-weight:700; margin-top:4px; }
  .kpi .subv { font-size:12px; color:var(--muted); margin-top:2px; }
  .grid2 { display:grid; grid-template-columns:1.15fr 1fr; gap:14px; margin-bottom:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }
  .card h2 { margin:0 0 10px; font-size:15px; color:#c9d1d9; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { padding:6px 8px; border-bottom:1px solid #21262d; text-align:left; }
  th { color:var(--muted); font-weight:600; font-size:12px; }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .badge { padding:2px 7px; border-radius:99px; font-size:11px; font-weight:600; }
  .b-Champion { background:rgba(240,180,41,0.2); color:var(--gold); }
  .b-Anchor { background:rgba(57,197,207,0.18); color:var(--cyan); }
  .b-Rookie { background:rgba(63,185,80,0.18); color:var(--green); }
  .b-Active { background:rgba(139,148,158,0.18); color:#c9d1d9; }
  .b-Bot { background:rgba(163,113,247,0.22); color:#d2a8ff; }
  .b-Relegated { background:rgba(248,81,73,0.18); color:var(--red); }
  .plink { color:var(--text); text-decoration:none; cursor:pointer; border-bottom:1px dashed #484f58; }
  .plink:hover { color:var(--cyan); border-bottom-color:var(--cyan); }
  #hover-tip { position:fixed; display:none; z-index:99; max-width:340px; background:#1c2128; border:1px solid #444c56; border-radius:10px; padding:10px 13px; box-shadow:0 8px 24px rgba(0,0,0,0.55); pointer-events:none; font-size:12.5px; line-height:1.5; }
  #hover-tip .ht-title { font-weight:700; font-size:14px; color:var(--gold); margin-bottom:4px; }
  #hover-tip .ht-meta { color:var(--cyan); font-size:12px; margin-top:5px; }
  #hover-tip .ht-hint { color:var(--muted); font-size:11px; margin-top:4px; }
  .btn-back { background:#21262d; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:6px 14px; cursor:pointer; font-size:13px; }
  .btn-back:hover { border-color:var(--cyan); color:var(--cyan); }
  .nav-tabs { display:flex; gap:8px; margin-left:auto; }
  .nav-tab { background:#21262d; color:#c9d1d9; border:1px solid var(--border); border-radius:8px; padding:5px 13px; cursor:pointer; font-size:13px; font-weight:600; }
  .nav-tab.active, .nav-tab:hover { border-color:var(--cyan); color:var(--cyan); background:rgba(57,197,207,0.12); }
  .pill { display:inline-block; background:#21262d; border-radius:6px; padding:3px 8px; margin:2px 4px 2px 0; font-size:12px; }
  .mat-cell { text-align:center; font-size:12px; border-radius:4px; font-variant-numeric:tabular-nums; }
  .feed { max-height:260px; overflow-y:auto; font-size:12.5px; }
  .feed-row { padding:5px 0; border-bottom:1px solid #21262d; display:flex; justify-content:space-between; }
  .jp-win { color:#ff7b72; font-weight:600; }
  .mg-win { color:#f0b429; font-weight:600; }
  svg { width:100%; height:240px; display:block; }
</style>
</head>
<body>
  <h1>
    <span class="live-dot"></span> 碧蹄馆 · AlphaZero Elo 联赛直播看板
    <div class="nav-tabs">
      <button class="nav-tab active" id="tab-main" onclick="openMain()">🏆 联赛总览</button>
      <button class="nav-tab" id="tab-perf" onclick="openPerf()">⚡ 训练速度监控</button>
    </div>
  </h1>
  <div class="sub" id="subtitle">连接中…</div>

  <div id="hover-tip"></div>
  <div id="main-view">
  <div class="kpis">
    <div class="kpi"><div class="lbl">训练进度</div><div class="val" id="k-iter">-</div><div class="subv" id="k-tgames">-</div></div>
    <div class="kpi"><div class="lbl">训练 Loss (P / V)</div><div class="val" id="k-loss">-</div><div class="subv" id="k-jpwr">-</div></div>
    <div class="kpi"><div class="lbl">最强 AI Elo</div><div class="val" style="color:var(--gold)" id="k-best">-</div><div class="subv">锚点 StrongHeuristic = 1000</div></div>
    <div class="kpi"><div class="lbl">联赛赛季 / 活跃席位</div><div class="val" id="k-season">-</div><div class="subv" id="k-releg">-</div></div>
    <div class="kpi"><div class="lbl">联赛总对局</div><div class="val" style="color:var(--cyan)" id="k-matches">-</div><div class="subv" id="k-cur">-</div></div>
    <div class="kpi"><div class="lbl">最新强启发式考评</div><div class="val" id="k-eval">-</div><div class="subv" id="k-eval-side">-</div></div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>Elo 随训练迭代演化曲线（金线 = StrongHeuristic 1000）</h2>
      <svg id="elo-svg" viewBox="0 0 640 240"></svg>
    </div>
    <div class="card">
      <h2>Top 选手交手胜率矩阵（行 vs 列 · 专抓原地打转/遗忘）</h2>
      <div style="overflow-x:auto"><table id="mat-tbl"></table></div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>实时 Elo 天梯积分榜（成对交换先后手）</h2>
      <div style="max-height:340px; overflow-y:auto">
        <table>
          <thead><tr><th>#</th><th>选手</th><th class="num">Elo (±95%CI)</th><th class="num">场次</th><th class="num">胜率</th><th class="num">执日%</th><th class="num">执明%</th><th class="num">单边/单步</th><th>状态</th></tr></thead>
          <tbody id="standings-body"></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h2>实时战报 & 赛季淘汰记录</h2>
      <div class="feed" id="recent-feed"></div>
      <h2 style="margin-top:12px">已淘汰 / 赛季历史</h2>
      <div class="feed" style="max-height:110px" id="season-feed"></div>
    </div>
  </div>
  </div><!-- end main-view -->

  <div id="detail-view" style="display:none">
    <div style="margin-bottom:14px; display:flex; align-items:center; gap:14px;">
      <button class="btn-back" onclick="closePlayer()">← 返回联赛总览</button>
      <span id="d-title" style="font-size:20px; font-weight:700"></span>
      <span id="d-badge"></span>
      <span id="d-source" style="color:var(--muted); font-size:12px"></span>
    </div>
    <div class="card" style="margin-bottom:14px">
      <h2>选手概述</h2>
      <div id="d-desc" style="font-size:13.5px; line-height:1.65; color:#c9d1d9"></div>
    </div>
    <div class="kpis" style="grid-template-columns:repeat(4, 1fr)">
      <div class="kpi"><div class="lbl">当前 Elo (±95%CI)</div><div class="val" style="color:var(--gold)" id="d-elo">-</div><div class="subv" id="d-status">-</div></div>
      <div class="kpi"><div class="lbl">总战绩</div><div class="val" id="d-total">-</div><div class="subv" id="d-wr">-</div></div>
      <div class="kpi"><div class="lbl">执日军 (JP)</div><div class="val" style="color:#ff7b72" id="d-jp">-</div><div class="subv" id="d-jp-sub">-</div></div>
      <div class="kpi"><div class="lbl">执明军 (MING)</div><div class="val" style="color:var(--gold)" id="d-mg">-</div><div class="subv" id="d-mg-sub">-</div></div>
    </div>
    <div class="kpis" style="grid-template-columns:repeat(4, 1fr); margin-bottom:14px">
      <div class="kpi"><div class="lbl">单边场均耗时 (日 / 明)</div><div class="val" style="color:var(--cyan)" id="d-side-s">-</div><div class="subv" id="d-side-sub">-</div></div>
      <div class="kpi"><div class="lbl">单步思考延迟 (均 / 峰)</div><div class="val" style="color:var(--gold)" id="d-step-ms">-</div><div class="subv" id="d-step-sub">-</div></div>
      <div class="kpi"><div class="lbl">单边步数 / 场均总耗时</div><div class="val" id="d-perf">-</div><div class="subv" id="d-timed-n">-</div></div>
      <div class="kpi"><div class="lbl">近期出场频率</div><div class="val" id="d-interval">-</div><div class="subv">最近 20 场平均间隔</div></div>
    </div>
    <div class="grid2">
      <div class="card">
        <h2>胜因 / 败因分布</h2>
        <div style="margin-bottom:8px"><span style="color:var(--green);font-weight:600">胜因：</span><span id="d-win-r"></span></div>
        <div><span style="color:var(--red);font-weight:600">败因：</span><span id="d-loss-r"></span></div>
        <h2 style="margin-top:16px">历史交手明细</h2>
        <div style="max-height:280px; overflow-y:auto">
          <table>
            <thead><tr><th>对手</th><th class="num">对手Elo</th><th class="num">胜/场</th><th class="num">胜率</th><th class="num">执日</th><th class="num">执明</th><th class="num">均时长</th><th class="num">己方耗</th></tr></thead>
            <tbody id="d-vs-body"></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2>最近 30 场对局记录</h2>
        <div class="feed" style="max-height:380px" id="d-recent"></div>
      </div>
    </div>
  </div>

  <div id="perf-view" style="display:none">
    <div class="kpis" style="grid-template-columns:repeat(5, 1fr)">
      <div class="kpi"><div class="lbl">最新产出速度</div><div class="val" style="color:var(--green)" id="p-gpm">-</div><div class="subv" id="p-gph">-</div></div>
      <div class="kpi"><div class="lbl">MCTS 搜索吞吐</div><div class="val" style="color:var(--cyan)" id="p-sims">-</div><div class="subv" id="p-pos">-</div></div>
      <div class="kpi"><div class="lbl">最新单轮耗时</div><div class="val" style="color:var(--gold)" id="p-iters">-</div><div class="subv" id="p-split">-</div></div>
      <div class="kpi"><div class="lbl">MCTS 缓存命中率</div><div class="val" id="p-cache">-</div><div class="subv" id="p-buf">-</div></div>
      <div class="kpi"><div class="lbl">最新 Loss (P / V)</div><div class="val" id="p-loss">-</div><div class="subv" id="p-iter-lbl">-</div></div>
    </div>
    <div class="grid2">
      <div class="card">
        <h2>MCTS 搜索吞吐趋势（sims/s 随 iter 演化）</h2>
        <svg id="perf-sims-svg" viewBox="0 0 640 240"></svg>
      </div>
      <div class="card">
        <h2>自博弈产出速度趋势（局/分钟 随 iter 演化）</h2>
        <svg id="perf-gpm-svg" viewBox="0 0 640 240"></svg>
      </div>
    </div>
    <div class="grid2">
      <div class="card">
        <h2>最近 30 轮训练速度明细</h2>
        <div style="max-height:360px; overflow-y:auto">
          <table>
            <thead><tr><th>iter</th><th class="num">局数</th><th class="num">局/分</th><th class="num">sims/s</th><th class="num">pos/s</th><th class="num">play_s</th><th class="num">train_s</th><th class="num">命中%</th><th class="num">ploss</th><th class="num">vloss</th></tr></thead>
            <tbody id="p-tbl-body"></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2>当前 PFSP 梯度陪练权重分布</h2>
        <div class="sub" id="p-pfsp-sub" style="margin-bottom:8px">-</div>
        <div style="max-height:330px; overflow-y:auto">
          <table>
            <thead><tr><th>陪练对手</th><th class="num">联赛 Elo</th><th class="num">抽样权重</th></tr></thead>
            <tbody id="p-pfsp-body"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

<script>
let _standingsMap = {};
let _activePlayer = null;
let _activeTab = 'main';

function showTip(ev, name) {
  const s = _standingsMap[name];
  if (!s) return;
  const tip = document.getElementById('hover-tip');
  const timingStr = (s.avg_side_s != null ? `单边 ${s.avg_side_s}s (${s.avg_step_ms}ms/步)` : (s.avg_dur_s != null ? `场均 ${s.avg_dur_s}s` : '计时采集中'))
    + (s.avg_interval_s != null ? ` · 约 ${s.avg_interval_s}s/场` : '');
  tip.innerHTML = `<div class="ht-title">${s.name} · Elo ${s.elo} (±${s.ci})</div>
    <div>${s.summary || ''}</div>
    <div class="ht-meta">总 ${s.games} 局 (${s.wr}%) | 执日 ${s.jp_wr!=null?s.jp_wr+'%':'-'} | 执明 ${s.mg_wr!=null?s.mg_wr+'%':'-'}</div>
    <div class="ht-meta" style="color:#c9d1d9">耗时：${timingStr}</div>
    <div class="ht-hint">来源：${s.source || '-'} · 点击进入选手详情页</div>`;
  tip.style.display = 'block';
  moveTip(ev);
}
function moveTip(ev) {
  const tip = document.getElementById('hover-tip');
  if (tip.style.display === 'none') return;
  const x = Math.min(window.innerWidth - 360, ev.clientX + 14);
  const y = Math.min(window.innerHeight - 150, ev.clientY + 14);
  tip.style.left = x + 'px';
  tip.style.top = y + 'px';
}
function hideTip() { document.getElementById('hover-tip').style.display = 'none'; }

function _showView(view) {
  _activeTab = view;
  document.getElementById('main-view').style.display = view === 'main' ? 'block' : 'none';
  document.getElementById('detail-view').style.display = view === 'detail' ? 'block' : 'none';
  document.getElementById('perf-view').style.display = view === 'perf' ? 'block' : 'none';
  document.getElementById('tab-main').classList.toggle('active', view === 'main');
  document.getElementById('tab-perf').classList.toggle('active', view === 'perf');
}
function openMain() {
  _activePlayer = null;
  location.hash = '';
  _showView('main');
}
function openPerf() {
  hideTip();
  _activePlayer = null;
  location.hash = 'perf';
  _showView('perf');
  refreshPerf();
}
function openPlayer(name) {
  hideTip();
  _activePlayer = name;
  location.hash = 'player/' + encodeURIComponent(name);
  _showView('detail');
  refreshDetail();
}
function closePlayer() { openMain(); }

function drawLineSvg(svgId, series, key, color, unit) {
  const svg = document.getElementById(svgId);
  if (!series || series.length < 2) {
    svg.innerHTML = '<text x="320" y="120" fill="#8b949e" text-anchor="middle" font-size="14">等待更多迭代数据…</text>';
    return;
  }
  const pad = {l:52, r:18, t:18, b:28}, W = 640, H = 240;
  const xs = series.map(d => d.iter);
  const ys = series.map(d => d[key]);
  const minX = Math.min(...xs), maxX = Math.max(minX + 1, ...xs);
  const minY = 0, maxY = Math.max(10, Math.ceil(Math.max(...ys) * 1.12));
  const sx = x => pad.l + (x - minX) / (maxX - minX) * (W - pad.l - pad.r);
  const sy = y => H - pad.b - (y - minY) / Math.max(1, maxY - minY) * (H - pad.t - pad.b);
  let html = '';
  for (let i = 0; i <= 4; i++) {
    const yv = minY + (maxY - minY) * i / 4;
    const yy = sy(yv);
    html += `<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#21262d" stroke-width="1"/>`;
    html += `<text x="${pad.l-6}" y="${yy+4}" fill="#8b949e" font-size="11" text-anchor="end">${Math.round(yv)}</text>`;
  }
  const pts = series.map(d => `${sx(d.iter)},${sy(d[key])}`).join(' ');
  const area = `${sx(series[0].iter)},${H-pad.b} ${pts} ${sx(series[series.length-1].iter)},${H-pad.b}`;
  html += `<polygon points="${area}" fill="${color}" fill-opacity="0.12"/>`;
  html += `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2.2"/>`;
  const last = series[series.length - 1];
  html += `<circle cx="${sx(last.iter)}" cy="${sy(last[key])}" r="4.5" fill="${color}"><title>iter ${last.iter}: ${last[key]} ${unit}</title></circle>`;
  html += `<text x="${W-pad.r-4}" y="16" fill="${color}" font-size="12" font-weight="700" text-anchor="end">最新: ${last[key]} ${unit} (iter ${last.iter})</text>`;
  svg.innerHTML = html;
}

async function refreshPerf() {
  try {
    const r = await fetch('/api/perf');
    const d = await r.json();
    const l = d.latest;
    if (l) {
      document.getElementById('p-gpm').textContent = `${l.gpm} 局/分`;
      document.getElementById('p-gph').textContent = `约 ${l.gph} 局/小时 · 本轮 ${l.delta_games} 局`;
      document.getElementById('p-sims').textContent = `${l.sims_per_s} sims/s`;
      document.getElementById('p-pos').textContent = `GPU/推理 ${l.pos_per_s} pos/s`;
      document.getElementById('p-iters').textContent = `${l.iter_s}s`;
      document.getElementById('p-split').textContent = `自博弈 ${l.play_s}s · 训练 ${l.train_s}s`;
      document.getElementById('p-cache').textContent = `${l.cache_pct}%`;
      document.getElementById('p-buf').textContent = `Buffer ${l.buffer} / 60000`;
      document.getElementById('p-loss').textContent = l.ploss != null ? `${Number(l.ploss).toFixed(2)} / ${Number(l.vloss).toFixed(3)}` : '-';
      document.getElementById('p-iter-lbl').textContent = `iter ${l.iter} · 累计 ${l.games} 局`;
    }
    drawLineSvg('perf-sims-svg', d.series, 'sims_per_s', '#39c5cf', 'sims/s');
    drawLineSvg('perf-gpm-svg', d.series, 'gpm', '#3fb950', '局/分');
    document.getElementById('p-tbl-body').innerHTML = (d.recent || []).map(x => `<tr>
      <td><b>${x.iter}</b></td>
      <td class="num">${x.delta_games}</td>
      <td class="num" style="color:var(--green);font-weight:600">${x.gpm}</td>
      <td class="num" style="color:var(--cyan);font-weight:600">${x.sims_per_s}</td>
      <td class="num">${x.pos_per_s}</td>
      <td class="num">${x.play_s}s</td>
      <td class="num">${x.train_s}s</td>
      <td class="num">${x.cache_pct}%</td>
      <td class="num">${x.ploss != null ? Number(x.ploss).toFixed(2) : '-'}</td>
      <td class="num">${x.vloss != null ? Number(x.vloss).toFixed(3) : '-'}</td>
    </tr>`).join('');
    if (d.pfsp) {
      document.getElementById('p-pfsp-sub').textContent = `当前基准 AI Elo: ${d.pfsp.ai_elo} · 陪练比例 ${Math.round((d.pfsp.opp_prob||0)*100)}% · 共 ${(d.pfsp.pool||[]).length} 位对手`;
      document.getElementById('p-pfsp-body').innerHTML = (d.pfsp.pool || []).slice(0, 15).map(p => `<tr>
        <td><a class="plink" onclick="openPlayer('${p.name}')">${p.name}</a></td>
        <td class="num">${p.elo}</td>
        <td class="num"><b>${(p.prob*100).toFixed(1)}%</b></td>
      </tr>`).join('');
    }
  } catch (e) {}
}
async function refreshDetail() {
  if (!_activePlayer) return;
  try {
    const r = await fetch('/api/player/' + encodeURIComponent(_activePlayer));
    const d = await r.json();
    document.getElementById('d-title').textContent = d.name;
    document.getElementById('d-badge').innerHTML = `<span class="badge b-${d.role}">${d.role}</span>`;
    document.getElementById('d-source').textContent = d.bio.source || '';
    document.getElementById('d-desc').textContent = d.bio.desc || d.bio.summary || '';
    document.getElementById('d-elo').textContent = `${d.elo} ±${d.ci}`;
    document.getElementById('d-status').textContent = d.active ? '当前活跃在榜' : `已于第 ${d.relegated_season} 赛季淘汰`;
    document.getElementById('d-total').textContent = `${d.wins}胜 ${d.losses}负`;
    document.getElementById('d-wr').textContent = `共 ${d.games} 局 · 胜率 ${d.wr}%`;
    document.getElementById('d-jp').textContent = d.jp.wr != null ? d.jp.wr + '%' : '-';
    document.getElementById('d-jp-sub').textContent = `${d.jp.w}胜 / ${d.jp.g}局`;
    document.getElementById('d-mg').textContent = d.ming.wr != null ? d.ming.wr + '%' : '-';
    document.getElementById('d-mg-sub').textContent = `${d.ming.w}胜 / ${d.ming.g}局`;
    const tm = d.timing || {};
    document.getElementById('d-side-s').textContent = tm.avg_side_s != null ? `${tm.avg_side_s}s` : '采集中…';
    document.getElementById('d-side-sub').textContent = `执日 ${tm.jp_avg_side_s ?? '-'}s · 执明 ${tm.ming_avg_side_s ?? '-'}s`;
    document.getElementById('d-step-ms').textContent = tm.avg_step_ms != null ? `${tm.avg_step_ms} ms` : '采集中…';
    document.getElementById('d-step-sub').textContent = tm.avg_max_step_ms != null ? `场均峰 ${tm.avg_max_step_ms}ms · 最高 ${tm.max_step_ms}ms` : '等待新对局完成单步计时';
    document.getElementById('d-perf').textContent = `${tm.avg_my_steps ?? d.avg_steps ?? '-'} 步 / ${tm.avg_match_s ?? '-'}s`;
    document.getElementById('d-timed-n').textContent = `单边计时样本 ${tm.timed_games ?? 0} 局 · 总对局均 ${d.avg_steps ?? '-'} 步`;
    document.getElementById('d-interval').textContent = tm.avg_interval_s != null ? `${tm.avg_interval_s}s / 场` : '-';
    document.getElementById('d-win-r').innerHTML = d.win_reasons.map(([k,v]) => `<span class="pill">${k}: <b>${v}</b></span>`).join('') || '-';
    document.getElementById('d-loss-r').innerHTML = d.loss_reasons.map(([k,v]) => `<span class="pill">${k}: <b>${v}</b></span>`).join('') || '-';
    document.getElementById('d-vs-body').innerHTML = d.vs.map(v => `<tr>
      <td><a class="plink" onclick="openPlayer('${v.opp}')">${v.opp}</a></td>
      <td class="num">${v.opp_elo}</td>
      <td class="num">${v.w}/${v.g}</td>
      <td class="num"><b>${v.wr}%</b></td>
      <td class="num">${v.jp_w}/${v.jp_g}</td>
      <td class="num">${v.mg_w}/${v.mg_g}</td>
      <td class="num">${v.avg_dur_s != null ? v.avg_dur_s+'s' : '-'}</td>
      <td class="num">${v.avg_my_s != null ? v.avg_my_s+'s' : '-'}</td>
    </tr>`).join('') || '<tr><td colspan="8" style="color:var(--muted)">暂无对局</td></tr>';
    document.getElementById('d-recent').innerHTML = d.recent.map(m => {
      const tInfo = m.my_s != null
        ? `己${m.my_s}s(${m.my_step_ms}ms/步) / 总${m.dur_s}s`
        : (m.dur_s != null ? `总${m.dur_s}s` : '');
      return `<div class="feed-row">
        <span>[S${m.season}] 执${m.side==='JP'?'日':'明'} vs <a class="plink" onclick="openPlayer('${m.opp}')">${m.opp}</a></span>
        <span style="color:${m.won?'var(--green)':'var(--red)'};font-weight:600">${m.won?'胜':'负'} · ${m.reason} (T${m.turn}${tInfo ? ' · '+tInfo : ''})</span>
      </div>`;
    }).join('') || '<div style="color:var(--muted)">暂无对局</div>';
  } catch (e) {}
}
window.addEventListener('hashchange', () => {
  if (location.hash.startsWith('#player/')) {
    const nm = decodeURIComponent(location.hash.slice(8));
    if (nm !== _activePlayer) openPlayer(nm);
  } else if (location.hash === '#perf') {
    if (_activeTab !== 'perf') openPerf();
  } else if (_activeTab !== 'main') {
    openMain();
  }
});
function drawChart(curve) {
  const svg = document.getElementById('elo-svg');
  if (!curve || curve.length === 0) {
    svg.innerHTML = '<text x="320" y="120" fill="#8b949e" text-anchor="middle" font-size="14">等待首批快照完赛出分…</text>';
    return;
  }
  const pad = {l:48, r:20, t:18, b:30}, W = 640, H = 240;
  const xs = curve.map(d => d.iter);
  const ys = curve.map(d => d.elo).concat([1000]);
  const minX = Math.min(...xs), maxX = Math.max(minX + 1, ...xs);
  const minY = Math.floor((Math.min(...ys) - 80) / 50) * 50;
  const maxY = Math.ceil((Math.max(...ys) + 80) / 50) * 50;
  const sx = x => pad.l + (x - minX) / (maxX - minX) * (W - pad.l - pad.r);
  const sy = y => H - pad.b - (y - minY) / Math.max(1, maxY - minY) * (H - pad.t - pad.b);

  let html = '';
  for (let i = 0; i <= 4; i++) {
    const yv = minY + (maxY - minY) * i / 4;
    const yy = sy(yv);
    html += `<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#21262d" stroke-width="1"/>`;
    html += `<text x="${pad.l-6}" y="${yy+4}" fill="#8b949e" font-size="11" text-anchor="end">${Math.round(yv)}</text>`;
  }
  // 1000 基准线
  const y1000 = sy(1000);
  html += `<line x1="${pad.l}" y1="${y1000}" x2="${W-pad.r}" y2="${y1000}" stroke="#f0b429" stroke-dasharray="5,4" stroke-width="1.5"/>`;
  html += `<text x="${W-pad.r-4}" y="${y1000-5}" fill="#f0b429" font-size="11" text-anchor="end">StrongHeuristic (1000)</text>`;

  // 折线 + 点
  const pts = curve.map(d => `${sx(d.iter)},${sy(d.elo)}`).join(' ');
  html += `<polyline points="${pts}" fill="none" stroke="#39c5cf" stroke-width="2.5"/>`;
  curve.forEach(d => {
    const cx = sx(d.iter), cy = sy(d.elo);
    const col = d.active ? '#39c5cf' : '#6e7681';
    html += `<circle cx="${cx}" cy="${cy}" r="4.5" fill="${col}"><title>${d.name}: Elo ${d.elo} ±${d.ci} (${d.games}局)</title></circle>`;
    html += `<text x="${cx}" y="${H-10}" fill="#8b949e" font-size="10" text-anchor="middle">${d.iter}</text>`;
  });
  svg.innerHTML = html;
}

function renderMatrix(players, mat) {
  const tbl = document.getElementById('mat-tbl');
  if (!players || !players.length) { tbl.innerHTML = ''; return; }
  let h = '<thead><tr><th>行 \\ 列</th>' + players.map(p => `<th style="text-align:center">${p.replace('StrongHeuristic','强启发').replace('iter_','i')}</th>`).join('') + '</tr></thead><tbody>';
  for (let i = 0; i < players.length; i++) {
    h += `<tr><td style="font-weight:600">${players[i].replace('StrongHeuristic','强启发')}</td>`;
    for (let j = 0; j < players.length; j++) {
      const c = mat[i][j];
      if (!c) { h += '<td class="mat-cell" style="color:#484f58">—</td>'; continue; }
      if (c.t === 0) { h += '<td class="mat-cell" style="color:#484f58">·</td>'; continue; }
      const bg = c.pct >= 60 ? 'rgba(63,185,80,0.28)' : (c.pct <= 40 ? 'rgba(248,81,73,0.28)' : 'rgba(139,148,158,0.16)');
      h += `<td class="mat-cell" style="background:${bg}" title="${c.w}/${c.t}">${c.pct}%</td>`;
    }
    h += '</tr>';
  }
  tbl.innerHTML = h + '</tbody>';
}

async function refresh() {
  try {
    const r = await fetch('/api/state');
    const d = await r.json();
    const t = d.train;
    const tp = d.throughput_gpm != null ? ` · 吞吐 ${d.throughput_gpm} 局/分 (人均 ${d.avg_player_interval_s ?? '-'}s/场)` : '';
    document.getElementById('subtitle').textContent = `自动刷新 (4s) · ${d.workers||1} 进程并行${tp} · 进行中: ${d.current_match}`;
    document.getElementById('k-iter').textContent = `iter ${t.iter}`;
    document.getElementById('k-tgames').textContent = `累计 ${t.games} 局` + (t.avg_iter_s != null ? ` · 均 ${t.avg_iter_s}s/轮 (${t.avg_sims_s} sims/s)` : '');
    document.getElementById('k-loss').textContent = t.ploss != null ? `${t.ploss.toFixed(2)} / ${t.vloss.toFixed(3)}` : '-';
    document.getElementById('k-jpwr').textContent = t.jp_wr != null ? `自博弈日军胜率 ${(t.jp_wr*100).toFixed(1)}%` : '-';
    document.getElementById('k-best').textContent = d.best_ai ? `${d.best_ai.elo} (${d.best_ai.name})` : '-';
    document.getElementById('k-season').textContent = `S${d.season} · ${d.active_count}/${d.max_roster}`;
    document.getElementById('k-releg').textContent = `本季 ${d.season_matches} 局 · 满${d.max_roster}席淘汰 · 已汰 ${d.relegated_count}`;
    document.getElementById('k-matches').textContent = `${d.total_matches} 局`;
    document.getElementById('k-cur').textContent = (d.throughput_gpm != null ? `${d.throughput_gpm}局/分 · ` : '') + (d.avg_match_s != null ? `均${d.avg_match_s}s/局 · ` : '') + `${d.workers||1}进程并行`;
    if (t.evals && t.evals.length) {
      const le = t.evals[t.evals.length - 1];
      document.getElementById('k-eval').textContent = `${le.vs_heuristic} (i${le.iter})`;
      document.getElementById('k-eval-side').textContent = `JP ${le.by_side.JP||'-'} | MING ${le.by_side.MING||'-'} | 裸网 ${le.greedy||'-'}`;
    }

    drawChart(d.elo_curve);
    renderMatrix(d.matrix_players, d.matrix);

    _standingsMap = {};
    d.standings.forEach(s => { _standingsMap[s.name] = s; });
    const sb = document.getElementById('standings-body');
    sb.innerHTML = d.standings.map((s, i) => `<tr>
      <td>${i+1}</td>
      <td style="font-weight:600"><a class="plink" onclick="openPlayer('${s.name}')" onmouseenter="showTip(event,'${s.name}')" onmousemove="moveTip(event)" onmouseleave="hideTip()">${s.name}</a></td>
      <td class="num"><b>${s.elo}</b> <span style="color:var(--muted);font-size:11px">±${s.ci}</span></td>
      <td class="num">${s.games}</td>
      <td class="num">${s.wr}%</td>
      <td class="num">${s.jp_wr != null ? s.jp_wr+'%' : '-'}</td>
      <td class="num">${s.mg_wr != null ? s.mg_wr+'%' : '-'}</td>
      <td class="num" style="font-size:11.5px;color:var(--muted)">${s.avg_side_s != null ? s.avg_side_s+'s / '+s.avg_step_ms+'ms' : (s.avg_dur_s != null ? '~'+s.avg_dur_s+'s' : '-')}</td>
      <td><span class="badge b-${s.role}">${s.role}</span></td>
    </tr>`).join('');

    const rf = document.getElementById('recent-feed');
    rf.innerHTML = d.recent.map(m => {
      const sideT = (m.jp_s != null && m.ming_s != null) ? `日${m.jp_s}s/明${m.ming_s}s` : (m.dur_s!=null ? m.dur_s+'s' : '');
      return `<div class="feed-row">
        <span>[S${m.season}] <b>${m.jp}</b>(日) vs <b>${m.ming}</b>(明)</span>
        <span class="${m.winner==='JP'?'jp-win':'mg-win'}">${m.winner==='JP'?'日胜':'明胜'} · ${m.reason} (T${m.turn}${sideT ? ' · '+sideT : ''})</span>
      </div>`;
    }).join('') || '<div style="color:#8b949e">正在进行首组对局…</div>';

    const sf = document.getElementById('season-feed');
    sf.innerHTML = d.seasons.slice().reverse().map(s => `<div class="feed-row">
      <span>第 ${s.season} 赛季棋王：<b>${s.champion}</b> (${s.champion_elo})</span>
      <span style="color:var(--muted)">淘汰 ${s.relegated.map(x=>x.name).join(', ')}</span>
    </div>`).join('') || '<div style="color:#8b949e">尚在第 1 赛季（满 32 席触发首轮赛季淘汰）</div>';
  } catch (e) {}
}
refresh();
if (location.hash.startsWith('#player/')) openPlayer(decodeURIComponent(location.hash.slice(8)));
else if (location.hash === '#perf') openPerf();
setInterval(() => { refresh(); if (_activePlayer) refreshDetail(); if (_activeTab === 'perf') refreshPerf(); }, 4000);
</script>
</body>
</html>
"""


def start_web(engine: LeagueEngine, port: int):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            from urllib.parse import unquote
            if self.path == "/api/state":
                body = json.dumps(engine.snapshot_json(), ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/perf":
                body = json.dumps(engine.perf_json(), ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/api/player/"):
                name = unquote(self.path[len("/api/player/"):])
                body = json.dumps(engine.player_detail_json(name), ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    print(f"[league] Elo 直播看板已启动：http://127.0.0.1:{port}/", flush=True)
    return srv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs_az" / "v2"))
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--sims", type=int, default=48, help="联赛每步 MCTS 模拟数")
    ap.add_argument("--deep-sims", type=int, default=192, help="深度搜索版快照每步 MCTS 模拟数（0=关闭）")
    ap.add_argument("--deep-every", type=int, default=9, help="每 N 轮快照额外派出一个深度搜索版参赛")
    ap.add_argument("--max-roster", type=int, default=32, help="联赛最大席位（含锚点）")
    ap.add_argument("--snapshot-every", type=int, default=20, help="自动收割快照间隔")
    ap.add_argument("--workers", type=int, default=3, help="并行对局进程数（纯Python脚本/NN均可真并行）")
    args = ap.parse_args()

    try:
        os.nice(10)  # 低优先级，不抢训练主任务 CPU
    except Exception:
        pass
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)

    engine = LeagueEngine(Path(args.run), sims=args.sims,
                          max_roster=args.max_roster,
                          snapshot_every=args.snapshot_every,
                          workers=args.workers,
                          deep_sims=args.deep_sims,
                          deep_every=args.deep_every)
    start_web(engine, args.port)
    engine.run_forever()


if __name__ == "__main__":
    main()
