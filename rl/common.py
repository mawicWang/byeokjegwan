"""碧蹄馆 · RL / 联赛 / 蒸馏 / 回放共用基础设施模块。

统一管理所有跨脚本复用的底层组件，避免在 az_train / az_distill / az_league / az_replay 中重复实现：
- REASON_CN: 胜负原因中文映射表
- pick_device / cpu_state_dict: 统一设备选择（MPS/CPU）与安全 CPU 权重导出
- atomic_torch_save / atomic_json_save: 原子写盘（.tmp + os.replace），防止并发读到半截文件
- scan_bot_plugins / load_bot_factory: 统一扫描与按 mtime 热缓存加载 rl/bots/*.py 算法选手
- fetch_league_state: 统一拉取联赛看板实时状态与 Elo
"""
from __future__ import annotations

import importlib.util
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
BOTS_DIR = ROOT / "rl" / "bots"

REASON_CN: dict[str, str] = {
    "morale_below_1": "战意<1",
    "morale_above_8": "战意>8",
    "takakage_dead": "隆景阵亡",
    "ukita_dead": "宇喜多阵亡",
    "lirusong_dead": "李如松阵亡",
    "turn8_track": "T8战意轨",
}

REASON_CN_LONG: dict[str, str] = {
    "morale_below_1": "日军战意跌破1",
    "morale_above_8": "日军战意超过8",
    "takakage_dead": "小早川隆景阵亡",
    "ukita_dead": "宇喜多秀家阵亡",
    "lirusong_dead": "李如松阵亡",
    "turn8_track": "第8回合战意轨结算",
}

# 按文件 mtime 缓存已加载的外部 Bot 模块：(mtime, BOT_NAME, make_bot, summary, desc)
_BOT_CACHE: dict[str, tuple[float, str, Any, str, str]] = {}


def pick_device(req: str = "auto") -> torch.device:
    """统一训练/蒸馏设备选择（auto 优先 Apple Silicon MPS，否则 CPU）。"""
    if req == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def cpu_state_dict(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    """安全导出 CPU state_dict，避免保存 MPS tensor 导致跨进程加载失败。"""
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, p)


def atomic_json_save(obj: Any, path: str | Path, indent: int | None = 2) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".tmp"
    Path(tmp).write_text(json.dumps(obj, ensure_ascii=False, indent=indent))
    os.replace(tmp, p)


def _load_plugin_entry(bot_file: str | Path) -> tuple[str, Any, str, str] | None:
    p = Path(bot_file)
    if not p.exists():
        return None
    key = str(p.resolve())
    mtime = p.stat().st_mtime
    cached = _BOT_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1], cached[2], cached[3], cached[4]

    mod_name = f"bjg_plugin_{p.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, p)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    bname = getattr(mod, "BOT_NAME", None)
    factory = getattr(mod, "make_bot", None)
    if not bname or not callable(factory):
        return None
    raw_desc = (getattr(mod, "BOT_DESC", None) or (mod.__doc__ or "")).strip()
    summary = raw_desc.splitlines()[0].strip() if raw_desc else f"外部算法选手插件（{p.name}）"
    desc = raw_desc or summary
    _BOT_CACHE[key] = (mtime, bname, factory, summary[:120], desc)
    return bname, factory, summary[:120], desc


def load_bot_factory(bot_file: str | Path):
    """按 mtime 缓存加载单个 rl/bots/*.py 的 make_bot(player_id, seed) 工厂函数。"""
    entry = _load_plugin_entry(bot_file)
    if entry is None:
        raise ValueError(f"无效的 Bot 插件文件: {bot_file}")
    return entry[1]


def scan_bot_plugins(bots_dir: Path | None = None) -> list[dict[str, Any]]:
    """扫描 rl/bots/*.py（跳过 _*.py），返回所有有效算法选手元信息列表。"""
    bdir = bots_dir or BOTS_DIR
    if not bdir.exists():
        return []
    out = []
    for bp in sorted(bdir.glob("*.py")):
        if bp.name.startswith("_"):
            continue
        try:
            entry = _load_plugin_entry(bp)
            if entry is None:
                continue
            bname, factory, summary, desc = entry
            out.append({
                "name": bname,
                "factory": factory,
                "path": bp,
                "rel_file": f"rl/bots/{bp.name}",
                "summary": summary,
                "desc": desc,
            })
        except Exception as e:
            print(f"[common] 加载插件 {bp.name} 失败: {e}", flush=True)
    return out


def fetch_league_state(league_url: str = "http://127.0.0.1:8050/api/state",
                       timeout: float = 3.0) -> dict | None:
    """拉取联赛实时状态 JSON（失败或超时返回 None）。"""
    try:
        with urllib.request.urlopen(league_url, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except Exception:
        return None
