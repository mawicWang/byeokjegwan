#!/usr/bin/env python3
"""碧蹄馆 · AlphaGo 式顶级老师监督蒸馏（Teacher Distillation -> AlphaZero 热启动）。

原理：
- 从联赛 Top-K 强力算法 Bot（如 MiaosuanRegimeAI / SPSAEvolvedKing / AsymKing_v1 / FortressStar 等）
  用多进程并行高速生成数百局大师对局（~50,000+ 高质量状态-动作-胜负样本，仅需 3~4 分钟）。
- 在 Apple Silicon MPS GPU（若可用）上对 BjgNet 做监督蒸馏：
  - Policy 头：在合法动作集合上做带 Label Smoothing (ε=0.08) 的 Masked 交叉熵
    （既学会顶级老师的战术直觉，又保留熵供后续 MCTS 探索，绝不坍缩成死板 one-hot）。
  - Value 头：拟合最终真实胜负 z ∈ {+1, -1} 的 MSE。
- 蒸馏完成后输出可直接被 az_train.py --resume 加载的检查点（清空旧低质 buffer，重置优化器）
  并同步输出一个联赛快照，立刻在 http://127.0.0.1:8050/ 验证真实 Elo 跃升。

用法：
  PYTHONPATH= .venv/bin/python -u rl/az_distill.py --games 600 --workers 8 --epochs 6
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import multiprocessing as mp
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

from rl.bjg_env import N_ACTIONS  # noqa: E402
from rl.bjg_net import BjgNet, obs_batch_to_tensors  # noqa: E402
from rl.bjg_spiel import load_game  # noqa: E402
from rl.common import (  # noqa: E402
    atomic_torch_save, cpu_state_dict, fetch_league_state,
    load_bot_factory, pick_device, scan_bot_plugins,
)
JP_PID = 0

# ---------------------------------------------------------------- 多进程老师对局生成
_WG = {}


def _gen_init(bot_specs: list[tuple[str, str]]):
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    _WG["game"] = load_game()
    _WG["bots"] = [(name, load_bot_factory(path)) for name, path in bot_specs]


def _gen_one_game(args):
    idx_a, idx_b, seed = args
    rng = np.random.RandomState(seed)
    game = _WG["game"]
    name_a, fac_a = _WG["bots"][idx_a]
    name_b, fac_b = _WG["bots"][idx_b]
    b_jp = fac_a(0, int(rng.randint(1 << 30)))
    b_mg = fac_b(1, int(rng.randint(1 << 30)))
    bots = [b_jp, b_mg]

    state = game.new_initial_state()
    records = []  # (obs, legal_arr, chosen_act, player)
    while not state.is_terminal():
        if state.is_chance_node():
            outs, ps = zip(*state.chance_outcomes())
            a = int(rng.choice(outs, p=ps))
            state.apply_action(a)
            continue
        p = state.current_player()
        legal = state.legal_actions(p)
        obs = np.asarray(state.observation_tensor(p), np.float32)
        a = int(bots[p].step(state))
        if len(legal) > 1:  # 单合法动作（强制唯一解）无策略学习信息，跳过省显存
            records.append((obs, np.asarray(legal, np.int32), a, p))
        state.apply_action(a)

    ret_jp = float(state.returns()[JP_PID])
    out = []
    for obs, legal_arr, act, p in records:
        z = ret_jp if p == JP_PID else -ret_jp
        out.append((obs, legal_arr, act, np.float32(z)))
    return out, ret_jp, name_a, name_b


def select_top_teachers(league_url: str, top_k: int) -> list[tuple[str, str, float]]:
    """从联赛 API 挑选 Elo 最高的 top_k 个外部算法 Bot。"""
    selected = []
    st = fetch_league_state(league_url, timeout=3.0)
    if st is not None:
        for s in st.get("standings", []):
            if s.get("role") != "Bot":
                continue
            src = s.get("source", "")
            p = ROOT / src
            if p.exists():
                selected.append((s["name"], str(p), float(s["elo"])))
            if len(selected) >= top_k:
                break
    if not selected:
        for info in scan_bot_plugins()[:top_k]:
            selected.append((info["name"], str(info["path"]), 1400.0))
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs_az" / "v2"))
    ap.add_argument("--league-url", default="http://127.0.0.1:8050/api/state")
    ap.add_argument("--top-k", type=int, default=8, help="选取联赛 Top-K 强力 Bot 作为老师团")
    ap.add_argument("--games", type=int, default=600, help="生成老师对局总数（成对交换先后手）")
    ap.add_argument("--workers", type=int, default=8, help="并行生成进程数")
    ap.add_argument("--epochs", type=int, default=6, help="监督蒸馏 epoch 数")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--label-smooth", type=float, default=0.08,
                    help="合法动作集合上的标签平滑系数，保留 MCTS 探索熵")
    ap.add_argument("--device", default="auto", help="auto / mps / cpu")
    ap.add_argument("--init-from", default=None,
                    help="在此权重基础上继续蒸馏（默认使用 <run>/checkpoint.pt）")
    ap.add_argument("--snapshot-iter", type=int, default=None,
                    help="输出到联赛 snapshots/ 的版本号（默认 current_iter + 5）")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    run_dir = Path(args.run)
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    torch.manual_seed(args.seed)

    teachers = select_top_teachers(args.league_url, args.top_k)
    print(f"[distill] 选定 {len(teachers)} 位顶级老师：", flush=True)
    for name, path, elo in teachers:
        print(f"  - {name:22s} Elo={elo:6.1f} ({Path(path).name})", flush=True)

    # 1. 多进程高速生成大师对局
    t0 = time.time()
    n_t = len(teachers)
    jobs = []
    n_pairs = args.games // 2
    for _ in range(n_pairs):
        ia = int(rng.randint(n_t))
        ib = int(rng.randint(n_t))
        if n_t > 1 and ib == ia and rng.rand() < 0.7:
            ib = (ia + 1 + int(rng.randint(n_t - 1))) % n_t
        jobs.append((ia, ib, int(rng.randint(1 << 30))))
        jobs.append((ib, ia, int(rng.randint(1 << 30))))

    bot_specs = [(n, p) for n, p, _ in teachers]
    ctx = mp.get_context("spawn")
    all_obs, all_legal, all_act, all_z = [], [], [], []
    jp_wins = 0
    done_games = 0
    print(f"[distill] 启动 {args.workers} 进程生成 {len(jobs)} 局大师对局…", flush=True)
    with ctx.Pool(args.workers, initializer=_gen_init, initargs=(bot_specs,)) as pool:
        for samples, ret_jp, na, nb in pool.imap_unordered(_gen_one_game, jobs, chunksize=4):
            done_games += 1
            jp_wins += int(ret_jp > 0)
            for obs, leg, act, z in samples:
                all_obs.append(obs)
                all_legal.append(leg)
                all_act.append(act)
                all_z.append(z)
            if done_games % 100 == 0 or done_games == len(jobs):
                el = time.time() - t0
                print(f"[distill] 已生成 {done_games}/{len(jobs)} 局 "
                      f"({len(all_obs)} 样本, JP胜率 {100*jp_wins/done_games:.1f}%, {el:.1f}s)", flush=True)

    N = len(all_obs)
    print(f"[distill] 数据生成完成！总计 {N} 条高质量决策样本，耗时 {time.time()-t0:.1f}s", flush=True)

    # 2. 在 MPS/CPU 上做 Masked + Label-Smoothed 监督蒸馏
    device = pick_device(args.device)
    print(f"[distill] 开始监督蒸馏: device={device}, epochs={args.epochs}, batch={args.batch}, "
          f"lr={args.lr}, label_smooth={args.label_smooth}", flush=True)

    net = BjgNet(ch=64, n_blocks=4)
    init_path = Path(args.init_from) if args.init_from else (run_dir / "checkpoint.pt")
    base_iter = 0
    base_stats = {}
    if init_path.exists():
        ck = torch.load(init_path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["net"])
        base_iter = int(ck.get("iter", 0))
        base_stats = ck.get("stats", {})
        print(f"[distill] 已加载基座权重: {init_path} (iter={base_iter})", flush=True)
    net.to(device)

    # 划分 95% 训练 / 5% 验证，监控 top-1 准确率与过拟合
    perm = rng.permutation(N)
    n_val = max(512, int(N * 0.05))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.1)
    eps = args.label_smooth

    def make_batch(idxs):
        B = len(idxs)
        board, glob = obs_batch_to_tensors([all_obs[i] for i in idxs])
        legal_mask = torch.zeros((B, N_ACTIONS), dtype=torch.bool)
        target = torch.zeros((B, N_ACTIONS), dtype=torch.float32)
        acts = torch.empty(B, dtype=torch.long)
        vals = torch.empty(B, dtype=torch.float32)
        for b, i in enumerate(idxs):
            leg = all_legal[i]
            act = all_act[i]
            legal_mask[b, leg] = True
            k = len(leg)
            if k > 1 and eps > 0:
                target[b, leg] = eps / k
                target[b, act] += (1.0 - eps)
            else:
                target[b, act] = 1.0
            acts[b] = act
            vals[b] = float(all_z[i])
        return (board.to(device), glob.to(device), legal_mask.to(device),
                target.to(device), acts.to(device), vals.to(device))

    t_tr0 = time.time()
    for ep in range(1, args.epochs + 1):
        net.train()
        rng.shuffle(tr_idx)
        tr_pl = tr_vl = tr_acc = 0.0
        n_batches = 0
        for s in range(0, len(tr_idx), args.batch):
            b_idx = tr_idx[s:s + args.batch]
            if len(b_idx) < 16:
                continue
            board, glob, legal_mask, target, acts, vals = make_batch(b_idx)
            logits, value = net(board, glob)
            masked_logits = logits.masked_fill(~legal_mask, -1e9)
            logp = F.log_softmax(masked_logits, dim=-1)
            ploss = -(target * logp).sum(dim=-1).mean()
            vloss = F.mse_loss(value, vals)
            loss = ploss + vloss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            with torch.no_grad():
                pred = masked_logits.argmax(dim=-1)
                tr_acc += (pred == acts).float().mean().item()
                tr_pl += ploss.item()
                tr_vl += vloss.item()
                n_batches += 1
        sched.step()

        # 验证集评估
        net.eval()
        v_pl = v_vl = v_acc = v_nb = 0.0
        with torch.no_grad():
            for s in range(0, len(val_idx), args.batch):
                b_idx = val_idx[s:s + args.batch]
                board, glob, legal_mask, target, acts, vals = make_batch(b_idx)
                logits, value = net(board, glob)
                masked_logits = logits.masked_fill(~legal_mask, -1e9)
                logp = F.log_softmax(masked_logits, dim=-1)
                v_pl += (-(target * logp).sum(dim=-1).mean()).item()
                v_vl += F.mse_loss(value, vals).item()
                v_acc += (masked_logits.argmax(dim=-1) == acts).float().mean().item()
                v_nb += 1
        print(f"[distill] epoch {ep}/{args.epochs} ({time.time()-t_tr0:.1f}s) | "
              f"train ploss={tr_pl/n_batches:.3f} vloss={tr_vl/n_batches:.3f} top1={100*tr_acc/n_batches:.1f}% | "
              f"val ploss={v_pl/v_nb:.3f} vloss={v_vl/v_nb:.3f} top1={100*v_acc/v_nb:.1f}%", flush=True)

    # 3. 保存蒸馏后检查点（清空旧低质 buffer，重置优化器）+ 联赛快照
    net_cpu = cpu_state_dict(net)
    snap_iter = args.snapshot_iter if args.snapshot_iter is not None else (base_iter + 5)
    distilled_ck = run_dir / "distilled_checkpoint.pt"
    atomic_torch_save({
        "net": net_cpu,
        "opt": None,
        "iter": snap_iter,
        "buffer": {"obs": [], "acts": [], "probs": [], "vals": []},
        "rng_np": None,
        "rng_py": None,
        "torch_rng": None,
        "stats": base_stats,
        "distill_meta": {
            "games": len(jobs),
            "samples": N,
            "teachers": [n for n, _, _ in teachers],
            "val_top1": round(100 * v_acc / v_nb, 1),
            "val_ploss": round(v_pl / v_nb, 4),
            "val_vloss": round(v_vl / v_nb, 4),
        },
    }, distilled_ck)

    snap_path = run_dir / "snapshots" / f"net_iter{snap_iter:04d}.pt"
    atomic_torch_save({"net": net_cpu, "iter": snap_iter}, snap_path)
    print(f"[distill] 完成！已保存蒸馏检查点: {distilled_ck} 与联赛快照: {snap_path}", flush=True)


if __name__ == "__main__":
    main()
