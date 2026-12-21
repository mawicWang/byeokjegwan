#!/usr/bin/env python3
"""碧蹄馆训练对局行为体检与黄星推进趋势打分脚本。

功能：
1. 核查真实训练对局（selfplay_iter*.jsonl）中的完整战斗链路：
   - 正常进攻（attack / move_attack）
   - 败方决策（flip / retreat / eliminate）分布
   - 胜方进占（含阵亡后进占、撤退后进占）
   - 多子侧翼进占队列（核查零堆叠冲突、攻方选进占 vs 让给侧翼友军进占）
2. 分阵营（日军 JP / 明军 MING）统计「向黄星 (2,2) 进发」的演化趋势并打分（0–100）：
   - 推进净距离（移动前后到黄星距离变化均值）
   - 推进占比 / 远离占比 / 回头路占比（A→B→A）
   - 黄星 7 格区（dist≤1）与 2 格区（dist≤2）单位驻留密度
   - 综合黄星聚焦得分（0–100）

用法：
  PYTHONPATH= .venv/bin/python tools/az_behavior_eval.py --run runs_az/main
  PYTHONPATH= .venv/bin/python tools/az_behavior_eval.py --run runs_az/main --bucket 5
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

from bjg_core import data as D, hex as H  # noqa: E402
from bjg_core.state import JP, MING, ONBOARD  # noqa: E402
from rl.bjg_env import ACTIONS  # noqa: E402
from rl.bjg_spiel import load_game  # noqa: E402


def _iter_files(games_dir: Path) -> list[tuple[int, Path]]:
    out = []
    for p in games_dir.glob("selfplay_iter*.jsonl"):
        m = re.match(r"selfplay_iter(\d+)\.jsonl$", p.name)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def _new_stats() -> dict:
    return {
        "games": 0,
        "jp_wins": 0,
        "win_reasons": defaultdict(int),
        "attacks": 0,
        "move_attacks": 0,
        "combat_choices": defaultdict(int),  # flip / retreat / eliminate
        "advance_after_retreat": 0,
        "advance_after_elim": 0,
        "advance_taken": 0,
        "advance_skipped": 0,
        "multi_flank_advances": 0,
        "multi_flank_attacker_took": 0,
        "multi_flank_flanker_took": 0,
        "multi_flank_all_skipped": 0,
        "stacking_errors": 0,
        "by_side": {
            JP: {
                "moves": 0, "approach": 0, "away": 0, "lateral": 0,
                "net_dist_gain": 0.0, "backtracks": 0,
                "zone7_samples": 0, "zone7_units": 0, "within2_units": 0,
                "attacks": 0,
            },
            MING: {
                "moves": 0, "approach": 0, "away": 0, "lateral": 0,
                "net_dist_gain": 0.0, "backtracks": 0,
                "zone7_samples": 0, "zone7_units": 0, "within2_units": 0,
                "attacks": 0,
            },
        },
    }


def analyze_game(game, rec: dict, st: dict) -> None:
    bs = game.new_initial_state({"engine": rec["initial"], "pending_action": -1})
    prev_cell: dict[str, tuple[int, int] | None] = {}
    last_combat_choice = None
    in_multi_adv = False
    multi_adv_attacker = None
    multi_adv_resolved = False

    for act_id in rec["history"]:
        if bs.is_chance_node():
            bs.apply_action(int(act_id))
            continue

        gm = bs.engine
        s = gm.state
        a = ACTIONS[int(act_id)]
        side = s.side_to_move

        if a.kind == "attack":
            st["attacks"] += 1
            st["by_side"][side]["attacks"] += 1
        elif a.kind == "move_attack":
            st["move_attacks"] += 1
            st["by_side"][side]["attacks"] += 1

        if a.kind in ("move", "move_attack") and a.unit and a.path:
            u = s.units[a.unit]
            dst = a.path[-1]
            sb = st["by_side"][side]
            if u.status == ONBOARD and u.cell is not None:
                d0 = H.distance(u.cell, D.STAR)
                d1 = H.distance(dst, D.STAR)
                sb["moves"] += 1
                sb["net_dist_gain"] += (d0 - d1)
                if d1 < d0:
                    sb["approach"] += 1
                elif d1 > d0:
                    sb["away"] += 1
                else:
                    sb["lateral"] += 1
                if prev_cell.get(a.unit) == dst:
                    sb["backtracks"] += 1
                prev_cell[a.unit] = u.cell
            else:
                # 入场移动也计入向黄星推进统计（以入场首格为参考起点）
                start = gm._move_start(u, a.path) or dst
                d0 = H.distance(start, D.STAR)
                d1 = H.distance(dst, D.STAR)
                sb["moves"] += 1
                sb["net_dist_gain"] += (d0 - d1)
                if d1 < d0:
                    sb["approach"] += 1
                elif d1 > d0:
                    sb["away"] += 1
                else:
                    sb["lateral"] += 1
                prev_cell[a.unit] = None

        if a.kind == "combat":
            st["combat_choices"][a.choice] += 1
            last_combat_choice = a.choice

        if s.phase == "advance":
            if not in_multi_adv and len(s.advance_queue) >= 2:
                in_multi_adv = True
                multi_adv_attacker = s.combat["attacker"] if s.combat else s.advance_queue[0]
                multi_adv_resolved = False
                st["multi_flank_advances"] += 1
            if a.kind == "advance":
                st["advance_taken"] += 1
                if in_multi_adv and not multi_adv_resolved:
                    if a.unit == multi_adv_attacker:
                        st["multi_flank_attacker_took"] += 1
                    else:
                        st["multi_flank_flanker_took"] += 1
                    multi_adv_resolved = True
            elif a.kind == "advance_skip":
                st["advance_skipped"] += 1

        prev_phase = s.phase
        bs.apply_action(int(act_id))

        # 检查步后状态
        ns = bs.engine.state
        cells = [u.cell for u in ns.units.values() if u.status == ONBOARD and u.cell is not None]
        if len(cells) != len(set(cells)):
            st["stacking_errors"] += 1

        if prev_phase == "combat" and ns.phase == "advance":
            if last_combat_choice == "retreat":
                st["advance_after_retreat"] += 1
            elif last_combat_choice == "eliminate":
                st["advance_after_elim"] += 1

        if in_multi_adv and ns.phase != "advance":
            if not multi_adv_resolved:
                st["multi_flank_all_skipped"] += 1
            in_multi_adv = False
            multi_adv_attacker = None
            multi_adv_resolved = False

        # 记录黄星区驻留采样（每次行动决策后采样一次）
        if ns.phase == "act":
            for sd in (JP, MING):
                sb = st["by_side"][sd]
                sb["zone7_samples"] += 1
                for u in ns.units.values():
                    if u.side == sd and u.status == ONBOARD and u.cell is not None:
                        dist = H.distance(u.cell, D.STAR)
                        if dist <= 1:
                            sb["zone7_units"] += 1
                        if dist <= 2:
                            sb["within2_units"] += 1

    st["games"] += 1
    if bs.engine.state.winner == JP:
        st["jp_wins"] += 1
    st["win_reasons"][str(bs.engine.state.win_reason)] += 1


def star_focus_score(sb: dict) -> float:
    """综合黄星聚焦得分（0–100）：
    - 40% 推进净倾向（approach_rate - away_rate，映射到 0..1）
    - 35% 黄星 7 格区平均驻留单位数（2.0 单位封顶满分）
    - 15% 黄星 2 格内平均驻留单位数（3.0 单位封顶满分）
    - 10% 低回头路率（1 - backtrack_rate）
    """
    m = max(sb["moves"], 1)
    app = sb["approach"] / m
    away = sb["away"] / m
    bt = sb["backtracks"] / m
    z7 = sb["zone7_units"] / max(sb["zone7_samples"], 1)
    w2 = sb["within2_units"] / max(sb["zone7_samples"], 1)
    comp_dir = max(0.0, min(1.0, (app - away + 0.5) / 1.0))
    comp_z7 = min(1.0, z7 / 2.0)
    comp_w2 = min(1.0, w2 / 3.0)
    comp_bt = max(0.0, 1.0 - bt * 2.0)
    return round(100.0 * (0.40 * comp_dir + 0.35 * comp_z7 + 0.15 * comp_w2 + 0.10 * comp_bt), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs_az" / "main"))
    ap.add_argument("--bucket", type=int, default=5, help="按每 N 轮分桶看趋势")
    args = ap.parse_args()

    games_dir = Path(args.run) / "games"
    files = _iter_files(games_dir)
    if not files:
        print(f"未找到训练对局文件：{games_dir}/selfplay_iter*.jsonl")
        return

    game = load_game()
    total = _new_stats()
    buckets: dict[int, dict] = {}

    for it, path in files:
        bkey = ((it - 1) // args.bucket) * args.bucket + 1
        if bkey not in buckets:
            buckets[bkey] = _new_stats()
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                analyze_game(game, rec, total)
                analyze_game(game, rec, buckets[bkey])

    print(f"=== 行为与规则链路总览（iter {files[0][0]}–{files[-1][0]}，共 {total['games']} 局）===")
    print(f"日军胜率: {total['jp_wins']}/{total['games']} ({100*total['jp_wins']/max(total['games'],1):.1f}%) | 胜因: {dict(total['win_reasons'])}")
    print(f"进攻次数: attack={total['attacks']}, move_attack={total['move_attacks']} (均值 {(total['attacks']+total['move_attacks'])/max(total['games'],1):.1f}/局)")
    print(f"败方决策: {dict(total['combat_choices'])}")
    print(f"触发进占: 撤退后={total['advance_after_retreat']}, 阵亡后={total['advance_after_elim']} | 进占选择: advance={total['advance_taken']}, skip={total['advance_skipped']}")
    print(f"多子侧翼进占竞争: 共 {total['multi_flank_advances']} 次 "
          f"(攻方进占={total['multi_flank_attacker_took']}, 让给侧翼友军={total['multi_flank_flanker_took']}, 全部跳过={total['multi_flank_all_skipped']}) "
          f"| 堆叠异常={total['stacking_errors']}")

    print("\n=== 黄星 (2,2) 进发趋势与评分（0–100，按迭代分桶）===")
    print(f"{'迭代段':<10} {'局数':>4} | {'JP评分':>6} {'JP推进%':>7} {'JP远离%':>7} {'JP回头%':>7} {'JP7格均兵':>9} | "
          f"{'明评分':>6} {'明推进%':>7} {'明远离%':>7} {'明回头%':>7} {'明7格均兵':>9}")
    print("-" * 108)
    for bkey in sorted(buckets):
        st = buckets[bkey]
        bend = min(bkey + args.bucket - 1, files[-1][0])
        lbl = f"{bkey}-{bend}"
        jp, mg = st["by_side"][JP], st["by_side"][MING]
        jm, mm = max(jp["moves"], 1), max(mg["moves"], 1)
        print(
            f"{lbl:<10} {st['games']:>4} | "
            f"{star_focus_score(jp):>6.1f} {100*jp['approach']/jm:>6.1f}% {100*jp['away']/jm:>6.1f}% "
            f"{100*jp['backtracks']/jm:>6.1f}% {jp['zone7_units']/max(jp['zone7_samples'],1):>9.2f} | "
            f"{star_focus_score(mg):>6.1f} {100*mg['approach']/mm:>6.1f}% {100*mg['away']/mm:>6.1f}% "
            f"{100*mg['backtracks']/mm:>6.1f}% {mg['zone7_units']/max(mg['zone7_samples'],1):>9.2f}"
        )


if __name__ == "__main__":
    main()
