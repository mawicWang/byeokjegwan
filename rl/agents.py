"""基线策略：随机 / 启发式。供冒烟测试与后续 RL 对照。"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from bjg_core import Action, data as D, hex as H           # noqa: E402
from bjg_core.state import JP, MING, FORMED, DISRUPTED     # noqa: E402


class RandomAgent:
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def choose(self, legal: list[Action], side: str, game) -> Action:
        return self.rng.choice(legal)


class HeuristicAgent:
    """简单启发式：能杀则杀、散乱重整、向黄星推进、否则等待。"""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def choose(self, legal: list[Action], side: str, game) -> Action:
        s = game.state
        by_kind: dict[str, list[Action]] = {}
        for a in legal:
            by_kind.setdefault(a.kind, []).append(a)

        if s.phase == "setup":
            return self.rng.choice(legal)
        if s.phase == "bombard":
            bs = by_kind.get("bombard", [])
            return self.rng.choice(bs) if bs else legal[0]
        if s.phase == "combat":
            # 优先撤退保单位，其次翻面，最后阵亡
            for pref in ("retreat", "flip", "eliminate"):
                opts = [a for a in legal if a.choice == pref]
                if opts:
                    return self.rng.choice(opts)
            return legal[0]
        if s.phase == "advance":
            adv = by_kind.get("advance", [])
            if adv and D.is_hill(s.advance_cell) is False:
                return self.rng.choice(adv)
            return by_kind.get("advance_skip", [legal[0]])[0]

        # act
        attacks = by_kind.get("attack", []) + by_kind.get("move_attack", [])
        if attacks:
            # 估算胜率：总攻+3.5 >= 守防 视为可打
            best, best_score = None, -1e9
            for a in attacks:
                u = s.units[a.unit]
                t = s.units[a.target]
                frm = a.path[-1] if a.path else u.cell
                total = u.atk
                if D.is_stream_edge(frm, t.cell) and not D.is_bridge_edge(frm, t.cell):
                    total -= 1
                score = total + 3.5 - t.df
                if D.is_hill(frm) and not D.is_hill(t.cell):
                    score += 1
                if score > best_score:
                    best, best_score = a, score
            if best_score >= 0:
                return best
        rallies = by_kind.get("rally", [])
        if rallies:
            return self.rng.choice(rallies)
        moves = by_kind.get("move", [])
        if moves:
            # 向黄星靠近（日军）/ 靠近日军（明军）
            def dist_after(a: Action) -> float:
                end = a.path[-1]
                if side == JP:
                    return H.distance(end, D.STAR)
                enemies = [u.cell for u in game.onboard(MING if side == JP else JP)
                           if u.cell]
                return min((H.distance(end, e) for e in enemies), default=9)
            cur = {a.unit: s.units[a.unit].cell for a in moves}

            def score(a: Action) -> float:
                if cur[a.unit] is None:
                    return -100.0    # 候场单位：进场本身即最优推进
                return (dist_after(a) - H.distance(cur[a.unit], D.STAR)
                        if side == JP else dist_after(a))
            scored = [(score(a), a) for a in moves]
            scored.sort(key=lambda t: t[0])
            top = [a for d, a in scored if d <= scored[0][0] + 1e-9]
            return self.rng.choice(top)
        waits = by_kind.get("wait", [])
        return self.rng.choice(waits) if waits else legal[0]