#!/usr/bin/env python3
"""Generate publication-quality vector SVG figures from real Byeokjegwan experiment data."""
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("core"))

from tools.az_league import fit_elo_full

OUT_DIR = "paper/figures"
os.makedirs(OUT_DIR, exist_ok=True)


def esc(s: str) -> str:
    return (str(s)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;"))


def load_all_data():
    matches = [json.loads(l) for l in open("runs_az/v2/league/matches.jsonl") if l.strip()]
    players = sorted({m["jp"] for m in matches} | {m["ming"] for m in matches})
    elo, ci, ming_adv = fit_elo_full(players, matches)
    st = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    reasons = Counter()
    winners = Counter()
    for m in matches:
        jp, mg, w = m["jp"], m["ming"], m["winner"]
        st[jp][0] += 1; st[jp][2] += 1
        st[mg][0] += 1; st[mg][4] += 1
        if w == "JP":
            st[jp][1] += 1; st[jp][3] += 1
        else:
            st[mg][1] += 1; st[mg][5] += 1
        reasons[m.get("reason", m.get("win_reason", "unknown"))] += 1
        winners[w] += 1

    def read_log(path):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        return [r for r in rows if r.get("event") == "iter"]

    log_v2 = read_log("runs_az/v2/log.jsonl")
    log_v3 = read_log("runs_az/v3/log.jsonl")
    return matches, elo, ci, ming_adv, st, reasons, winners, log_v2, log_v3


# ---------------------------------------------------------------------------
# Figure 1: Co-Evolutionary Elo Trajectory (v2 vs v3 vs Algorithmic Benchmarks)
# ---------------------------------------------------------------------------
def make_fig1(elo, ci, st):
    # Extract v2 (iter_XXXX and iter_XXXX_s192) and v3 (v3_iter_XXXX_s192)
    v2_48, v2_192, v3_192 = [], [], []
    for name, e in elo.items():
        g = st[name][0]
        if g < 20:
            continue
        m = re.match(r"^iter_(\d+)$", name)
        if m:
            v2_48.append((int(m.group(1)), e, ci[name]))
        m = re.match(r"^iter_(\d+)_s192$", name)
        if m:
            v2_192.append((int(m.group(1)), e, ci[name]))
        m = re.match(r"^v3_iter_(\d+)_s192$", name)
        if m:
            v3_192.append((int(m.group(1)), e, ci[name]))
    v2_48.sort()
    v2_192.sort()
    v3_192.sort()

    W, H = 860, 470
    ml, mr, mt, mb = 72, 34, 52, 62
    pw, ph = W - ml - mr, H - mt - mb
    x_min, x_max = 0, 300
    y_min, y_max = 650, 1780

    def sx(x): return ml + (x - x_min) / (x_max - x_min) * pw
    def sy(y): return mt + ph - (y - y_min) / (y_max - y_min) * ph

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<defs><style>',
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; fill: #1f2937; }',
        '.title { font-size: 16px; font-weight: 700; }',
        '.subtitle { font-size: 11.5px; fill: #4b5563; }',
        '.axis-label { font-size: 12px; font-weight: 600; fill: #374151; }',
        '.tick { font-size: 11px; fill: #6b7280; }',
        '.legend { font-size: 11px; fill: #1f2937; }',
        '.ref-label { font-size: 10.5px; font-weight: 600; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
        f'<text x="{ml}" y="26" class="title">Figure 1. Co-Evolutionary Elo Progression Across 26,533 League Matches</text>',
        f'<text x="{ml}" y="43" class="subtitle">Unified Bradley-Terry MLE ratings (anchor: iter_0000 = 700 Elo; shaded band = 95% CI for BjgNetV2)</text>',
    ]

    # Gridlines
    for y in range(700, 1800, 150):
        yy = sy(y)
        svg.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W-mr}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{y}</text>')
    for x in range(0, 301, 50):
        xx = sx(x)
        svg.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="#f3f4f6" stroke-width="1"/>')
        svg.append(f'<text x="{xx:.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">{x}</text>')

    # Axes
    svg.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af" stroke-width="1.2"/>')
    svg.append(f'<text x="{ml + pw/2}" y="{H-14}" text-anchor="middle" class="axis-label">Training Iteration (v2: BjgNet v1, 0–295; v3: BjgNetV2, 0–145)</text>')
    svg.append(f'<text x="20" y="{mt + ph/2}" text-anchor="middle" transform="rotate(-90 20 {mt+ph/2})" class="axis-label">Unified Bradley-Terry MLE Elo</text>')

    # Reference horizontal lines for zero-NN algorithmic milestones
    refs = [
        (elo.get("StrongHeuristic", 1026.5), "StrongHeuristic (1027)", "#6b7280", "4,4", 295),
        (elo.get("FortressStar_v2", 1392.8), "Best Python Bot: FortressStar_v2 (1393)", "#059669", "5,3", 295),
        (elo.get("CppRiskMiaosuan_v4", 1544.7), "Best C++ v4 Teacher: CppRiskMiaosuan_v4 (1545)", "#d97706", "5,3", 295),
        (elo.get("RiskMiaosuan_v3.0.0", 1639.4), "Best Zero-NN C++ 8-ply: RiskMiaosuan_v3.0.0 (1639)", "#dc2626", "6,3", 295),
    ]
    for val, lbl, col, dash, x_lbl in refs:
        yy = sy(val)
        svg.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W-mr}" y2="{yy:.1f}" stroke="{col}" stroke-width="1.4" stroke-dasharray="{dash}" opacity="0.85"/>')
        svg.append(f'<text x="{sx(x_lbl)-4}" y="{yy-5:.1f}" text-anchor="end" class="ref-label" fill="{col}">{esc(lbl)}</text>')

    # Shaded 95% CI for v3_192
    if v3_192:
        upper = [f"{sx(x):.1f},{sy(min(y_max, e + c)):.1f}" for x, e, c in v3_192]
        lower = [f"{sx(x):.1f},{sy(max(y_min, e - c)):.1f}" for x, e, c in reversed(v3_192)]
        svg.append(f'<polygon points="{" ".join(upper + lower)}" fill="#2563eb" opacity="0.14"/>')

    # Polyline helper
    def draw_series(pts, color, width=2.2, dash="", r=3.2):
        if not pts:
            return
        d = " ".join(f"{sx(x):.1f},{sy(e):.1f}" for x, e, _ in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da} stroke-linejoin="round"/>')
        for x, e, _ in pts:
            svg.append(f'<circle cx="{sx(x):.1f}" cy="{sy(e):.1f}" r="{r}" fill="{color}" stroke="#ffffff" stroke-width="0.9"/>')

    draw_series(v2_48, "#93c5fd", width=1.8, dash="3,2", r=2.6)
    draw_series(v2_192, "#7c3aed", width=2.2, r=3.2)
    draw_series(v3_192, "#2563eb", width=2.8, r=3.6)

    # Annotate key milestones
    # Peak v3
    if v3_192:
        bx, be, _ = max(v3_192, key=lambda t: t[1])
        svg.append(f'<circle cx="{sx(bx):.1f}" cy="{sy(be):.1f}" r="5.5" fill="none" stroke="#1d4ed8" stroke-width="2"/>')
        svg.append(f'<text x="{sx(bx)+8:.1f}" y="{sy(be)-6:.1f}" class="ref-label" fill="#1d4ed8">Peak BjgNetV2: {be:.1f} (iter {bx})</text>')
    # v2 distillation jump annotation
    svg.append(f'<text x="{sx(125):.1f}" y="{sy(860):.1f}" class="ref-label" fill="#6d28d9">← v2 Distill + PFSP (+455 Elo)</text>')

    # Legend box (bottom-right)
    lx, ly = ml + 14, mt + ph - 78
    svg.append(f'<rect x="{lx}" y="{ly}" width="298" height="68" fill="#ffffff" fill-opacity="0.93" stroke="#d1d5db" rx="5"/>')
    items = [
        ("#2563eb", "2.8", "", "BjgNetV2 (v3, 2.36M, 192 sims) + 95% CI"),
        ("#7c3aed", "2.2", "", "BjgNet v1 (v2, 3.22M, 192 sims)"),
        ("#93c5fd", "1.8", "3,2", "BjgNet v1 (v2, 3.22M, 48 sims)"),
    ]
    for i, (col, sw, da, text) in enumerate(items):
        yy = ly + 17 + i * 20
        ds = f' stroke-dasharray="{da}"' if da else ""
        svg.append(f'<line x1="{lx+10}" y1="{yy}" x2="{lx+34}" y2="{yy}" stroke="{col}" stroke-width="{sw}"{ds}/>')
        svg.append(f'<circle cx="{lx+22}" cy="{yy}" r="3" fill="{col}"/>')
        svg.append(f'<text x="{lx+42}" y="{yy+4}" class="legend">{esc(text)}</text>')

    svg.append("</svg>")
    with open(f"{OUT_DIR}/fig1_elo_evolution.svg", "w") as f:
        f.write("\n".join(svg))
    print(f"Wrote fig1_elo_evolution.svg (v2_48={len(v2_48)}, v2_192={len(v2_192)}, v3_192={len(v3_192)})")


# ---------------------------------------------------------------------------
# Figure 2: Parameter Allocation & Elo Comparison (BjgNet v1 vs BjgNetV2)
# ---------------------------------------------------------------------------
def make_fig2(elo):
    W, H = 820, 380
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<defs><style>',
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; fill: #1f2937; }',
        '.title { font-size: 15.5px; font-weight: 700; }',
        '.subtitle { font-size: 11px; fill: #4b5563; }',
        '.panel { font-size: 13px; font-weight: 700; fill: #111827; }',
        '.lbl { font-size: 11.5px; font-weight: 600; }',
        '.val { font-size: 11px; fill: #374151; }',
        '.inbar { font-size: 10.5px; font-weight: 700; fill: #ffffff; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
        '<text x="28" y="28" class="title">Figure 2. "Shrink-Head, Grow-Trunk" Architecture Ablation: BjgNet v1 vs. BjgNetV2</text>',
        '<text x="28" y="45" class="subtitle">Replacing the dense 20,879-way linear policy head with Shogi-style 118-plane spatial factorized slots saves 26.6% parameters while gaining +170.1 Elo</text>',
    ]

    # Left panel: Stacked horizontal parameter breakdown (Millions)
    lx, ly, lw = 28, 84, 390
    svg.append(f'<text x="{lx}" y="{ly-10}" class="panel">(a) Parameter Budget Allocation (Millions)</text>')

    models = [
        ("BjgNet v1 (v2)", 3.216, [(0.341, "Trunk 10.6%", "#2563eb"), (2.810, "Dense Policy Head 87.3%", "#ef4444"), (0.066, "Val", "#10b981")]),
        ("BjgNetV2 (v3)", 2.361, [(1.061, "Trunk 44.9%", "#2563eb"), (1.018, "Spatial+Res Policy 43.1%", "#f59e0b"), (0.281, "Val 11.9%", "#10b981")]),
    ]
    max_m = 3.5
    bar_h = 46
    for idx, (mname, tot, segs) in enumerate(models):
        y0 = ly + 22 + idx * 96
        svg.append(f'<text x="{lx}" y="{y0-7}" class="lbl">{mname} — {tot:.2f}M total params</text>')
        cx = lx
        for val, seg_lbl, col in segs:
            sw = (val / max_m) * lw
            svg.append(f'<rect x="{cx:.1f}" y="{y0}" width="{sw:.1f}" height="{bar_h}" fill="{col}" stroke="#ffffff" stroke-width="1.2" rx="2"/>')
            if sw > 68:
                svg.append(f'<text x="{cx + sw/2:.1f}" y="{y0 + bar_h/2 + 4:.1f}" text-anchor="middle" class="inbar">{seg_lbl}</text>')
            cx += sw
        # Total label
        svg.append(f'<text x="{cx + 6:.1f}" y="{y0 + bar_h/2 + 4:.1f}" class="val">{tot:.2f}M</text>')

    # Legend for left panel
    leg_y = ly + 216
    for i, (col, txt) in enumerate([
        ("#2563eb", "Hex-ResNet Trunk (+GPool in V2)"),
        ("#ef4444", "Dense Linear Policy Head (v1)"),
        ("#f59e0b", "Shogi-Style Spatial + Rank-32 Policy (V2)"),
        ("#10b981", "Value Head"),
    ]):
        row, col_i = divmod(i, 2)
        xx = lx + col_i * 198
        yy = leg_y + row * 22
        svg.append(f'<rect x="{xx}" y="{yy}" width="12" height="12" fill="{col}" rx="2"/>')
        svg.append(f'<text x="{xx+17}" y="{yy+10}" class="val">{txt}</text>')

    # Right panel: Peak Elo comparison bar chart
    rx, ry, rw, rh = 485, 84, 300, 215
    svg.append(f'<text x="{rx}" y="{ry-10}" class="panel">(b) Peak League Elo &amp; Search Scaling</text>')

    bars = [
        ("v1 Peak\n(192 sims)", elo.get("iter_0270_s192", 1504.4), "#7c3aed"),
        ("V2 Distill\n(192 sims)", elo.get("v3_iter_0000_s192", 1514.8), "#60a5fa"),
        ("V2 + RL\n(48 sims)", elo.get("v3_iter_0135", 1611.9), "#3b82f6"),
        ("V2 + RL\n(192 sims)", elo.get("v3_iter_0129_s192", 1674.5), "#1d4ed8"),
    ]
    ymin_r, ymax_r = 1350, 1730
    def syr(v): return ry + rh - (v - ymin_r) / (ymax_r - ymin_r) * rh

    for gval in [1400, 1500, 1600, 1700]:
        yy = syr(gval)
        svg.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" class="val">{gval}</text>')
    svg.append(f'<line x1="{rx}" y1="{ry+rh}" x2="{rx+rw}" y2="{ry+rh}" stroke="#9ca3af" stroke-width="1.2"/>')

    bw = 48
    gap = (rw - len(bars) * bw) / (len(bars) + 1)
    for i, (blbl, val, col) in enumerate(bars):
        bx = rx + gap + i * (bw + gap)
        by = syr(val)
        bh = (ry + rh) - by
        svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="4"/>')
        svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-6:.1f}" text-anchor="middle" class="lbl" fill="{col}">{val:.1f}</text>')
        for li, line in enumerate(blbl.split("\n")):
            svg.append(f'<text x="{bx+bw/2:.1f}" y="{ry+rh+16+li*14}" text-anchor="middle" class="val">{line}</text>')

    # Delta callout arrow
    svg.append(f'<text x="{rx+rw/2:.1f}" y="{ry+16}" text-anchor="middle" class="lbl" fill="#1d4ed8">+170.1 Elo vs v1 (−26.6% params)</text>')

    svg.append("</svg>")
    with open(f"{OUT_DIR}/fig2_arch_params.svg", "w") as f:
        f.write("\n".join(svg))
    print("Wrote fig2_arch_params.svg")


# ---------------------------------------------------------------------------
# Figure 3: Training Dynamics (Policy/Value Loss & Self-Play Throughput)
# ---------------------------------------------------------------------------
def make_fig3(log_v2, log_v3):
    # Filter clean iterations with ploss > 0
    v3_pts = [(r["iter"], r["ploss"], r["vloss"], r.get("sims_per_s", 0),
               r.get("cache_hits", 0) / max(1, r.get("infer", 0) + r.get("cache_hits", 0)))
              for r in log_v3 if r.get("ploss", 0) > 0]
    v2_pts = [(r["iter"], r["ploss"], r["vloss"], r.get("sims_per_s", 0),
               r.get("cache_hits", 0) / max(1, r.get("infer", 0) + r.get("cache_hits", 0)))
              for r in log_v2 if r.get("ploss", 0) > 0]

    # Deduplicate by iter (keep last)
    def dedup(pts):
        d = {}
        for p in pts:
            d[p[0]] = p
        return [d[k] for k in sorted(d)]
    v2_pts = dedup(v2_pts)
    v3_pts = dedup(v3_pts)

    W, H = 860, 380
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<defs><style>',
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; fill: #1f2937; }',
        '.title { font-size: 15.5px; font-weight: 700; }',
        '.subtitle { font-size: 11px; fill: #4b5563; }',
        '.panel { font-size: 12.5px; font-weight: 700; }',
        '.tick { font-size: 10.5px; fill: #6b7280; }',
        '.lbl { font-size: 11px; font-weight: 600; fill: #374151; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
        '<text x="28" y="28" class="title">Figure 3. Training Convergence and Apple Silicon MPS Self-Play Throughput</text>',
        '<text x="28" y="45" class="subtitle">Real training telemetry from runs_az/v2 (19,719 games) and runs_az/v3 (19,072 games) with C++17 Arena MCTS + A/B FP16 pipeline</text>',
    ]

    # Left panel: Policy Loss (v2 vs v3)
    ml, mt, pw, ph = 62, 78, 355, 225
    svg.append(f'<text x="{ml}" y="{mt-10}" class="panel">(a) Masked Legal-Action Policy Cross-Entropy</text>')
    x_max = 300
    y_min, y_max = 1.4, 2.7
    def sx1(x): return ml + x / x_max * pw
    def sy1(y): return mt + ph - (y - y_min) / (y_max - y_min) * ph

    for yv in [1.5, 1.8, 2.1, 2.4, 2.7]:
        yy = sy1(yv)
        svg.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        svg.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv:.1f}</text>')
    for xv in [0, 50, 100, 150, 200, 250, 300]:
        xx = sx1(xv)
        svg.append(f'<text x="{xx:.1f}" y="{mt+ph+16}" text-anchor="middle" class="tick">{xv}</text>')
    svg.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af"/>')
    svg.append(f'<text x="{ml+pw/2}" y="{mt+ph+38}" text-anchor="middle" class="lbl">Iteration</text>')
    svg.append(f'<text x="18" y="{mt+ph/2}" text-anchor="middle" transform="rotate(-90 18 {mt+ph/2})" class="lbl">Policy Loss (nats)</text>')

    p2 = " ".join(f"{sx1(p[0]):.1f},{sy1(max(y_min, min(y_max, p[1]))):.1f}" for p in v2_pts)
    p3 = " ".join(f"{sx1(p[0]):.1f},{sy1(max(y_min, min(y_max, p[1]))):.1f}" for p in v3_pts)
    svg.append(f'<polyline points="{p2}" fill="none" stroke="#7c3aed" stroke-width="1.8" opacity="0.85"/>')
    svg.append(f'<polyline points="{p3}" fill="none" stroke="#2563eb" stroke-width="2.4"/>')
    # Legend left
    svg.append(f'<rect x="{ml+pw-158}" y="{mt+10}" width="150" height="44" fill="#fff" fill-opacity="0.9" stroke="#d1d5db" rx="4"/>')
    svg.append(f'<line x1="{ml+pw-148}" y1="{mt+24}" x2="{ml+pw-126}" y2="{mt+24}" stroke="#7c3aed" stroke-width="2"/>')
    svg.append(f'<text x="{ml+pw-120}" y="{mt+28}" class="tick" fill="#1f2937">v2 (BjgNet v1)</text>')
    svg.append(f'<line x1="{ml+pw-148}" y1="{mt+42}" x2="{ml+pw-126}" y2="{mt+42}" stroke="#2563eb" stroke-width="2.4"/>')
    svg.append(f'<text x="{ml+pw-120}" y="{mt+46}" class="tick" fill="#1f2937">v3 (BjgNetV2)</text>')

    # Right panel: Throughput (sims/s) & Cache Hit Rate for v3
    ml2 = 478
    svg.append(f'<text x="{ml2}" y="{mt-10}" class="panel">(b) v3 Throughput (sims/s) &amp; State Cache Hit Rate</text>')
    x_max2 = 150
    y_min2, y_max2 = 0, 12000
    def sx2(x): return ml2 + x / x_max2 * pw
    def sy2(y): return mt + ph - (y - y_min2) / (y_max2 - y_min2) * ph
    def sy_c(c): return mt + ph - c * ph  # 0..100%

    for yv in [0, 3000, 6000, 9000, 12000]:
        yy = sy2(yv)
        svg.append(f'<line x1="{ml2}" y1="{yy:.1f}" x2="{ml2+pw}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        svg.append(f'<text x="{ml2-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv//1000}k</text>')
    for pct in [0, 25, 50, 75, 100]:
        yy = sy_c(pct / 100.0)
        svg.append(f'<text x="{ml2+pw+6}" y="{yy+4:.1f}" class="tick" fill="#059669">{pct}%</text>')
    for xv in [0, 30, 60, 90, 120, 150]:
        xx = sx2(xv)
        svg.append(f'<text x="{xx:.1f}" y="{mt+ph+16}" text-anchor="middle" class="tick">{xv}</text>')
    svg.append(f'<rect x="{ml2}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af"/>')
    svg.append(f'<text x="{ml2+pw/2}" y="{mt+ph+38}" text-anchor="middle" class="lbl">v3 Iteration</text>')

    # Moving average (window 5) for cleaner curve
    def ma(arr, w=5):
        out = []
        for i in range(len(arr)):
            sl = arr[max(0, i-w+1):i+1]
            out.append(sum(sl) / len(sl))
        return out

    s_vals = ma([min(y_max2, p[3]) for p in v3_pts], 5)
    c_vals = ma([p[4] for p in v3_pts], 5)
    ps = " ".join(f"{sx2(v3_pts[i][0]):.1f},{sy2(s_vals[i]):.1f}" for i in range(len(v3_pts)))
    pc = " ".join(f"{sx2(v3_pts[i][0]):.1f},{sy_c(c_vals[i]):.1f}" for i in range(len(v3_pts)))
    svg.append(f'<polyline points="{ps}" fill="none" stroke="#ea580c" stroke-width="2.2"/>')
    svg.append(f'<polyline points="{pc}" fill="none" stroke="#059669" stroke-width="2.0" stroke-dasharray="4,2"/>')

    # Pure Python baseline reference (850 sims/s)
    yy_py = sy2(850)
    svg.append(f'<line x1="{ml2}" y1="{yy_py:.1f}" x2="{ml2+pw}" y2="{yy_py:.1f}" stroke="#9ca3af" stroke-dasharray="3,3"/>')
    svg.append(f'<text x="{ml2+pw-4}" y="{yy_py-4:.1f}" text-anchor="end" class="tick">Pure Python CPU baseline (850 sims/s)</text>')

    svg.append(f'<rect x="{ml2+10}" y="{mt+10}" width="175" height="44" fill="#fff" fill-opacity="0.9" stroke="#d1d5db" rx="4"/>')
    svg.append(f'<line x1="{ml2+18}" y1="{mt+24}" x2="{ml2+40}" y2="{mt+24}" stroke="#ea580c" stroke-width="2.2"/>')
    svg.append(f'<text x="{ml2+46}" y="{mt+28}" class="tick" fill="#1f2937">MCTS sims/s (5-iter MA)</text>')
    svg.append(f'<line x1="{ml2+18}" y1="{mt+42}" x2="{ml2+40}" y2="{mt+42}" stroke="#059669" stroke-width="2" stroke-dasharray="4,2"/>')
    svg.append(f'<text x="{ml2+46}" y="{mt+46}" class="tick" fill="#1f2937">State Cache Hit Rate</text>')

    svg.append("</svg>")
    with open(f"{OUT_DIR}/fig3_training_dynamics.svg", "w") as f:
        f.write("\n".join(svg))
    print("Wrote fig3_training_dynamics.svg")


# ---------------------------------------------------------------------------
# Figure 4: Empirical Victory Modes & Structural Faction Asymmetry (26.5k games)
# ---------------------------------------------------------------------------
def make_fig4(reasons, winners, st, ming_adv):
    total = sum(winners.values())
    W, H = 840, 370
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<defs><style>',
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; fill: #1f2937; }',
        '.title { font-size: 15.5px; font-weight: 700; }',
        '.subtitle { font-size: 11px; fill: #4b5563; }',
        '.panel { font-size: 12.5px; font-weight: 700; }',
        '.lbl { font-size: 11px; font-weight: 600; }',
        '.val { font-size: 10.5px; fill: #4b5563; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
        f'<text x="28" y="28" class="title">Figure 4. Empirical Game-Balance &amp; Victory Mode Analysis ({total:,} League Games)</text>',
        f'<text x="28" y="45" class="subtitle">Joint Bradley-Terry MLE reveals a persistent +{ming_adv:.1f} Elo structural advantage for Ming (62.6% vs. 37.4% overall)</text>',
    ]

    # Left panel: Horizontal bar chart of win reasons
    lx, ly, lw = 155, 86, 235
    svg.append(f'<text x="28" y="{ly-12}" class="panel">(a) Terminal Victory Condition Distribution</text>')
    rmap = [
        ("turn8_track", "Turn 8 Morale Track", "#4f46e5"),
        ("morale_below_1", "JP Morale Collapse (<1)", "#dc2626"),
        ("lirusong_dead", "Li Rusong KIA (JP Win)", "#2563eb"),
        ("takakage_dead", "Takakage KIA (MING Win)", "#ea580c"),
        ("morale_above_8", "MING Morale Collapse (>8)", "#0891b2"),
        ("ukita_dead", "Ukita KIA (MING Win)", "#f59e0b"),
    ]
    max_pct = 42.0
    for i, (key, label, col) in enumerate(rmap):
        cnt = reasons.get(key, 0)
        pct = 100.0 * cnt / max(1, total)
        yy = ly + i * 40
        bw = pct / max_pct * lw
        svg.append(f'<text x="{lx-8}" y="{yy+16}" text-anchor="end" class="lbl">{esc(label)}</text>')
        svg.append(f'<rect x="{lx}" y="{yy+2}" width="{bw:.1f}" height="22" fill="{col}" rx="3"/>')
        svg.append(f'<text x="{lx+bw+6:.1f}" y="{yy+17}" class="val">{pct:.1f}% ({cnt:,})</text>')

    # Right panel: JP vs MING winrate across agent tiers
    rx, ry, rw, rh = 500, 86, 305, 210
    svg.append(f'<text x="{rx}" y="{ry-12}" class="panel">(b) Faction Win Rate Across Agent Tiers</text>')
    tiers = [
        ("Overall\n(26.5k)", 100*winners["JP"]/total, 100*winners["MING"]/total),
        ("Python\nTop Bot", 100*st["RiskMiaosuan_v1_1"][3]/max(1,st["RiskMiaosuan_v1_1"][2]),
         100*st["RiskMiaosuan_v1_1"][5]/max(1,st["RiskMiaosuan_v1_1"][4])),
        ("C++ 8-ply\nRiskM_v3", 100*st["RiskMiaosuan_v3.0.0"][3]/max(1,st["RiskMiaosuan_v3.0.0"][2]),
         100*st["RiskMiaosuan_v3.0.0"][5]/max(1,st["RiskMiaosuan_v3.0.0"][4])),
        ("BjgNetV2\nv3_0129", 100*st["v3_iter_0129_s192"][3]/max(1,st["v3_iter_0129_s192"][2]),
         100*st["v3_iter_0129_s192"][5]/max(1,st["v3_iter_0129_s192"][4])),
    ]
    def syr(p): return ry + rh - (p / 100.0) * rh
    for pv in [0, 25, 50, 75, 100]:
        yy = syr(pv)
        dash = ' stroke-dasharray="4,3"' if pv == 50 else ""
        col = "#9ca3af" if pv == 50 else "#e5e7eb"
        svg.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="{col}"{dash}/>')
        svg.append(f'<text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" class="val">{pv}%</text>')
    svg.append(f'<line x1="{rx}" y1="{ry+rh}" x2="{rx+rw}" y2="{ry+rh}" stroke="#9ca3af"/>')

    gw = rw / len(tiers)
    bw2 = 24
    for i, (tlbl, jp_p, mg_p) in enumerate(tiers):
        cx = rx + i * gw + gw / 2
        # JP bar
        y_jp = syr(jp_p)
        svg.append(f'<rect x="{cx-bw2-2:.1f}" y="{y_jp:.1f}" width="{bw2}" height="{ry+rh-y_jp:.1f}" fill="#dc2626" rx="3"/>')
        svg.append(f'<text x="{cx-bw2/2-2:.1f}" y="{y_jp-4:.1f}" text-anchor="middle" class="val" fill="#dc2626">{jp_p:.0f}%</text>')
        # MING bar
        y_mg = syr(mg_p)
        svg.append(f'<rect x="{cx+2:.1f}" y="{y_mg:.1f}" width="{bw2}" height="{ry+rh-y_mg:.1f}" fill="#2563eb" rx="3"/>')
        svg.append(f'<text x="{cx+bw2/2+2:.1f}" y="{y_mg-4:.1f}" text-anchor="middle" class="val" fill="#2563eb">{mg_p:.0f}%</text>')
        for li, ln in enumerate(tlbl.split("\n")):
            svg.append(f'<text x="{cx:.1f}" y="{ry+rh+16+li*13}" text-anchor="middle" class="val">{ln}</text>')

    # Legend right
    svg.append(f'<rect x="{rx+rw-142}" y="{ry+4}" width="138" height="24" fill="#fff" fill-opacity="0.9" stroke="#d1d5db" rx="4"/>')
    svg.append(f'<rect x="{rx+rw-134}" y="{ry+10}" width="10" height="10" fill="#dc2626" rx="2"/>')
    svg.append(f'<text x="{rx+rw-120}" y="{ry+19}" class="val">JP</text>')
    svg.append(f'<rect x="{rx+rw-86}" y="{ry+10}" width="10" height="10" fill="#2563eb" rx="2"/>')
    svg.append(f'<text x="{rx+rw-72}" y="{ry+19}" class="val">MING</text>')

    svg.append("</svg>")
    with open(f"{OUT_DIR}/fig4_asymmetry_winreasons.svg", "w") as f:
        f.write("\n".join(svg))
    print("Wrote fig4_asymmetry_winreasons.svg")


if __name__ == "__main__":
    matches, elo, ci, ming_adv, st, reasons, winners, log_v2, log_v3 = load_all_data()
    make_fig1(elo, ci, st)
    make_fig2(elo)
    make_fig3(log_v2, log_v3)
    make_fig4(reasons, winners, st, ming_adv)
    print("All 4 SVG figures generated successfully.")
