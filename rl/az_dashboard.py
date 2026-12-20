"""训练看板：复用 OpenSpiel 官方 alpha_zero/analysis.py 绘图。

把 az_train.py 的 log.jsonl 转成官方 learner.jsonl 字段约定 + config.json，
然后直接调用官方 plot_data（12 子图：损失/价值预测/评估/吞吐/缓存/局况）。

用法（项目根目录）：
  .venv/bin/python rl/az_dashboard.py --run runs_az/main1
  # 生成 runs_az/main1/az_analysis/{config.json,learner.jsonl,dashboard.png}
  # 之后随时重跑同一命令即可刷新（读最新日志）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

matplotlib.rcParams["font.sans-serif"] = [
    "PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

from absl import flags  # noqa: E402
from open_spiel.python.algorithms.alpha_zero import analysis  # noqa: E402


def convert(log_path: Path, out_dir: Path):
    """log.jsonl → 官方 learner.jsonl（字段全部来自真实日志，无补造）。"""
    iters, evals, start_args = [], [], {}
    with open(log_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec["event"] == "iter":
                iters.append(rec)
            elif rec["event"] == "eval":
                evals.append(rec)
            elif rec["event"] == "start":
                start_args = rec.get("args", {})
    if not iters:
        raise SystemExit("日志里还没有 iter 记录，训练刚起步，稍后再试。")

    # 评估胜率按 iter 前向填充（官方 eval.results 是每次 learner 步的数组）
    def wr(rec, key):
        s = rec.get(key)
        if not s:
            return None
        w, l = s.split(":")
        return int(w) / (int(w) + int(l))

    rows = []
    ei = 0
    last_eval = {"vs_random": None, "vs_heuristic": None,
                 "greedy_vs_heuristic": None}
    total_states = 0
    for rec in iters:
        while ei < len(evals) and evals[ei]["iter"] <= rec["iter"]:
            e = evals[ei]
            for k in last_eval:
                v = wr(e, k)
                if v is not None:
                    last_eval[k] = v
            ei += 1
        # buffer 差分在裁剪/清空后会为负（淘汰旧样本），截断为 0：
        # 该迭代新增样本数不可从 buffer 恢复，吞吐记 0 而非造数
        decisions = max(0, rec["buffer"] - (rows[-1]["_buf"] if rows else 0))
        total_states += decisions
        rows.append({
            "_buf": rec["buffer"],
            "step": rec["iter"],
            "time_rel": rec["t"],
            "total_states": rec["buffer"],
            "total_trajectories": rec["games"],
            "loss": {"value": rec["vloss"], "policy": rec["ploss"],
                     "l2reg": 0.0, "sum": rec["loss"]},
            # 价值头 tanh 输出对 ±1 目标的绝对偏差（由真实 vloss 换算，官方嵌套格式）
            "value_prediction": [{"avg": rec["vloss"] ** 0.5}],
            # 本训练器未记录逐样本符号准确率，置 0 并在 config.note 注明
            "value_accuracy": [{"avg": 0.0}],
            "eval": {"results": [
                last_eval["vs_random"] if last_eval["vs_random"] is not None else 0.0,
                last_eval["vs_heuristic"] if last_eval["vs_heuristic"] is not None else 0.0,
                last_eval["greedy_vs_heuristic"] if last_eval["greedy_vs_heuristic"] is not None else 0.0,
            ]},
            "states_per_s_actor": decisions / max(rec["play_s"], 1e-9),
            "cache": {
                "requests_per_s": (rec["infer"] + rec["cache_hits"]) / max(rec["play_s"], 1e-9),
                "misses_per_s": rec["infer"] / max(rec["play_s"], 1e-9),
                "hit_rate": rec["cache_hits"] / max(rec["infer"] + rec["cache_hits"], 1),
                "usage": rec["buffer"] / max(start_args.get("buffer", 150000), 1),
            },
            # 官方 HistogramNamed 格式：names + counts（自博弈累计胜负局数）
            "outcomes": {"names": ["jp_win", "ming_win"],
                         "counts": [round(rec["jp_winrate_sp"] * rec["games"]),
                                    rec["games"] - round(rec["jp_winrate_sp"] * rec["games"])]},
            # 本训练器为同步单状态推理，batch 恒为 1（如实记录，官方 BasicStats 键名）
            "batch_size": {"avg": 1.0, "std_dev": 0.0, "min": 1.0, "max": 1.0},
            "batch_size_hist": [0, decisions],
            "game_length": {"avg": decisions / max(start_args.get("games_per_iter", 1), 1),
                            "std_dev": 0.0, "min": 0.0, "max": 0.0},
            "game_length_hist": [],
        })
    # 官方 HistogramNumbered 是稠密列表（索引=值）；局长用迭代均值近似分桶
    max_len = max(int(round(r["game_length"]["avg"])) for r in rows) + 1
    for r in rows:
        gl = max(0, min(int(round(r["game_length"]["avg"])), max_len - 1))
        hist = [0] * max_len
        hist[gl] = start_args.get("games_per_iter", 1)
        r["game_length_hist"] = hist

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "learner.jsonl", "w") as f:
        for r in rows:
            r.pop("_buf")
            f.write(json.dumps(r) + "\n")
    config = {
        "game": "python_bjg (碧蹄馆, bombard=False)",
        "nn_model": "HexResNet+FiLM+LowRankPolicy (rl/bjg_net.py)",
        "nn_width": start_args.get("ch", 64),
        "nn_depth": start_args.get("blocks", 4),
        "sims": start_args.get("sims", 64),
        "note": "eval.results: [vs_random, vs_heuristic(MCTS), vs_heuristic(greedy)] 胜率; "
                "value_prediction=sqrt(vloss); game_length 为迭代均值近似; "
                "value_accuracy 未采集恒为0; batch 恒为1(同步单状态推理)",
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    return rows, config, {e["iter"] for e in evals}


def export_tensorboard(rows, tb_dir: Path, eval_iters: set):
    """官方 PPO 示例同款：SummaryWriter 写标量，TensorBoard 网页实时刷新。
    增量写入（记录上次步数），避免每分钟全量重写产生重复点。"""
    from torch.utils.tensorboard import SummaryWriter
    tb_dir.mkdir(parents=True, exist_ok=True)
    marker = tb_dir / ".last_step"
    last = int(marker.read_text()) if marker.exists() else 0
    new_rows = [r for r in rows if r["step"] > last]
    if not new_rows:
        return 0
    w = SummaryWriter(str(tb_dir))
    for r in new_rows:
        s = r["step"]
        w.add_scalar("loss/sum", r["loss"]["sum"], s)
        w.add_scalar("loss/policy", r["loss"]["policy"], s)
        w.add_scalar("loss/value", r["loss"]["value"], s)
        w.add_scalar("value/abs_err", r["value_prediction"][0]["avg"], s)
        # 胜率只在真实评估发生的迭代写点，之前不画（避免 0 占位误读）
        if s in eval_iters:
            for name, v in zip(["vs_random", "vs_heuristic_mcts",
                                "vs_heuristic_greedy"], r["eval"]["results"]):
                w.add_scalar(f"eval_winrate/{name}", v, s)
        w.add_scalar("throughput/states_per_s", r["states_per_s_actor"], s)
        w.add_scalar("cache/hit_rate", r["cache"]["hit_rate"], s)
        w.add_scalar("cache/requests_per_s", r["cache"]["requests_per_s"], s)
        w.add_scalar("selfplay/jp_winrate",
                     r["outcomes"]["counts"][0] / max(sum(r["outcomes"]["counts"]), 1), s)
        w.add_scalar("selfplay/games", r["total_trajectories"], s)
        w.add_scalar("buffer/size", r["total_states"], s)
    w.close()
    marker.write_text(str(new_rows[-1]["step"]))
    return len(new_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="az_train 输出目录（含 log.jsonl）")
    ap.add_argument("--x-axis", default="step", choices=["step", "time", "states"])
    ap.add_argument("--tensorboard", action="store_true",
                    help="只导出 TensorBoard 网页数据（不画静态图）")
    args = ap.parse_args()

    run_dir = Path(args.run)
    out_dir = run_dir / "az_analysis"
    rows, config, eval_iters = convert(run_dir / "log.jsonl", out_dir)

    if args.tensorboard:
        tb_dir = run_dir / "tb"
        n = export_tensorboard(rows, tb_dir, eval_iters)
        print(f"tensorboard logdir: {tb_dir} (+{n} iters, total {len(rows)})")
        return

    # 官方 plot_data 读 absl FLAGS；手动解析后直接复用其绘图函数
    flags.FLAGS(["az_dashboard", "--path", str(out_dir),
                 "--x_axis", args.x_axis])
    analysis.plot_data(config, rows)
    png = out_dir / "dashboard.png"
    plt.gcf().savefig(png, dpi=110, bbox_inches="tight")
    print(f"dashboard: {png}")
    print(f"iters={len(rows)} games={rows[-1]['total_trajectories']} "
          f"buffer={rows[-1]['total_states']}")


if __name__ == "__main__":
    main()