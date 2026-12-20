#!/usr/bin/env python3
"""把 runs/train.log 与 runs/eval_log.jsonl 转成 TensorBoard 曲线。

用法:
  .venv/bin/python tools/tb_export.py            # 转换一次
  .venv/bin/python tools/tb_export.py --watch    # 每30秒增量刷新(配合夜训练)
看板:
  .venv/bin/tensorboard --logdir runs/tb --port 6006
"""
import argparse
import json
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def read_json_lines(path: Path):
    if not path.exists():
        return
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue  # 跳过 [train] start/end 等非JSON行
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue  # 跳过写入一半的行


class Exporter:
    def __init__(self, runs_dir: Path = RUNS):
        self.runs = runs_dir
        self.writer = SummaryWriter(str(runs_dir / "tb"))
        self.train_pos = 0  # 已处理的 train.log 字节偏移
        self.eval_pos = 0
        self.step = 0  # 全局累计步(续训后 iter 会重置，用行序做x轴)

    def poll(self) -> int:
        n = 0
        train_log = self.runs / "train.log"
        if train_log.exists():
            with train_log.open() as f:
                f.seek(self.train_pos)
                for line in f:
                    s = line.strip()
                    if s.startswith("{"):
                        try:
                            d = json.loads(s)
                        except json.JSONDecodeError:
                            break  # 半行，等下一轮
                        if "iter" in d and "loss" in d:
                            self.step += 1
                            w = self.writer
                            w.add_scalar("winrate/policy", d["pol_winrate"], self.step)
                            w.add_scalar("winrate/jp_side", d["jp_winrate"], self.step)
                            w.add_scalar("game/avg_steps", d["avg_steps"], self.step)
                            if "valid_games" in d:
                                w.add_scalar("game/valid_games", d["valid_games"], self.step)
                            w.add_scalar("loss/total", d["loss"], self.step)
                            w.add_scalar("loss/policy_grad", d["pg"], self.step)
                            w.add_scalar("loss/value", d["vf"], self.step)
                            w.add_scalar("loss/entropy", d["ent"], self.step)
                            w.add_scalar("time/elapsed_min", d["elapsed_min"], self.step)
                            n += 1
                self.train_pos = f.tell()
        eval_log = self.runs / "eval_log.jsonl"
        if eval_log.exists():
            with eval_log.open() as f:
                f.seek(self.eval_pos)
                for line in f:
                    s = line.strip()
                    if not s.startswith("{"):
                        continue
                    try:
                        d = json.loads(s)
                    except json.JSONDecodeError:
                        break
                    if "eval" in d:
                        step = max(self.step, 1)
                        for name, val in d["eval"].items():
                            if name == "timeouts":
                                self.writer.add_scalar("eval/timeouts", val, step)
                                continue
                            wins, losses = val
                            total = wins + losses
                            if total:
                                self.writer.add_scalar(
                                    f"eval/{name}_winrate", wins / total, step)
                        n += 1
                self.eval_pos = f.tell()
        if n:
            self.writer.flush()
        return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--watch", action="store_true", help="持续增量刷新")
    p.add_argument("--interval", type=float, default=30.0)
    p.add_argument("--runs-dir", default="runs",
                   help="训练输出目录（含train.log/eval_log.jsonl），相对项目根或绝对路径")
    a = p.parse_args()
    rd = Path(a.runs_dir)
    if not rd.is_absolute():
        rd = ROOT / rd
    ex = Exporter(rd)
    n = ex.poll()
    print(f"[tb_export] exported {n} records -> {rd / 'tb'}", flush=True)
    if a.watch:
        while True:
            time.sleep(a.interval)
            ex.poll()


if __name__ == "__main__":
    main()