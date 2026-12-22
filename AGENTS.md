# 碧蹄馆之战 · Agent 工作指南

本项目是明信片兵棋《碧蹄馆》（1593 碧蹄馆之战，`6×8 odd-r` 六角格）的电子化与 AlphaZero 训练平台。新会话启动时请直接以此文件作为全局上下文，不要再去翻旧的 PPO 代码（已归档至 `archive/legacy_ppo/`）。

---

## 1. 环境与命令铁律

- **Python 入口**：始终使用 `.venv/bin/python` 并清空外部环境变量冲突：
  ```bash
  PYTHONPATH=core:. .venv/bin/python ...
  ```
- **不要误杀后台常驻进程**：本机常驻运行着训练（`az_train.py`，`runs_az/v2`）、实时 Elo 联赛看板（`az_league.py`，端口 `8050`）、TensorBoard（端口 `6006`）、Godot 界面（`./run_game.sh`）与直播回放（`az_replay.py`）。修改代码或重启服务前先确认进程状态，**未经明确要求不要杀掉正在跑的训练/联赛**。
- **C++17 原生库自动编译**：`core/bjg_fast/libbjg_fast.dylib` 与 `libbjg_mcts.dylib` 已加入 `.gitignore`，导入模块时会自动调用 `build.sh` / `build_mcts.sh` 编译。改动 `.cpp` 后重新导入或手动执行对应 `.sh` 即可。
- **装包镜像**：如需 `pip install`，使用阿里云镜像。

---

## 2. 单一规则核心架构（最高优先级）

本项目采用 **C++17 单一规则核心（Single Source of Truth）+ Python 薄适配层**：
1. **`core/bjg_fast/bjg_fast.cpp`（唯一规则事实源）**：实现全部游戏规则、合法动作枚举、状态转移、胜负判定、观测张量与可选结构化事件流，同时服务 AlphaZero 训练/MCTS、教师蒸馏、实时 Elo 联赛、人机推理与 Godot UI。
2. **`core/bjg_core/`（Python 薄适配层）**：静态数据（`data.py`）、六角格几何（`hex.py`）与 `Game` 封装（`state.py`）。`Game` 不再重复实现规则逻辑，全部规则计算直接委托给 `core/bjg_fast/`，仅负责 `obs()` 格式化、`random.Random` / `dice_hook` 掷骰回调、事件翻译与 JSON 存读档。

> **任何游戏规则逻辑修改，只需修改 `core/bjg_fast/bjg_fast.cpp`（并重新编译 `.dylib`），然后运行全量规则测试、C++ MCTS 校验与 Godot 冒烟测试即可，不存在双核心分叉隐患。**

```bash
# 改规则或改 C++ 核心后必跑（含全量规则单测 + 封装一致性校验 + C++ MCTS + RL）
bash core/bjg_fast/build.sh && bash core/bjg_fast/build_mcts.sh
PYTHONPATH=core:. .venv/bin/python -m pytest core/tests/ rl/test_rl.py -q
```

---

## 3. 核心架构速查

| 模块 | 职责与关键事实 |
| :--- | :--- |
| `core/bjg_core/` | Python 薄适配层（静态数据/六角格几何/`Game` 封装：确定性 RNG 回调、`obs()` 格式化、事件翻译与 JSON 存读档；全部规则委托给 `bjg_fast`）。阵营标识为字符串 `"JP"` / `"MING"`。 |
| `core/bjg_fast/` | **唯一规则核心** `bjg_fast.cpp`（POD `FastState` + 可选结构化事件流）+ `mcts_fast.cpp`（Arena 32B `MCTSNode` + 8B `MCTSEdge` + 哈希缓存 + Virtual Loss + 子树复用）。阵营标识为整数 `0` (JP) / `1` (MING)。 |
| `rl/bjg_env.py` | 固定离散动作表（**`20,879` 动作**，已移除 `pass` 死动作）与视角旋转观测编码（`board [33, 6, 8]` + `global [94]`）。 |
| `rl/bjg_spiel.py` | OpenSpiel 封装（`"python_bjg"`，显式随机机会节点 `EXPLICIT_STOCHASTIC`），供外部 Bot 插件统一调用。 |
| `rl/bjg_net.py` | `BjgNet`：空间保留 Hex-ResNet，`HexConv` 融合为单次原生 `F.linear` GEMM；推理使用 `forward_embed()` + 稀疏合法动作 `p_head`。 |
| `rl/az_batched.py` | `BatchedMCTSRunner`（C++ `FastMCTSPool` + A/B 双缓冲异步 MPS FP16 + 自适应 VL + KataGo Playout Cap）与统一推理器 **`FastAZBot`**（联赛/评估/人机共用）。 |
| `rl/az_train.py` | 主训练器（`./run_train.sh runs_az/v2`）：4×32=128 并发局、MPS GPU 稀疏合法动作 `train_steps`、`--min-buffer 8000` 暖池保护、PFSP 速度加权陪练（35% 概率拉取联赛同段位 Bot）。当前吞吐约 `~50 局/分 (~6,000 sims/s)`。 |
| `rl/az_distill.py` | 教师蒸馏：从联赛 Top Bot 并行生成棋谱，在 MPS 上以合法动作标签平滑（`ε=0.08`）预热 `BjgNet`。 |
| `rl/common.py` | 公共基础设施：`pick_device`、`atomic_torch_save`、`atomic_json_save`、`scan_bot_plugins`、`load_bot_factory`、`fetch_league_state`（改共用逻辑只改这里，避免多处重复）。 |
| `rl/bots/` | 外部规则/搜索 Bot 插件目录（另有一个独立 session 持续迭代 Bot），联赛与 PFSP 会自动热发现。 |
| `tools/az_league.py` | 实时 Elo 联赛与速度监控服务（`http://127.0.0.1:8050`）：6-worker 并发、Bradley-Terry MLE + 95%CI、悬停概览、选手详情页 `#player/<name>`、192-sim 深搜对照（`--deep-sims 192`）、独立训练速度页 `#perf`。 |
| `tools/az_replay.py` / `az_play.py` | Godot 实时观战回放 / 人机对弈（均连接 `core/server.py` TCP 端口）。 |

---

## 4. 常见坑点与评估准则

1. **看棋力只信实时 Elo 联赛，不要只看训练 loss**：自博弈样本空间动态变化，`ploss/vloss` 下降不代表真实棋力提升；直接查 `http://127.0.0.1:8050/api/state` 或 `runs_az/v2/league_state.json` 的 Elo 与交手矩阵。
2. **区分阵营 ID 类型**：`bjg_core` 用 `"JP"` / `"MING"`，而 OpenSpiel / `bjg_fast` / `az_batched` 用整数 `0` / `1`，切勿混用导致静默错位。
3. **防灾难性遗忘**：蒸馏后或冷启动续训必须保留 `--min-buffer 8000` 与低学习率（`lr=1e-4`），避免空池过拟合。
4. **推理统一走 `FastAZBot`**：不要再在联赛/评估/人机路径里回退到慢速纯 Python `MCTSBot`。
5. **多会话协作注意**：`rl/bots/` 中可能有另一 session 正在开发的未跟踪文件，提交 Git 时只 `git add` 自己改动的明确文件，不要盲目 `git add -A`。

---

## 5. 常用速查命令

```bash
# 查看当前训练进度 & 吞吐（runs_az/v2）
tail -n 15 runs_az/v2/log.jsonl

# 查看实时 Elo 天梯 Top 15
curl -s http://127.0.0.1:8050/api/state | .venv/bin/python -c "import sys,json; d=json.load(sys.stdin); print('\n'.join(f'{i+1:2d}. {p[\"name\"]:24s} Elo={p[\"elo\"]:6.1f} g={p[\"games\"]:3d} wr={p[\"winrate\"]*100:4.1f}%' for i,p in enumerate(d['leaderboard'][:15])))"

# 全量测试（规则 + 双核心影子比对 + C++ MCTS + RL）
PYTHONPATH=core:. .venv/bin/python -m pytest core/tests/ rl/test_rl.py -q
```

更多细节参见 [docs/训练设计.md](docs/训练设计.md)、[docs/架构设计.md](docs/架构设计.md)、[docs/规则规格.md](docs/规则规格.md) 与 [docs/训练问题记录.md](docs/训练问题记录.md)。
