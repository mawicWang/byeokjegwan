# 碧蹄馆 · 电子版兵棋与 AlphaZero 训练平台

明信片兵棋《碧蹄馆》（1593 碧蹄馆之战）的完整电子化与 AI 研究实现：
**Godot 4 热座/观战 UI + C++17 单一规则核心（Python 薄适配层）+ OpenSpiel 兼容层 + MPS GPU 加速 AlphaZero + 实时 Elo 联赛看板**。
规则逐页转录自 DIY 素材规则书并实现全部勘误；UI 与核心严格分离，仅经 TCP JSON-lines API 交互。

---

## 快速开始（人机/热座游戏）

```bash
cd 碧蹄馆
./run_game.sh            # 启动 Godot UI（自动拉起 Python 核心服务）
```

- **新对局**：右侧「新对局」→ 设随机种子（同种子可复现）→ 可选勾选「车营炮击」。
- **底部提示条**：实时提示当前相位、可操作目标及下回合增援名单；无效点击给出橙色瞬时原因提示。
- **操作**：点击带淡白描边的己方棋子拿起 → 蓝格=移动、红敌人=攻击（明军骑兵晴天可 2 格奔袭）。可鼠标依次划过格子指定路径，悬停高亮格预览路线与步数，右键/ESC/点空白取消。
- **进场**：点下方候场区绿框棋子拿起 → 日军选上 `(2,0)` / 下 `(5,0)` 入口，明军自动选定 `(2,8)` → 走 1–2 格入场（或进场并攻击）。
- **棋子状态**：米白边框/绿字=列阵面，蓝灰边框/橙字=散乱面，压暗=本回合已行动，畏战徽章=不可进攻/移动。
- **人机对弈**（AI 接管一方，使用 C++17 `FastAZBot`）：
  ```bash
  PYTHONPATH= .venv/bin/python -u tools/az_play.py --port <服务端口> --side JP --ckpt runs_az/v2/checkpoint.pt --sims 128
  ```

依赖：Godot 4.x（本机 `/usr/local/bin/godot`）+ Python 3.10+（核心零依赖；RL 与看板使用 `.venv` 中的 PyTorch / NumPy / OpenSpiel）+ Apple Clang / `c++`（C++17 原生加速自动编译）。

---

## 目录结构

```text
core/bjg_core/    Python 薄适配层（静态数据/几何/UI obs 格式化/确定性 RNG 与 JSON 存读档，规则全走 bjg_fast）
core/bjg_fast/    C++17 单一规则核心（bjg_fast.cpp 规则引擎与事件流 + mcts_fast.cpp 批量 MCTS，导入自动编译）
core/server.py    TCP JSON-lines 服务（Godot UI 专用适配层）
core/tests/       全量规则回归 + 封装一致性校验（test_fast_shadow.py）+ C++ MCTS 校验（test_fast_mcts.py）
rl/               AlphaZero 训练与评测全家桶：
  bjg_env.py      固定动作表（20,879 动作）与空间/全局张量编码（[33,6,8] + [94]）
  bjg_spiel.py    OpenSpiel 显式随机机会节点封装（"python_bjg"）
  bjg_net.py      空间保留 Hex-ResNet（F.linear 融合 HexConv + 稀疏合法动作策略头）
  az_batched.py   C++ FastMCTSPool + A/B 双缓冲 MPS FP16 流水线 + 统一推理器 FastAZBot
  az_train.py     多进程并发自博弈 + KataGo Playout Cap + PFSP 梯度陪练 + 稀疏策略训练
  az_distill.py   Top 联赛 Bot 棋谱并行生成与 MPS GPU 教师蒸馏
  common.py       统一基础设施（设备选择、原子存盘、Bot 插件加载、联赛拉取）
  bots/           外部规则/搜索 Bot 插件目录（自动接入联赛与 PFSP 陪练池）
  test_rl.py      RL 编码、网络、公共组件与批量搜索单元测试
tools/            az_league.py（实时 Elo 联赛与 #perf 速度看板）、az_replay.py（Godot 直播回放）、az_play.py（人机对弈）
godot/            Godot 4.6 前端项目（纯渲染与交互，不含规则逻辑）
docs/             规则规格 / 架构设计 / 训练设计 / Bot 研究与迭代报告
runs_az/          AlphaZero 训练产物（checkpoint / TensorBoard / 棋谱 / 联赛记录，不入库）
run_game.sh       一键启动游戏
run_train.sh      一键启动 AlphaZero 训练（caffeinate 防休眠 + 断点续训）
```

---

## 单一规则核心架构

本项目以 `core/bjg_fast/bjg_fast.cpp` 作为**唯一规则事实源（Single Source of Truth）**，同时驱动 AlphaZero 训练/MCTS、教师蒸馏、实时 Elo 联赛、人机推理与 Godot UI；`core/bjg_core/` 仅作为面向 UI、OpenSpiel 与测试的薄适配层，不再重复实现规则逻辑。

> **任何游戏规则逻辑改动，只需更新 `core/bjg_fast/bjg_fast.cpp` 并重新编译，再运行全量测试与 Godot 冒烟校验即可。**

```bash
# 重新编译 C++17 原生库（原子替换，不影响运行中的后台训练/联赛）
bash core/bjg_fast/build.sh && bash core/bjg_fast/build_mcts.sh

# 规则测试 + 封装一致性校验 + C++ MCTS + RL 单测
PYTHONPATH=core:. .venv/bin/python -m pytest core/tests/ rl/test_rl.py -q

# UI ↔ 核心整局冒烟（headless，含存读档一致性）
/usr/local/bin/godot --headless --path godot -- --smoke
```

---

## AlphaZero 训练、蒸馏与实时 Elo 联赛

```bash
# 1. 启动正式训练（4×32=128 并发 C++ MCTS + MPS FP16 + KataGo PCR + PFSP，~50 局/分）
./run_train.sh runs_az/v2

# 2. 启动实时 Elo 联赛 & 训练速度监控看板（浏览器打开 http://127.0.0.1:8050，速度页 #perf）
PYTHONPATH= .venv/bin/python -u tools/az_league.py \
  --run runs_az/v2 --port 8050 --sims 48 --deep-sims 192 --deep-every 9 \
  --max-roster 32 --snapshot-every 3 --workers 6

# 3. 启动 TensorBoard（http://127.0.0.1:6006）
PYTHONPATH= .venv/bin/tensorboard --logdir runs_az/v2/tb --port 6006 --host 127.0.0.1

# 4. Godot 实时回放最新对局（需先启动 ./run_game.sh 获取端口）
PYTHONPATH= .venv/bin/python -u tools/az_replay.py --port <服务端口> --run runs_az/v2 --delay 0.15

# 5. 教师蒸馏（从联赛 Top Bot 生成棋谱并预热网络）
PYTHONPATH= .venv/bin/python -u rl/az_distill.py --run runs_az/v2 --games 600 --workers 8
```

核心特性详见 [docs/训练设计.md](docs/训练设计.md)：
- **全栈加速**：C++17 状态与 MCTS 引擎 + A/B 双缓冲异步 MPS FP16 推理 + 稀疏合法动作策略头，实测自博弈吞吐达 **~50 局/分（~6,000 sims/s，约 3,000 局/小时）**。
- **教师蒸馏 + PFSP 梯度陪练**：先通过 Top Bot 蒸馏快速跨过冷启动，再在 RL 阶段按联赛实时 Elo 匹配同段位 Bot 陪练（含速度加权与暖池保护）。
- **实时 Elo 联赛看板**：Bradley-Terry MLE 天梯与 95% 置信区间、选手悬停概览与详情页（`#player/<name>`）、192-sim 深搜对照、以及独立训练速度演化监控页（`#perf`）。

---

## 文档导航

- [规则规格](docs/规则规格.md)：完整数字化规则、勘误、素材冲突裁定、官方示例回归
- [架构设计](docs/架构设计.md)：分层设计、状态机、TCP 协议、进程生命周期、验证体系
- [训练设计](docs/训练设计.md)：AlphaZero 架构、双核心 C++17 加速、蒸馏、PFSP 与 Elo 联赛详解
- [训练问题记录](docs/训练问题记录.md)：训练过程中的关键问题排查与修复沉淀
- [Bot 架构研究](docs/bot_architecture_research.md) & [联赛迭代报告](docs/bot_league_iteration_report.md)：外部规则/搜索 Bot 体系与联赛演进记录

---

## 规则实现要点

- 勘误全实现：初始战意 5、第一回合日军强制先手、黄星周边 6 格/2 格结束阶段规则、侧翼抵消判定。
- 进场回合以规则书增援表为权威（棋子角标 3 处冲突已裁定并记录）。
- 单一拉锯战意轨（1–8）；雨天禁撤退/禁奔袭；畏战；车营炮击可选。
- 同种子 + 同动作序列 = 逐字节一致重放（RNG 状态入存档）。
