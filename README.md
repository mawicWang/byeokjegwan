# 碧蹄馆 · 电子版兵棋

明信片兵棋《碧蹄馆》（1593 碧蹄馆之战）的完整电子化实现：
Godot 4 热座对战 UI + 纯 Python 规则引擎 + Gymnasium 风格 RL 训练接口。
规则逐页转录自 DIY 素材规则书并实现全部勘误；UI 与核心严格分离，仅经 API 交互。

## 快速开始

```bash
cd 碧蹄馆
./run_game.sh            # 启动游戏（自动拉起 Python 核心服务）
```

- 新对局：右侧"新对局"→ 设随机种子（同种子可复现）→ 可选勾选"车营炮击"。
- 底部提示条：任何时刻都显示"现在该干什么"（当前相位+该点哪里/用哪个按钮），
  并预告下回合进场名单；无效点击会给出橙色瞬时提示说明原因，不会毫无反应。
- 操作：点击带淡白描边的己方棋子＝"拿起"（放大上浮+微亮）→ 此时才显示可下位置：
  蓝格=纯移动、红敌人=攻击（就地攻击，或走过去打；明军骑兵晴天可2格奔袭）。
  选路线：先用鼠标依次划过要走的格子（后台记录轨迹，不额外画线），再点蓝格/红敌人执行，
  移动并攻击按划过的路线走（地形翻面/士气按实际路线结算）；未划轨迹默认最短路线；
  右侧按钮逐条列出路线供精确选择。悬停高亮格/红敌人以蓝/橙线预览路径与步数。
  右键/ESC/点空白=放下取消。
  进场=点下方候场区绿框棋子拿起 → 日军第一步先点绿格选定入场点（上 (2,0) / 下 (5,0)
  两条线任选，该格为起点·0步不计步；选定前不显示落点），明军唯一入场点 (2,8)
  拿起时自动选定、无需点选；选定后从该点走1-2格点蓝格入场
  （红敌人=进场并攻击）；再点绿格换线/取消选定，右键取消；
  撤退/进占/炮击直接点高亮格（绿=进占，橙=撤退）。每步合法性由核心引擎严格校验。
- 候场区（棋盘正下方）：双方未上场棋子按阵营排开，每枚标注名字+列阵攻/防数值；
  绿框+「可进场」=进场回合已到（轮到本方行动时再加白框），「第N回合进场」=尚未轮到，
  「已阵亡」=移出游戏。进场=行动阶段的一次正常移动（从进场线首格走1-2格入战场），
  本回合未进场的棋子以后回合仍可进场。
- 棋子质感：纸板厚度+投影；米白边框=列阵面(正面)，蓝灰边框=散乱面(背面)；
  名字标签绿字=列阵、橙字=散乱；压暗=本回合已行动。
- 保存/读取：右侧按钮，存档在 Godot user://save.json。
- 规则摘要：右侧"规则摘要"按钮。

依赖：Godot 4.x（本机 /usr/local/bin/godot 已装 4.6.2）+ Python 3.10+（零第三方依赖）。

## 目录

```
core/bjg_core/    规则引擎（状态机/合法动作/战斗/事件流，零依赖，确定性可重放）
core/server.py    TCP JSON-lines 服务（UI 专用适配层）
core/tests/       27 项规则测试（含官方示例回归、进场/进占回归、勘误、千局冒烟）
rl/               BjgEnv（obs 198 维 / 40392 固定动作 + mask）+ 基线 + selfplay + ppo.py 训练器
godot/            Godot 4.6 项目（渲染/高亮/面板，不含规则逻辑）
tools/            素材管线 + api_demo.py 脚本对局 + model_play.py 模型玩家
docs/             规则规格 / 架构设计 / 训练框架指南
runs/             训练产物（checkpoint / eval_log / train.log）
run_game.sh       一键启动
run_train.sh      一键夜训练（防睡眠）
```

## 验证

```bash
# 规则测试（19 项）
/opt/homebrew/bin/python3.13 -m pytest core/tests -q
# RL 冒烟：1000 局随机 + 200 局启发式（掩码↔引擎合法性一一对应校验）
.venv/bin/python rl/selfplay.py --games 1000 --agent random
.venv/bin/python rl/selfplay.py --games 200 --agent heuristic
# UI↔核心整局冒烟（headless，含存读档一致性）
/usr/local/bin/godot --headless --path godot -- --smoke
```

当前全部通过：19 测试全绿；1000 局随机全终局（JP 518 / MING 482）；
200 局启发式（MING 183）；UI 冒烟 `SMOKE SAVE/LOAD OK` + `SMOKE OK`。

## 训练（PPO 自博弈，已实现）

```bash
./run_train.sh 10                 # 通宵训练10小时（caffeinate防睡眠），日志 runs/train.log
.venv/bin/python rl/ppo.py --iters 200 --games-per-iter 16   # 按迭代数训练
```

- 网络 195→256×2 MLP + 40446 动作头（mask 屏蔽非法）+ 价值头；GAE+clip PPO；
  对手池 self/random/heuristic 混合防策略循环；多进程收集对局。
- 防熵坍缩：无胜负对局（1200 步上限截断）剔除出训练；熵系数 `--ent-coef`（默认 0.02）；
  熵低于 `--min-entropy` 连续 5 迭代自动回滚最近评估 checkpoint。
  看板上 loss 接近 0 且 `loss/entropy` 崩到 0、`game/avg_steps` 暴涨 = 策略退化信号，
  应看 `eval/*` 胜率而非 loss 判断进步。
- 产物：`runs/ckpt_latest.pt`、`runs/ckpt_iter_N.pt`、`runs/eval_log.jsonl`
  （每 10 迭代对 random/heuristic 各 20 局评估）。
- 模型当玩家（与 UI 实时对弈，人操另一方）：

```bash
.venv/bin/python tools/model_play.py --port <服务端口> --side JP --ckpt runs/ckpt_latest.pt
```

- 脚本观战/演示：`tools/api_demo.py --port <端口>`（双方启发式或随机）。
- 训练曲线看板（TensorBoard）：

```bash
.venv/bin/python tools/tb_export.py --watch &        # 日志→看板数据，每30秒增量刷新
.venv/bin/tensorboard --logdir runs/tb --port 6006   # 浏览器打开 http://127.0.0.1:6006
```

  曲线分组：`winrate/*`（对局胜率）、`eval/*`（vs random/heuristic 评估胜率）、
  `loss/*`（total/policy_grad/value/entropy）、`game/avg_steps`。
- `.venv`（Python 3.13 + numpy + gymnasium + torch）已就绪，`gym.make("Bjg-v0")` 可用。
  pip 请用阿里云镜像。详见 [docs/训练框架指南.md](docs/训练框架指南.md)。

## 文档

- [规则规格](docs/规则规格.md)：完整数字化规则、勘误、素材冲突裁定、官方示例回归
- [架构设计](docs/架构设计.md)：分层、状态机、TCP 协议、进程生命周期、验证体系
- [训练框架指南](docs/训练框架指南.md)：env 接口、动作/观测编码、本机训练建议

## 实现要点

- 勘误全实现：初始战意 5、第一回合日军强制先手、黄星周边 6 格/2 格结束阶段规则。
- 进场回合以规则书增援表为权威（棋子角标 3 处冲突已裁定并记录）。
- 单一拉锯战意轨（1–8）；雨天禁撤退/禁奔袭；畏战；车营炮击可选。
- 同种子 + 同动作序列 = 逐字节一致重放（RNG 状态入存档）。