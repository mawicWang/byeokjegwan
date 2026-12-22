# 面向非对称随机六角格兵棋的协同演化 AlphaZero：以《1593 碧蹄馆之战》为例

> **Co-Evolutionary AlphaZero for Asymmetric Stochastic Hex-Grid Wargames: A Case Study on *The Battle of Byeokjegwan (1593)***
>
> **项目仓库**：[mawicWang/byeokjegwan](https://github.com/mawicWang/byeokjegwan) · **在线试玩**：Godot 4 Web + WASM + ONNX Runtime Web · **日期**：2026 年 12 月

---

## 摘要 (Abstract)

现代深度强化学习在围棋、国际象棋与将棋等对称确定性完全信息博弈中已取得超人水平，但在**非对称、显式随机、多阶段串联决策**的战术六角格兵棋（Hex-Grid Tactical Wargames）中仍面临严峻挑战：纯自博弈（Pure Self-Play）极易在强非对称阵营上陷入局部均衡坍塌，庞大的稀疏离散动作空间会导致策略头参数严重膨胀，且传统 Python 规则引擎难以支撑消费级硬件上的高吞吐蒙特卡洛树搜索（MCTS）。

本文以 1593 年万历朝鲜战争题材的明信片兵棋《碧蹄馆之战》（$6 \times 8$ `odd-r` 六角格、15 枚非对称部队、20,879 维固定离散动作空间）为研究对象，提出了一套完整的**单事实源全栈加速与协同演化 AlphaZero 框架**：
1. **单事实源 C++17 核心与异步 MPS 流水线**：构建 `bjg_fast.cpp` 单一规则核心与 Arena 内存池批量 MCTS（`mcts_fast.cpp`），结合 A/B 双缓冲异步 Apple Silicon MPS FP16 推理、规范状态哈希缓存与 KataGo Playout Cap Randomization（PCR），将自博弈吞吐从纯 Python 基线的 850 sims/s 提升至 **7,817 sims/s（9.2× 加速）**；
2. **“减头增脑” `BjgNetV2` 神经架构**：针对旧版 `BjgNet v1` 高达 87.3% 参数被非结构化全连接策略头占据的瓶颈，提出**将棋式 118 平面空间分解策略头 + 秩 32 低秩残差头**，并将节省的参数重分配至引入 KataGo 全局池化偏置的 `HexResBlockV2` 主干（主干占比由 10.6% 提升至 44.9%）；
3. **协同演化联赛驱动训练范式**：在包含 **51 个零神经网络纯算法 Bot**（涵盖 6 大经典搜索/演化流派，最高达 6–8 层 C++17 Ballard Star1 + 动态 CVaR 期望极小极大搜索）的实时 Bradley-Terry MLE 联赛中，采用**教师蒸馏 + 暖池保护（Warm-Pool）+ 速度加权 PFSP**打破纯自博弈平台期。

在跨越 **48 个赛季、26,533 场正式对局、261 名历史选手**的统一 Bradley-Terry 最大似然评测中，我们的最终模型 **`v3_iter_0129_s192` 达到 1674.5 ± 69.2 Elo**（较冷启动 `iter_0000` 提升 **+974.5 Elo**，较随机基线提升 **+1,328.6 Elo**，较强启发式基线提升 **+648.0 Elo**）：
- **架构消融**：`BjgNetV2` 在**总参数量减少 26.6%**（2.36M vs. 3.22M）的前提下，较 `BjgNet v1` 峰值（1504.4 Elo）提升 **+170.1 Elo**；
- **超越教师**：经过 129 轮自博弈与 PFSP 强化学习，`BjgNetV2` 较蒸馏起点（1514.8 Elo）再涨 **+159.7 Elo**，全面超越全部 51 个纯算法 Bot（包括事后升级的 8-ply C++17 旗舰 `RiskMiaosuan_v3.0.0`，1639.4 Elo），并占据当前赛季活跃榜前 10 席中的 9 席；
- **博弈平衡发现与端侧部署**：联合 MLE 首次定量揭示原版规则存在 **+96.4 Elo 的明军结构性先手/编制优势**（总胜率 62.6% vs. 37.4%）；冠军模型已导出为 **10.11 MB ONNX + Emscripten WASM**（最大 logit 误差 $6.68 \times 10^{-6}$），实现零后端浏览器端实时对弈。

**关键词**：AlphaZero；六角格兵棋；空间分解策略头；协同演化强化学习；PFSP；Bradley-Terry MLE；Apple Silicon MPS

---

> **Abstract (English)**: While AlphaZero-style reinforcement learning has mastered symmetric, deterministic board games such as Go and Chess, asymmetric stochastic hex-grid tactical wargames pose distinct obstacles: severe cold-start collapse under pure self-play, parameter bloat in large sparse discrete action spaces, and low simulation throughput on consumer hardware. Using the historical postcard wargame *The Battle of Byeokjegwan (1593)* ($6\times 8$ odd-r hex grid, 20,879 discrete actions, multi-phase follow-up state machine) as a testbed, we present a co-evolutionary AlphaZero framework built on a single-source-of-truth C++17 rule/MCTS engine and an A/B double-buffered Apple Silicon MPS FP16 pipeline (achieving 7,817 sims/s, a 9.2× speedup over Python). Architecturally, we introduce `BjgNetV2`, replacing an unstructured dense policy head (87.3% of parameters in v1) with a Shogi-style 118-plane factorized spatial policy head plus a rank-32 low-rank residual head and a KataGo-style global-pooling Hex-ResNet trunk. Trained via teacher distillation, warm-pool protection, KataGo Playout Cap Randomization, and speed-weighted PFSP against a live 51-bot zero-neural-network algorithmic ecosystem, our model reaches **1674.5 ± 69.2 Elo** across **26,533 unified Bradley-Terry MLE league games**—gaining **+170.1 Elo** over `BjgNet v1` with **26.6% fewer parameters**, surpassing all 51 hand-crafted and 8-ply C++17 search bots, quantifying a **+96.4 Elo** structural Ming faction advantage, and deploying to the browser as a 10.11 MB ONNX + WASM package.

---

## 1. 引言 (Introduction)

以 AlphaZero [1] 和 KataGo [2] 为代表的“神经网络 + 蒙特卡洛树搜索（MCTS）”范式在围棋、国际象棋和将棋等经典棋类中取得了里程碑式成功。然而，桌面兵棋（Hex-and-Counter Wargames）作为军事推演与组合战术决策的重要载体，其数学结构与传统棋类存在本质差异：

1. **强非对称阵营与差异化胜利路径**：在《碧蹄馆之战》中，明军（`MING`）仅 6 枚算子，其中 5 枚为晴天可 2 格奔袭的辽东铁骑；日军（`JP`）共 9 枚步兵算子，依托山丘高地与多波增援构建防线。双方围绕单一拉锯战意轨（1–8）、黄星 7 格控制区与主将斩首展开高度非对称博弈。
2. **显式随机性与多阶段串联决策（Follow-up Phases）**：战斗掷骰受山丘高地（2d6 取大/取小）、溪流/石桥、侧翼包围与阵型（列阵/散乱）耦合影响；单次进攻后还会触发归属守方的战败处置（`combat`：翻面/撤退/阵亡）与归属攻方的逐单位进占（`advance`），形成变长微阶段状态机。
3. **超大稀疏离散动作空间**：枚举“单位 × 路径 × 攻击目标”及微阶段选项产生 **20,879** 个离散动作，但任意单步的平均合法动作数仅约 **30** 个（稀疏度 > 99.85%）。直接采用全连接策略头不仅造成 87% 以上的参数浪费，还导致低频合法动作缺乏空间泛化能力。
4. **纯自博弈的冷启动与阵营坍塌**：在我们的早期纯自博弈实验（`main1` 与 `v2` 蒸馏前）中，网络连续 200 余轮停滞在 827–946 Elo，执弱势阵营（日军）对基础启发式胜率长期为 **0/10**，无法靠自身探索发现“死守黄星 7 格 + 封堵退路 + 畏战锁死”等长程复合战术。

为系统解决上述难题，本文设计并实现了一套**工程与算法深度耦合的协同演化 AlphaZero 平台**。在 48 个赛季、26,533 场真刀真枪的实时联赛军备竞赛中，神经网络与 51 个零神经网络纯算法 Bot 交替登顶、相互倒逼进化，最终以 `BjgNetV2`（2.36M 参数）实现全面超越，为中小算力（单台 Apple Silicon Mac）上攻克复杂战术兵棋提供了可复现的完整范式。

---

## 2. 问题建模与《碧蹄馆》博弈形式化

我们将《碧蹄馆之战》形式化为有限时域、双人零和、显式随机完全信息扩展式博弈（Explicit-Stochastic Two-Player Zero-Sum Extensive-Form Game）：
$$\mathcal{G} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}_{\text{turn}}, \mathcal{P}_c, \mathcal{T}, R \rangle$$
其中状态空间 $\mathcal{S}$ 定义在 $6 \times 8$ `odd-r` 尖顶六角格棋盘（48 个有效格）上，完整包含 15 枚双面算子状态、8 回合时钟、晴/雨天气、1–8 单一拉锯战意轨以及微阶段队列；所有随机事件（天气骰、战斗骰、重整骰）在 OpenSpiel 兼容层（`rl/bjg_spiel.py`）与 C++17 核心中均显式建模为精确概率分布的机会节点 $\mathcal{P}_c$。

| 博弈维度 | 具体规格与规则特征 |
| :--- | :--- |
| **棋盘拓扑** | $6 \times 8$ `odd-r` 六角格（48 完整格）；4 处山丘高地（小丸山、西山岭、望客岘、东南丘）、19 条溪流格边、1 处石桥 `(2,0)–(2,1)`、黄星胜利区 `(2,2)` 及周边 6 格 |
| **阵营编制** | **明军（6 枚）**：5 骑兵（查大受、李如柏、李如梅、张世爵、主将李如松）+ 1 步兵车营（杨元）；**日军（9 枚）**：全步兵（立花统虎、黑田长政、总大将小早川隆景、重将宇喜多秀家等） |
| **状态机相位** | `setup` $\to$ 每回合 `act` $\rightleftarrows$ `[bombard]` $\rightleftarrows$ `combat`（守方败后选翻面/撤退/阵亡）$\rightleftarrows$ `advance`（攻方逐单位进占）$\to$ `gameover` |
| **核心勘误规则** | 初始日军战意 = 5；第 1 回合日军强制先手；回合末明军占黄星 7 格 $\Rightarrow$ 日军士气 $-1$，黄星 2 格内无明军 $\Rightarrow$ 日军士气 $+1$ |
| **终止条件** | 战意 $<1$（明胜）或 $>8$（日胜）；李如松阵亡（日胜）；小早川隆景或宇喜多秀家阵亡（明胜）；第 8 回合结束按战意轨 $\ge 5$ 日胜 / $\le 4$ 明胜 |
| **动作空间** | 裁剪步兵无效 2 格奔袭与死动作后共 **20,879** 个固定离散动作（由旧版 40,392 精简 48.3%）；平均合法分支因子 $\bar{b} \approx 30$ |
| **对局尺度** | 26,533 场实战统计：平均 **94.1 决策步**（范围 13–147 步），平均 **6.87 回合** |

---

## 3. 单事实源系统架构与全栈加速引擎

为彻底消除“Python 教学引擎与 C++ 训练引擎规则分叉”的隐患，同时释放单机消费级硬件算力，系统采用 **C++17 单一规则核心（Single Source of Truth）** 驱动全部上层消费者（训练、联赛、UI、Web 部署）：

```mermaid
flowchart TB
    subgraph SSoT["C++17 单一规则与搜索核心 (core/bjg_fast/)"]
        FAST["bjg_fast.cpp<br/>168B POD FastState · 合法动作 · 状态转移 · 观测张量"]
        MCTS["mcts_fast.cpp<br/>32B Arena MCTSNode · 8B Edge · 2-Way 状态缓存 · Virtual Loss"]
        FAST -. "inline -O3" .-> MCTS
    end

    subgraph Consumers["多端统一消费者"]
        PY["core/bjg_core/ 薄适配层<br/>RNG 回调 · 事件流 · JSON 存读档"]
        SPIEL["rl/bjg_spiel.py<br/>OpenSpiel EXPLICIT_STOCHASTIC"]
        GODOT["Godot 4.6 UI<br/>TCP JSON-lines / 实时回放"]
        WASM["WebAssembly + ONNX Web<br/>GitHub Pages 零后端试玩"]
    end

    subgraph Train["MPS GPU 异步协同演化训练 (rl/ & tools/)"]
        BATCH["az_batched.py<br/>4×32=128 并发局 · A/B 双缓冲 FP16 · KataGo PCR"]
        NET["BjgNetV2 (MPS FP16/FP32)<br/>Hex-ResNet + GPool + 118 空间策略平面"]
        LEAGUE["tools/az_league.py (6-Worker)<br/>Bradley-Terry MLE · 51 纯算法 Bot · PFSP 陪练源"]
    end

    FAST --> PY --> GODOT
    FAST --> SPIEL --> LEAGUE
    FAST --> WASM
    MCTS --> BATCH <--> NET
    NET -. "ONNX 10.11MB" .-> WASM
    LEAGUE -. "实时 Elo & 速度加权 PFSP" .-> BATCH
```

### 3.1 C++17 原生引擎与 Arena MCTS 优化
- **POD 状态与零分配搜索**：`EngineState` 压缩为紧凑 POD 结构体，`memcpy` 克隆提速 **150.7×**，`clone+apply_action` 提速 **450×**，观测张量构建提速 **73×**。`mcts_fast.cpp` 采用预分配扁平 Arena 池（32 字节 `MCTSNode` + 8 字节 `MCTSEdge`），彻底消除 Python GC 抖动。
- **2-Way 组相联规范状态哈希缓存**：将非激活微阶段字段清零后经 SplitMix64 混合哈希索引，避免重复神经网络评估。在 `runs_az/v2` 与 `runs_az/v3` 长跑训练中实测缓存命中率稳定在 **37.6%–47.8%**。
- **A/B 双缓冲异步 MPS FP16 流水线**：单工作进程内维护 A、B 两组独立搜索树（4 进程 × 32 局 = **128 局并发**）。当 A 组叶子节点在 Apple Silicon MPS 上执行 FP16 `forward_embed` 时，CPU 同步在 C++ 中完成 B 组的树选择与回传，并辅以**自适应 Virtual Loss 尾局填充**消除尾局 GPU 饥饿。
- **KataGo Playout Cap Randomization (PCR)** [2]：训练期 65% 步数执行低预算快搜（仅用于价值训练），35% 步数执行全预算深搜（128 或 256 次模拟，生成高质量策略与价值监督目标），在不牺牲策略质量的前提下大幅提高采样通量。
- **统一推理器 `FastAZBot`**：训练评估、联赛循环赛与人机对弈全链路统一复用 C++ `FastMCTSPool`（`VL=8` + 稀疏策略打分），将 192-sim 单边局耗从 46.95s 压缩至 **4.1–10.9s**（约 5–7× 提速）。

---

## 4. 状态编码与“减头增脑” `BjgNetV2` 神经架构

### 4.1 覆盖微阶段的视角旋转状态编码
为令双阵营共享同一套网络权重，观测张量始终以**当前决策方**为 `own`、对手为 `enemy`，并将战意轨正向归一化为 $m_{\text{pov}} = \frac{m-1}{7}$（日军）或 $\frac{8-m}{7}$（明军）。完整观测由两部分构成：
- **空间棋盘张量 `board [33, 6, 8]`**：包含静态地形（山丘、黄星、7 格区、2 格区、石桥与 6 方向溪流/石桥格边，共 17 平面）、视角入场口（2 平面）、动态单位属性（列阵/散乱、攻/防、激活、骑兵、畏战、主将，共 10 平面）、**敌方下回合威胁图**（平面 29：未激活敌军攻击半径 2，晴天骑兵半径 3），以及 **3 个微阶段 Follow-up 专属平面**（平面 30：`combat_defender_cell`；平面 31–32：`advance_unit_cell` 与 `advance_target_cell`）。该设计彻底消除了不同战败守方或进占单位在状态缓存中的哈希与观测碰撞。
- **全局特征向量 `global [94]`**：包含回合进度、天气、归一化战意、6 相位 one-hot、阵营身份（保留非对称先验）、进占队列、双方候场兵力与入口可用率、停手标志，以及 15 枚单位各 5 维的状态块（`offboard_ready / dead / fear / onboard / formed`）。

> **对称性约束**：由于地形与双方撤退方向均非对称，训练过程**严格禁止**棋盘镜像或旋转数据增强。

### 4.2 融合 GEMM 六角卷积与 KataGo 全局池化残差块
在 `odd-r` 坐标系下，奇偶行的 6 邻域偏移不同。`HexConv` 预计算静态索引表 $\mathcal{N} \in \{0,\dots,47\}^{7 \times 48}$（6 方向 + 自身，越界回指自身），并将 7 方向线性变换融合为单次原生 `F.linear` GEMM：
$$\mathbf{y}_i = \mathbf{b} + \mathbf{W}_{\text{fused}} \cdot \operatorname{concat}\!\left(\mathbf{x}_{\mathcal{N}_0(i)}, \dots, \mathbf{x}_{\mathcal{N}_6(i)}\right)$$
在 `BjgNetV2` 中，我们将残差块升级为 `HexResBlockV2`：在每个残差块内同时注入全局向量 $g \in \mathbb{R}^{128}$ 生成的 **FiLM 仿射调制** $(\gamma, \beta)$ 以及 **KataGo 式全局池化通道偏置**（拼接全图 48 格通道均值与最大值经两层 MLP 映射后广播回每格），使任意六角格在单层内即可感知全图主将危局与黄星争夺态势：
$$\mathbf{h} = \operatorname{ReLU}(\operatorname{GN}(\operatorname{HexConv}_1(\mathbf{x}))), \quad \mathbf{h}' = \mathbf{h} + \operatorname{MLP}_{\text{gpool}}\!\left([\operatorname{mean}(\mathbf{h}) \,\|\, \max(\mathbf{h})]\right)$$
$$\mathbf{x}_{\text{out}} = \operatorname{ReLU}\!\left(\mathbf{x} + (1 + \boldsymbol{\gamma}(g)) \odot \operatorname{GN}(\operatorname{HexConv}_2(\mathbf{h}')) + \boldsymbol{\beta}(g)\right)$$

### 4.3 将棋式 118 平面空间分解策略头（“减头增脑”）
分析初代 `BjgNet v1`（`ch=64, 4 blocks`）的参数分布后，我们发现了一个严重的结构失衡：全网 3,216,472 个参数中，高达 **2,809,535（87.3%）** 消耗在将展平特征映射到 20,879 维动作的稠密全连接层上，而真正负责空间战术推理的 Hex-ResNet 主干仅占 **340,608（10.6%）**！

受将棋/国际象棋空间动作平面编码启发，`BjgNetV2`（`ch=96, 6 blocks`）将 20,879 个动作分解到 **118 个语义空间平面**（$118 \times 48 = 5,664$ 槽位，由 $1\times 1$ 卷积直接在 48 格上平移共享输出）+ 225 个 `unit × target` 对战槽 + 杂项/动作类别槽，共构成特征向量 $\phi_\theta(s)$。每个动作 $a$ 静态映射至 2–6 个语义槽集合 $S(a)$（例如 2 格奔袭攻击分解为“动作类别 + 落脚格 + 攻击目标格 + 单位对战对 + 中转格 + 进入方向”），并施加方差归一化系数 $1/\sqrt{|S(a)|}$；同时叠加一个轻量 **Rank-32 低秩残差头**以捕捉 `(unit, dest, target)` 三元非加性交互：
$$z_\theta(s, a) = \frac{1}{\sqrt{|S(a)|}} \sum_{j \in S(a)} \phi_\theta(s)_j + \mathbf{u}_\theta(s)^\top \mathbf{v}_a + b_a$$
训练与推理均采用**稀疏合法动作掩码前向/反向**：仅在当前局面的合法动作子集 $\mathcal{A}_{\text{legal}}(s)$ 上通过索引查表计算 logits 与交叉熵损失，使推理阶段 GPU→CPU 拷贝量降低 **163×**、策略头计算量降低 **600×**：
$$\mathcal{L}(\theta) = -\sum_{a \in \mathcal{A}_{\text{legal}}(s)} \pi_{\text{MCTS}}(a|s) \log \operatorname{softmax}_{\mathcal{A}_{\text{legal}}(s)}\!\left(z_\theta(s)\right)_a + \left(v_\theta(s) - z\right)^2$$

| 网络架构 | 通道 × 层数 | 主干参数（占比） | 策略头参数（占比） | 价值头参数（占比） | 总参数量 | 峰值 Elo (192 sims) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BjgNet v1`** (`runs_az/v2`) | `64 × 4` | 340,608 (**10.6%**) | 2,809,535 (**87.3%**) | 66,329 (2.1%) | 3,216,472 | 1504.4 ± 65.2 |
| **`BjgNetV2`** (`runs_az/v3`) | `96 × 6` (+GPool) | **1,061,152 (44.9%)** | **1,018,450 (43.1%)** | **281,137 (11.9%)** | **2,360,739 (−26.6%)** | **1674.5 ± 69.2 (+170.1)** |

![Figure 2: Parameter Allocation and Elo Comparison](figures/fig2_arch_params.svg)

---

## 5. 协同演化训练范式与零神经网络对手生态

### 5.1 纯自博弈的平台期与 51 位零神经网络 Bot 军团
在早期纯自博弈（`main1` 及 `v2` 前 120 轮）中，模型长期停滞在 827–946 Elo，执日军对启发式 0/10 败北。与此同时，我们在独立研究分支中系统构建了 **51 个 100% 零神经网络的纯算法兵棋 Bot**（全部通过 OpenSpiel 接口热加载入盟），横跨六大经典博弈算法流派：
- **精确随机树搜索**：Expectiminimax + Ballard Star1/Star2 机会节点剪枝 [3] + 置换表（TT）+ Killer/History 排序；
- **风险敏感决策**：非对称动态 CVaR 尾部风险测度（顺风 1.45× 厌恶主将暴毙，逆风 1.38× 搏命斩首）；
- **战略态势状态机与模式包**：受 *Unity of Command* 启发的离散战法包与“庙算”5 战略态势状态机（护主/斩首/终局保线/士气压制/黄星锁控）；
- **离线纯数学参数进化**：L2 逻辑回归 Texel Tuning、闭式岭回归 48 格位置表（PST）与双边扰动 SPSA 实战进化；
- **长视界与低预算搜索**：随机束搜索（Stochastic Beam）、Gumbel 序贯折半 MCTS [4]、GRAVE+MAST+LGR 通用博弈 MCTS、滚动时域演化规划（RHEA）及 MicroRTS 逐单位坐标下降 PGS；
- **C++17 原生 6–8 层旗舰**：最终构建无耦合 C++17 零神经网络搜索引擎（`_cpp_bot_engine.cpp`，270 万节点/秒，131,072 槽跨步持久 TT，T7–T8 残局自动延伸至 8-ply），孵化出巅峰纯算法旗舰 **`RiskMiaosuan_v3.0.0`（1639.4 Elo）**。

### 5.2 两代教师蒸馏、暖池保护与速度加权 PFSP
借助上述高水平纯算法军团，我们形成了“**蒸馏跨过冷启动 → 暖池防遗忘 → 速度加权 PFSP 持续破壁**”的协同演化闭环：
1. **教师蒸馏（`rl/az_distill.py`）**：在 `v2` 阶段从 Top-8 纯 Python Bot 采集 600 局（58,637 步，验证集 Top-1 70.3%）；在 `v3` 阶段从 4 个 C++17 v4 旗舰（`CppRiskMiaosuan_v4`、`CppSPSADeep_v4`、`CppFortress_v4`、`CppMCTS_v4`）采集 600 局（89,422 步，验证集 Top-1 52.5%、vloss 0.3562），以合法动作标签平滑（$\varepsilon=0.08$）预热 `BjgNetV2`，开局即达 **1514.8 Elo**。
2. **暖池保护（Warm-Pool Protection）**：蒸馏后若立即在空回放池上做 RL 更新，少量早期自博弈对局会迅速覆盖蒸馏先验引发灾难性遗忘。设置 `--min-buffer 8000` 与低学习率（`lr = 1e-4`）后，回放池蓄满 8,000+ 局多样化步数再启动梯度步，彻底消除遗忘掉点。
3. **速度加权 PFSP（Prioritized Fictitious Self-Play）** [5]：自博弈期间 35% 对局从实时联赛中按与当前 AI 的 Elo 距离和推理速度联合加权采样对手（仅采集 AI 视角样本防止策略污染）：
   $$w_i \propto \frac{\exp\!\left(-|\text{Elo}_i - \text{Elo}_{\text{AI}}| / \tau\right)}{\max\!\left(1.0,\; \bar{t}_{\text{side}, i}\right)}$$
   该机制既保证了陪练难度始终处于“最近发展区”，又避免极慢 Bot 拖垮 MPS 训练吞吐。

### 5.3 含阵营偏差项的联合 Bradley-Terry MLE 实时联赛
由于自博弈训练损失随样本分布漂移而不具单调可比性，我们构建了 6-worker 实时循环赛系统（`tools/az_league.py`），在 48 个赛季中累计完成 **26,533 场**交换先后手对局，并通过带 L2 正则的联合 Bradley-Terry 最大似然估计同时拟合全体选手实力 $\theta_i$ 与明军结构性阵营优势 $\delta_{\text{MING}}$：
$$P(\text{JP}_i \text{ defeats } \text{MING}_j) = \frac{1}{1 + 10^{-(\theta_i - \theta_j - \delta_{\text{MING}}) / 400}}$$
并基于 Fisher 信息矩阵对角逆计算每位选手的 95% 置信区间（统一锚定 `iter_0000 = 700.0 Elo`）。

---

## 6. 实验结果与深度分析

### 6.1 跨越 48 赛季的协同演化军备竞赛（26,533 场实战）

表 1 给出了全部关键里程碑选手在 26,533 场对局上的**统一全局 Bradley-Terry MLE 评级**（统一锚定 `iter_0000 = 700.0`），图 1 展示了 `v2` 与 `v3` 训练过程中的完整 Elo 演化曲线及纯算法基准线。

| 世代 / 类别 | 代表选手 | 统一 BT-MLE Elo (±95% CI) | 对局数 | 总胜率 | 执日军胜率 | 执明军胜率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 随机基线 | `Random` | `345.9 ± 301.0` | 66 | 0.0% | 0.0% | 0.0% |
| 冷启动锚点 | `iter_0000` (v1 未训) | `700.0 ± 119.0` | 94 | 17.0% | 14.9% | 19.1% |
| 纯自博弈平台期 | `iter_0060` / `iter_0120` | `946.4` / `827.1` | 148 / 202 | 31.1% / 10.9% | 25.7% / 10.9% | 36.5% / 10.9% |
| 领域启发式基线 | `StrongHeuristic` | `1026.5 ± 56.2` | 2,121 | 22.3% | 20.4% | 24.2% |
| 纯 Python 算法军团 (43 席) | `FortressStar_v2` / `RiskMiaosuan_v1_1` | `1392.8` / `1388.9` | 402 / 378 | 61.9% / 61.9% | 45.8% / 55.6% | 78.1% / 68.3% |
| `BjgNet v1` + 蒸馏 + PFSP (48 sims) | `iter_0153` | `1281.8 ± 66.7` | 340 | 50.3% | 45.9% | 54.7% |
| `BjgNet v1` + 蒸馏 + PFSP (192 sims) | `iter_0270_s192` | `1504.4 ± 65.2` | 342 | 52.9% | 32.7% | 73.1% |
| C++17 纯算法 v4 (4–5-ply, 教师池) | `CppRiskMiaosuan_v4` / `CppSPSADeep_v4` | `1544.7` / `1538.6` | 582 / 636 | 55.2% / 56.0% | 43.6% / 42.8% | 66.7% / 69.2% |
| C++17 纯算法 v3.0 (6–8-ply + Star1) | `RiskMiaosuan_v3.0.0` | `1639.4 ± 56.7` | 2,644 | 53.7% | 38.2% | 69.2% |
| `BjgNetV2` 仅蒸馏 (iter 0, 48 / 192 sims) | `v3_iter_0000` / `_s192` | `1462.6` / `1514.8` | 58 / 487 | 46.6% / 48.7% | 27.6% / 34.4% | 65.5% / 63.0% |
| `BjgNetV2` + RL + PFSP (48 sims) | `v3_iter_0135` | `1611.9 ± 84.4` | 130 | 50.0% | 32.3% | 67.7% |
| **`BjgNetV2` + RL + PFSP (192 sims)** | **`v3_iter_0129_s192`** | **`1674.5 ± 69.2`** | **323** | **53.6%** | **34.6%** | **72.7%** |
| **`BjgNetV2` + RL + PFSP (192 sims)** | **`v3_iter_0135_s192`** | **`1674.0 ± 69.3`** | **324** | **53.1%** | **37.0%** | **69.1%** |

![Figure 1: Co-Evolutionary Elo Progression](figures/fig1_elo_evolution.svg)

从表 1 与图 1 可以清晰观察到四个阶段的“神经网络 ↔ 纯算法”交替反超：
- **第一阶段（S01–S09）**：纯 Python 算法军团全面压制未蒸馏的 `BjgNet v1`（最高达 ~1393 Elo）；
- **第二阶段（S10–S15）**：`BjgNet v1` 引入 Top-8 蒸馏 + 暖池 + PFSP 后爆发式跃升，以 `iter_0270_s192`（1504.4 Elo）将全部 43 个 Python Bot 清出活跃榜；
- **第三阶段（S16–S25）**：纯算法阵营引入 C++17 引擎 + Ballard Star1 + 动态 CVaR + 残局 8-ply 延伸发起反攻，`CppRiskMiaosuan_v4`（1544.7 Elo）与 `RiskMiaosuan_v3.0.0`（1639.4 Elo）先后重夺榜首；
- **第四阶段（S26–S47）**：`BjgNetV2` 完成“减头增脑”架构重构并经 C++ v4 蒸馏 + 256-sim RL + PFSP 进化，连续 **22 个赛季**包揽冠军，最终以 `v3_iter_0129_s192`（1674.5 Elo）与 `v3_iter_0135_s192`（1674.0 Elo）占据活跃榜前 10 中的 9 席，仅 `RiskMiaosuan_v3.0.0`（#10）成为唯一存活的零神经网络选手。

### 6.2 核心消融结论
1. **架构消融（`BjgNet v1` vs. `BjgNetV2`）**：在同等 192-sim 搜索预算下，`BjgNetV2` 将参数量从 3.22M 缩减至 2.36M（**−26.6%**），却将峰值棋力从 1504.4 提升至 1674.5 Elo（**+170.1 Elo**）。这验证了在稀疏大动作空间兵棋中，空间平移共享的分解策略头与全局池化主干远比稠密线性投影具有更高的参数效率与泛化能力。
2. **强化学习突破教师上限**：`v3` 蒸馏起点（1514.8 Elo）略低于其最强教师 `CppRiskMiaosuan_v4`（1544.7 Elo）；但仅经 ~19,000 局（11.4 小时单机 Apple Silicon）AlphaZero 自博弈与 PFSP 训练后，棋力净增 **+159.7 Elo**，不仅领先最强教师 **+129.8 Elo**，更反超未参与蒸馏的更强 8-ply C++ 旗舰 `RiskMiaosuan_v3.0.0` **+35.1 Elo**。
3. **测试时搜索缩放（Test-Time Scaling）**：将 MCTS 模拟数从 48 次提升至 192 次（4× 算力），在蒸馏起点带来 **+52.2 Elo**（1462.6 → 1514.8），在充分训练的 `v3_iter_0135` 上进一步扩大至 **+62.1 Elo**（1611.9 → 1674.0），表明 `BjgNetV2` 的价值头与策略先验在大深度搜索下具有优异的校准性。

### 6.3 训练收敛性与 Apple Silicon MPS 吞吐表现

![Figure 3: Training Convergence and Self-Play Throughput](figures/fig3_training_dynamics.svg)

图 3 记录了 `runs_az/v2`（19,719 局，4.85 小时）与 `runs_az/v3`（19,072 局，11.38 小时，256-sim 深搜）的真实训练遥测：
- **策略收敛更优**：`v3` 的稀疏合法动作策略交叉熵从蒸馏后的 ~1.82 稳步下降至 **1.714**（显著优于 `v2` 终值 1.861）；
- **全栈吞吐加速**：在单台 Apple Silicon 设备上，`v3` 在 256-sim 重载下仍维持 **7,817 sims/s 均值吞吐**（峰值 38,211 sims/s，平均 30.8 局/分），较早期纯 Python + CPU 基线（850 sims/s）提升 **9.2×**；2-way 状态缓存命中率稳定在 **37.6%–38.8%**，直接节省近四成神经网络推理开销。

### 6.4 26,533 局实战揭示的博弈平衡性与终局结构

![Figure 4: Empirical Victory Modes and Faction Asymmetry](figures/fig4_asymmetry_winreasons.svg)

对全部 26,533 场高水平联赛对局的统计分析（图 4）为兵棋规则设计提供了罕见的大样本定量证据：
- **显著的明军结构性优势**：全样本明军胜率高达 **62.56%**（16,581 胜），日军仅 **37.44%**（9,922 胜）；联合 Bradley-Terry MLE 剥离选手实力差异后，定量测得明军存在 **+96.4 Elo** 的固有规则优势，且该现象在 Python Bot、C++ 8-ply 与 `BjgNetV2` 各梯队中高度一致（顶级 `v3_iter_0129_s192` 执明军胜率 72.7%、执日军 34.6%）。
- **终局路径分布**：**38.3%**（10,152 局）打满 8 回合由战意轨定胜负（`turn8_track`）；**25.8%**（6,826 局）以日军士气崩溃告终（`morale_below_1`），而明军士气崩溃（`morale_above_8`）仅占 **5.4%**（1,434 局）——这印证了日军一旦未能及时清除黄星 7 格内的明军高速骑兵，士气将面临不可逆的雪崩；主将斩首合计占比 **30.5%**（李如松阵亡 14.5%、小早川隆景阵亡 14.3%、宇喜多秀家阵亡 1.7%），体现了该兵棋高度紧张的“斩首与护主”战术张力。

### 6.5 零后端 WebAssembly + ONNX 浏览器端部署
为实现研究成果的零门槛交互验证，我们将第 47 赛季冠军 `v3_iter_0135_s192` 导出为静态量化友好 ONNX 模型，并将 `bjg_fast.cpp` 编译为 Emscripten WebAssembly 模块集成至 Godot 4 Web 前端自动部署至 GitHub Pages：
- **模型体积**：**10.11 MB**（ONNX FP32 完整权重，浏览器端首次加载 < 2s）；
- **数值一致性校验**：与 PyTorch 原生推理相比，合法动作策略最大 logit 误差仅 **$6.676 \times 10^{-6}$**，价值头最大误差仅 **$8.941 \times 10^{-7}$**，确保浏览器端 AI 棋力与联赛冠军比特级对齐。

---

## 7. 工程实践中的关键陷阱与经验沉淀

在从零构建至 26,533 局联赛的迭代过程中，以下四类高隐蔽性缺陷对最终棋力产生了决定性影响，值得同类兵棋 AI 研究者引以为戒：

1. **蒸馏后空池更新引发的灾难性遗忘**：初期未启用 `--min-buffer` 时，蒸馏后首轮仅用数百条高噪声自博弈样本即覆盖监督权重，导致 Elo 断崖式暴跌。强制暖池保护（`--min-buffer 8000`）+ 低学习率（`1e-4`）后曲线平滑单调上升。
2. **随机树中的 Jensen 不等式“领先拒攻”偏差**：在纯算法 Expectiminimax 叶评估中，若对原始分施加凹函数 `tanh(raw/125)`，则在领先局面下随机进攻的期望效用会被系统性低估（$\mathbb{E}[f(X)] < f(\mathbb{E}[X])$），导致 AI 畏缩不前；改为线性裁剪 `[-0.98, +0.98]` 后胜率立竿见影跃升。
3. **2-ply MIN 层超时截断污染**：当宽幅 2-ply 搜索在枚举对手反击（MIN 层）时因超时提前 `break`，残缺候选因跳过了对手后续致命斩首反击而获得虚高估值，导致 3 个本应更强的宽幅版本反跌 70–155 Elo。改为零污染严格丢弃（未算完 MIN 层全部反击则抛异常作废当前候选）后彻底根治。
4. **微阶段观测碰撞（Follow-up State Aliasing）**：早期 30 平面观测未编码 `combat` 战败守方与 `advance` 待进占单位坐标，导致不同守方面临相同张量、状态缓存错误复写先验；补齐 `board[30..32]` 三个专属平面后，双核心影子测试在 250 局全链路观测上达到 $0.000\text{e}+00$ 逐元素零误差。

---

## 8. 局限性与未来工作

1. **规则平衡性量化改造**：本文已通过 26,533 局大样本证实原版《碧蹄馆》存在 +96.4 Elo 明军优势；后续可利用训练好的 `BjgNetV2` 作为自动平衡测试器（Automated Playtester），定量评估调整初始战意、黄星判定或增援回合对双方均衡胜率（50% / 50%）的影响。
2. **完整可选规则扩展**：当前主线训练固定 `bombard=False`（关闭杨元车营炮击可选规则），未来可将 `bombard=True` 纳入多规则联合训练，检验网络对额外随机微阶段的泛化能力。
3. **更低预算下的 Gumbel AlphaZero 与多头辅助监督**：引入 Gumbel MuZero [4] 根动作选择以进一步压缩低模拟数（16–32 sims）下的策略方差，并在价值头增加“终局方式分类”与“终局战意回归”辅助目标以增强长程局势理解。

---

## 9. 结论 (Conclusion)

本文围绕明信片战术兵棋《碧蹄馆之战》，系统展示了一套在单台消费级 Apple Silicon 设备上即可运行的高性能协同演化 AlphaZero 框架。通过 **C++17 单一事实源核心 + A/B 异步 MPS 流水线**解决了兵棋搜索吞吐瓶颈，通过 **“减头增脑” `BjgNetV2`（将棋式 118 平面空间分解策略头 + KataGo 全局池化主干）**实现了参数减少 26.6% 而棋力暴涨 +170.1 Elo 的结构跃迁，并依托 **51 个零神经网络纯算法 Bot 构成的实时 Bradley-Terry MLE 联赛**，以“教师蒸馏 + 暖池保护 + 速度加权 PFSP”打破了非对称随机博弈的纯自博弈冷启动壁垒。最终模型在 26,533 场实战中以 **1674.5 Elo** 登顶全盟并完成 10.11 MB 浏览器端 WASM/ONNX 零后端部署，为复杂历史兵棋的智能化推演与自动平衡性评估奠定了坚实基础。

---

## 参考文献 (References)

1. Silver, D., Hubert, T., Schrittwieser, J., et al. (2018). *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play*. Science, 362(6419), 1140–1144.
2. Wu, D. J. (2019). *Accelerating Self-Play Learning in Go* (KataGo). arXiv:1902.10565.
3. Ballard, B. W. (1983). *The \*-Minimax Search Procedure for Trees Containing Chance Nodes*. Artificial Intelligence, 21(3), 327–350.
4. Danihelka, I., Guez, A., Schrittwieser, J., & Silver, D. (2022). *Policy improvement by planning with Gumbel*. ICLR 2022.
5. Vinyals, O., Babuschkin, I., Czarnecki, W. M., et al. (2019). *Grandmaster level in StarCraft II using multi-agent reinforcement learning* (PFSP). Nature, 575(7782), 350–354.
6. Lanctot, M., Lockhart, E., Lespiau, J.-B., et al. (2019). *OpenSpiel: A Framework for Reinforcement Learning in Games*. arXiv:1908.09453.
7. Bradley, R. A., & Terry, M. E. (1952). *Rank analysis of incomplete block designs: I. The method of paired comparisons*. Biometrika, 39(3/4), 324–345.
8. Perez, E., Strub, F., De Vries, H., Dumoulin, V., & Courville, A. (2018). *FiLM: Visual Reasoning with a General Conditioning Layer*. AAAI 2018.
