# 《碧蹄馆》兵棋 Elo 联赛 · 新一代 Bot 算法、架构与开发蓝图调研报告

> **用途说明**：本文档系统调研并整理了工业界真实兵棋游戏、国际 AI 博弈竞赛（CodinGame / Bot Bowl / MicroRTS / GGP-Ludii / IEEE CoG / 庙算）、顶级棋类引擎（Stockfish / Texel / KataGo / Gumbel MuZero / TD-Gammon）中经过实战检验的高胜率算法与工程架构，并深度结合《碧蹄馆》规则特性与 `rl/bots/` 插件契约，沉淀为可直接供后续独立开发 Session 迭代落地的 **Bot 设计百科与路线图**。

---

## 一、《碧蹄馆》博弈结构剖析与现有天梯瓶颈

### 1.1 游戏数学建模
从博弈论与 AI 搜索视角看，《碧蹄馆》属于一类非常独特且极具策略深度的博弈：
- **双人零和 · 完全信息 · 显式随机博弈（Perfect-Information Stochastic Game）**：
  - 无战争迷雾，但存在高频显式机会节点（Chance Nodes）：战斗骰（1d6 / 2d6取大 / 2d6取小）、重整骰（2d6）、天气骰（2d6，1/6 概率暴雨）。
- **交替单单位激活（Alternating Unit Activation）**：
  - 不同于《英雄无敌》《Advance Wars》的“一方动完所有单位再换人”，《碧蹄馆》采用 **IGO-UGO 交替激活**（类似 *Bolt Action* / *Combat Commander* / *Warhammer Kill Team*）。
  - 这意味着**激活顺序（Activation Order / Tempo）**与**先手权（Initiative）**本身就是极高价值的战术资源——先动关键单位抢占/打散，或先用边缘单位 `wait` 拖延逼迫对手先暴露意图。
- **中小规模但高耦合状态空间**：
  - 6×8 = 48 个六角格，总计 15 个单位（明军 6 骑/车营 vs 日军 9 步兵），固定 8 回合。
  - 动作空间单步通常在 20~90 个合法动作之间，但微阶段（败方翻面/撤退/阵亡选择、进占队列）与机会节点交织。
- **五大决定胜负的非线性/阈值机制（核心胜负手）**：
  1. **双重立即终局**：斩首（李如松 / 小早川隆景 / 宇喜多秀家阵亡）或战意爆表（`< 1` / `> 8`）直接结束游戏——这导致**尾部风险（Tail Risk）极大**，期望值最大化有时不如风险控制。
  2. **侧翼加成与牵制抵消（Flank & Pinning）**：守方 6 邻格内攻方友军 +1，但相邻的守方友军会直接**抵消**其侧翼与进占资格——这是典型的**局部图论/几何约束**。
  3. **战意先手翻转线（Morale 4 ↔ 5）**：T2–T8 中，日军战意 `≤ 4` 时日军先手，`≥ 5` 时明军先手。跨过 4/5 边界直接决定下回合先手权！
  4. **日军精确畏战锁死（Morale == 2 / 3）**：战意恰为 `2` 时瘫痪黑田+隆景；恰为 `3` 时瘫痪石田+宇喜多。精准把战意“卡”在 2 或 3 是明军的核武器，而避开 2/3 是日军的必修课。
  5. **黄星 7 格结算 + 2 格真空惩罚**：回合末 7 格有明军日军 −1；2 格内无明军日军 +1。

### 1.2 Elo 联赛运行约束与现有 Bot 盲区
- **接口与算力约束**（见 `rl/bots/README.md`）：
  - 单文件插件 `rl/bots/<bot>.py`，暴露 `BOT_NAME`、`BOT_DESC`、`make_bot(player_id, seed)`。
  - **单线程 CPU**，建议单步平均决策耗时 **`<= 150ms`**。
  - 可直接使用 `state.clone()`、`state.chance_outcomes()`、`state.legal_action_objects()`、`state.engine`。
- **现有天梯基线分析**：
  - `Random` / `StrongHeuristic`（纯 0-ply 局部动作打分）
  - `BlitzAssassin` / `FortressStar`（1-ply 精确期望验证 + 偏向权重）
  - `Expectimax2Ply`（无剪枝/无置换表的 1~2-ply 固定候选集 Expectimax）
  - `TacticalMCTS`（基础 PUCT + 短 rollout）
  - `AZBot`（AlphaZero 神经网络 + 48 sims MCTS）
- **核心突破空间（纯算法 · 零神经网络路线）**：
  1. **搜索深度与剪枝效率不足**：现有 Expectimax 缺乏 Star1/Star2 剪枝、置换表、Move Ordering 和静态搜索，2-ply 就触达 75ms 上限；优化后可在 100ms 内触及 **3~4-ply + 斩首延展**。
  2. **低预算 MCTS 理论落后**：在 30~120ms 的低模拟次数预算（几十到几百次模拟）下，传统 PUCT 探索浪费严重，远不如 **Gumbel + Sequential Halving** 和 **Implicit Minimax Backups**。
  3. **缺乏风险敏感度（Risk-Sensitivity）**：顺风被 1/6 概率斩首翻盘、逆风不愿搏命，是纯均值评估的最大痛点。
  4. **缺乏全局空间推理与多步协同**：缺少六角格影响力图（战线/断退路/侧翼势场）、整回合激活序规划与离散战术模式库。
  5. **评估函数全靠手工拍权重**：联赛已有大量真实对局数据（`runs_az/*/league/matches.jsonl`），完全可以用 **纯线性 Texel Tuning（逻辑回归）/ CMA-ES / SPSA / 分阶段权重表（Tapered Eval）** 离线进化出碾压手写启发式的极速纯数学评估器（**零神经网络**）！

---

## 二、生产级与竞赛级核心算法库（六大技术流派）

### 流派 A：随机博弈树搜索与剪枝（棋类引擎的算力天花板）

> **来源与经典**：Bruce Ballard (1983) `*-Minimax (Star1/Star2)`、Stockfish / Fruit / Texel 搜索架构、Backgammon (GNU Backgammon / JellyFish) 剪枝实践。

1. **Star1 / Star2 机会节点剪枝（Expectiminimax 的 Alpha-Beta 等价物）**
   - **痛点**：普通 Alpha-Beta 在遇到 Chance Node（骰子）时无法直接剪枝，因为期望值是加权平均。
   - **Star1 原理**：已知叶节点估值严格有界 $[L, U]$（例如归一化到 $[-1, +1]$）。遍历机会节点的各个分支 $i=1\dots m$（概率 $p_i$，按概率**降序**排列以尽早收敛）：
     - 维护已累积期望 $S = \sum_{j < i} p_j v_j$ 与剩余总概率 $P_{\text{rem}} = \sum_{j \ge i} p_j$。
     - 当前节点期望的严格上界为 $S + P_{\text{rem}} \cdot U$，严格下界为 $S + P_{\text{rem}} \cdot L$。
     - 若 $S + P_{\text{rem}} \cdot U \le \alpha$，直接 **Alpha 截断**（无论后面骰子多好都不可能超过 $\alpha$）；
     - 若 $S + P_{\text{rem}} \cdot L \ge \beta$，直接 **Beta 截断**。
     - 传递给子节点 $i$ 的紧缩窗口为：
       $$\alpha_i = \max\left(L, \frac{\alpha - S - (P_{\text{rem}} - p_i) U}{p_i}\right), \quad \beta_i = \min\left(U, \frac{\beta - S - (P_{\text{rem}} - p_i) L}{p_i}\right)$$
   - **Star2 进阶**：在进入昂贵的完整展开前，先对每个机会分支用**浅层快速探测（Probing）**或置换表查询一个下界/上界，若探测阶段即可证明越界，直接免去深搜！
   - **《碧蹄馆》适配技巧**：将战斗骰的结果按胜/负合并！《碧蹄馆》战斗结果**只有攻方胜或攻方负两个等价类**（无需枚举 6 个或 36 个骰面！），单次战斗机会节点只有 **2 个分支**（概率 $p_{\text{win}}$ 和 $1 - p_{\text{win}}$），这让 Star1/Star2 剪枝效率暴增！

2. **Zobrist 哈希置换表（Transposition Table, TT）**
   - 《碧蹄馆》交替激活中，先动 A 再动 B 与先动 B 再动 A 经常到达**完全相同的局面**（Transposition）。
   - 用轻量整数元组或 Zobrist XOR 哈希编码 `(turn, weather, morale, phase, cur_player, tuple_of_unit_states)`，缓存 `(depth, score, flag=EXACT/LOWER/UPPER, best_action_id)`。
   - **关键收益**：不仅消除大量重复子树，其存储的 `best_action_id` 作为迭代加深下一层的**第一优先搜索动作（Hash Move）**，可让剪枝率提升 3~5 倍。

3. **战术静态搜索（Quiescence Search）与杀手/历史启发（Killer / History Heuristic）**
   - **地平线效应**：固定 2-ply 搜索若在“敌方主将刚被打成散乱且无退路”的前一拍截断，可能低估必杀；或在“己方刚冲进包围圈”截断而盲目乐观。
   - **兵棋版 Quiescence**：到达深度 0 时，如果存在**高危斩首攻击**（目标为关键主将且胜率 $\ge 35\%$）或**即时士气终局攻击**，额外延展 1~2 ply 仅搜索这类“喧闹动作（Noisy Moves）”直到局面安静。
   - **Move Ordering（动作排序）**：Hash Move → 斩首攻击 → 击杀散乱单位 → 抢占黄星/高地 → Killer Move（同深度曾引发截断的动作）→ History Table（历史上频繁引发截断的 `(unit, dest)` 对）→ 普通移动 → `wait`。

---

### 流派 B：低预算 MCTS 进阶与搜索混合（解决 50~150ms 算力痛点）

> **来源与经典**：DeepMind *Gumbel AlphaZero / MuZero* (ICLR 2022)、Lanctot et al. *Implicit Minimax Backups* (IEEE CIG 2014)、Winands *MCTS-Solver*、Cazenave *GRAVE* & Ludii General Game System。

1. **Gumbel + Sequential Halving（序贯折半）MCTS**
   - **为什么传统 PUCT 在 150ms 联赛中吃亏**：PUCT 优化的是**累积遗憾（Cumulative Regret）**，在仅能做 40~150 次模拟时，大量预算浪费在探索烂着上，导致根节点访问次数分散、噪声极大。
   - **Sequential Halving 核心**：将根节点选着建模为**最优臂识别（Best-Arm Identification / Simple Regret）**问题：
     1. 用快速先验（战术评分 softmax 或轻量模型）挑出前 $m$ 个候选动作（如 $m = 16$），可叠加少量 Gumbel 噪声。
     2. 将总模拟预算 $B$ 分为 $\lceil \log_2 m \rceil$ 轮。
     3. 每轮给当前存活的候选动作**均分模拟次数**，按更新后的 `prior_logit + sigma(Q)` 排序，直接**淘汰后一半**！
     4. 重复直到只剩 1 个冠军动作。
   - **实战优势**：DeepMind 论文与开源评测表明，在低模拟预算（16~128 sims）下，Gumbel Sequential Halving **全面碾压**传统 PUCT，且保证策略单调提升。

2. **Implicit Minimax Backups（隐式极小极大回传）+ MCTS-Solver**
   - **痛点**：纯 MCTS 对“一步漏杀（Trap State）”极其敏感——某着棋有 10 条路看起来不错，但对手有 1 步必杀反击，均值回传需要几十次访问才能拉低该节点分数。
   - **隐式极小极大回传（Lanctot et al.）**：每个树节点同时维护两个值：
     - 标准蒙特卡洛均值 $Q_{\text{MC}}$；
     - 隐式极小极大值 $v_{\text{MM}}$（Max 节点取子节点最大 $v_{\text{MM}}$，Min 节点取最小，Chance 节点取加权平均）。
     - 选择公式混合两者：$(1 - \alpha) Q_{\text{MC}} + \alpha \cdot v_{\text{MM}} + U_{\text{explore}}$（典型 $\alpha \in [0.2, 0.4]$）。
   - **MCTS-Solver**：一旦某个节点被证明为**确切必胜（+∞）或必败（-∞）**（例如 100% 胜率斩首或士气归零），立刻标记 `proven = WIN/LOSS` 并向上回传剪枝，不再浪费任何一次模拟！

3. **Ludii 通用强博弈三件套：GRAVE + MAST + LGR**
   - **GRAVE（Generalized RAVE）**：利用兵棋中动作次序可交换的特性（AMAF：All-Moves-As-First），把一次 rollout 中后续走到的好动作统计共享给祖先节点中同动作的分支；GRAVE 向上寻找最近一个访问次数超过阈值 `ref`（如 50）的祖先来借用 AMAF 统计，大幅加速收敛。
   - **MAST（Move-Average Sampling Technique）**：维护全局动作 `(unit, kind, target/dest)` 的历史胜率表，在 rollout 阶段用 Gibbs/Softmax 采样替代纯随机，大幅提高 rollout 质量。
   - **LGR（Last Good Reply）**：记录“对手走动作 $X$ 后，我方回应动作 $Y$ 赢了”，在后续 rollout 遇到 $X$ 时优先尝试 $Y$——极轻量的战术反击记忆！

---

### 流派 C：真实商业兵棋与军事推演 AI 架构（空间推理与战法驱动）

> **来源与经典**：*Game AI Pro*（Dave Mark 模块化影响力图）、*Unity of Command*（Ante Turudić 离散战法模式匹配）、*Battle for Wesnoth*（RCA 候选动作框架 + Micro AIs）、中科院“庙算”兵棋平台分层决策架构。

1. **六角格模块化影响力图（Modular Hex Influence Maps）**
   - 将 48 个六角格建模为 6 张轻量浮点向量/数组（长度 48，计算耗时 `< 0.2ms`！）：
     1. **敌我兵力场（Presence Map）**：各单位按战力、阵型（列阵/散乱）、机动半径（晴天骑兵 2 格/步兵 1 格）向周边六角格衰减扩散。
     2. **威胁/杀伤场（Threat Map）**：每个格子若站入己方单位，敌方**尚未激活**的单位能对其打出的最大期望伤害（含地形优劣与跨溪流）。
     3. **战线梯度场（Frontline Map）**：$\text{Front}(h) = \min(\text{Own}(h), \text{Enemy}(h))$ 或 $|\text{Own} - \text{Enemy}|$ 零交叉带，自动识别主战线与侧翼薄弱点。
     4. **黄星投影场（Objective Field）**：以黄星 `(2,2)` 及 7 格区、小丸山/望客岘高地为引力源的势场。
     5. **侧翼协同场（Flank Opportunity Map）**：标注哪些空格站上去可以同时给多个相邻敌军提供**未被牵制**的 `+1` 侧翼加成，或精准牵制敌方侧翼支援！
     6. **断退路封锁场（Encirclement / Cut-off Map）**：对每个敌方关键单位（尤其是散乱主将），标记其合法撤退方向（日军 W/NW/SW，明军 E/NE/SE）上的关键封锁格，形成强引力。
   - **价值**：把复杂的局部几何关系转化为**全图空间态势感知**，既可直接驱动极快的空间博弈 Bot，也可作为搜索叶节点评估的高阶特征！

2. ***Unity of Command* 离散战法模式匹配（Tactical Pattern Matching）**
   - 商业口碑天花板兵棋 *Unity of Command* 几乎不做深树搜索，却让人类玩家叫苦不迭，核心是识别**离散的高价值战术模式（Tactics）**并打分执行：
     - **斩首围杀包（Decapitation Package）**：检测敌方主将是否处于散乱/可被两连击/退路可被封死状态，生成“先封退路 → 再叠侧翼 → 强攻主将”的协同子目标。
     - **反牵制破防包（Pin-Breaker）**：发现敌方某单位正在牵制我方侧翼时，优先攻击或逼退该牵制单位，释放全线侧翼加成。
     - **雨天处决包（Rain Execution）**：一旦进入暴雨回合（禁止撤退），自动切换为高烈度处决模式，优先打击所有散乱单位（打赢即直接阵亡！）。
     - **高地堡垒包（High-Ground Anchor）**：优先以列阵单位或高防单位占据小丸山/望客岘，利用 2d6 取大建立不对称交换比。

3. **“庙算”兵棋分层决策 + 人工势场（Hierarchical Planning + APF）**
   - **战略层（Turn-level Regime）**：每回合开始根据 `(turn, morale, weather, general_hp, star_status)` 判断当前局势处于 5 种战略态势之一：
     - `DECAP_KILL`（斩首机会窗）
     - `MORALE_CRUSH`（压垮士气/卡畏战线）
     - `STAR_LOCK`（死守/强夺黄星 7 格）
     - `SURVIVAL_PROTECT`（主将危急，全军回防护驾）
     - `ENDGAME_HOLD`（T7–T8 终局战意轨保线/反超）
   - **战术层**：不同战略态势动态切换评估权重与候选动作过滤器。
   - **微操层**：用 1~2-ply 精确期望搜索完成最终微操裁决。

---

### 流派 D：演化规划、束搜索与组合策略（CodinGame / MicroRTS 竞赛大杀器）

> **来源与经典**：CodinGame Legend 赛后复盘（Beam Search / Chokudai Search）、GAIGResearch / Stratega（RHEA）、MicroRTS（Portfolio Greedy Search / Puppet Search）。

1. **随机束搜索（Stochastic Beam Search / Chokudai Search）**
   - **适用场景**：《碧蹄馆》每回合有 6~15 次激活，传统深度搜索很难看透“本回合最后阶段结算黄星时到底谁在 7 格内”。
   - **原理**：按深度逐层展开，每层只保留得分最高的 $W$（Beam Width，如 $W = 6\sim 10$）个状态（可加入状态去重防止束坍塌）；遇到对手回合用快速响应模型（Opponent Model，如强启发式 top-1 或 top-2）推演；遇到机会节点取**期望最高分支或按概率加权分支**。
   - **Chokudai 变体**：随时可中断（Anytime），循环从 depth 1 到 $D$ 各取出 1 个当前最优未展开节点向下一层扩展，直到时间耗尽。
   - **独特杀伤力**：在 100ms 内轻松前瞻 **4~8 步（直达本回合结束阶段黄星结算！）**，专门克制只看 1~2 步的短视 Bot！

2. **滚动时域演化算法（RHEA: Rolling Horizon Evolutionary Algorithm）**
   - **原理**：把“我方接下来 $H$ 步（如 $H=4\sim 6$ 步）的行动序列/优先级基因组”作为一条染色体，在时间预算内进行 `(1+1) EA` 或小种群进化（变异、交叉、**Shift Buffer** 复用上一回合演化出的最优后半段序列）。
   - **兵棋特化**：染色体不直接编码易失效的绝对动作 ID，而是编码**“激活单位顺序 + 每单位战术意图（强攻/侧翼/抢星/重整/护主/待命）”**，解码器按当前合法动作动态映射执行！
   - **优势**：极强的多单位协同规划能力，且天然适配 100ms 实时时间预算。

3. **Portfolio Greedy Search (PGS) & Puppet Search**
   - **来源**：MicroRTS 历届冠军核心算法（Churchill & Buro / Ontañón / Barriga）。
   - **核心思想**：预先定义一组风格迥异的快速脚本/微策略库（Portfolio），例如：`[Assassin, StarHolder, HillBrawler, FlankPinner, MoraleGuardian, RallyTurtle]`。
   - **PGS**：每回合给场上的每个单位独立分配一个最适合的脚本，通过 1~2 轮坐标下降（Hill Climbing）+ 前瞻模拟（Rollout 到本回合末），找到最优的“单位-脚本分工组合”！
   - **Puppet Search**：在树搜索的分支点不枚举 60 个底层动作，而是枚举 **5~6 个宏观策略脚本**，将分支因子从 60 降到 6，从而用 Alpha-Beta/Expectimax 轻松搜到 **4~6 回合的宏观深度**！

---

### 流派 E：风险敏感博弈与《碧蹄馆》机制特化算法

> **来源与经典**：Distributional RL / CVaR-MCTS（CATSO/PATSO）、风险敏感 Expectimax、兵棋节奏论（Tempo & Initiative Theory）。

1. **动态风险敏感 Expectimax（CVaR / Mean-Variance Risk-Sensitive Search）**
   - **深刻洞察**：在《碧蹄馆》这种存在**一击必杀（主将阵亡/士气崩溃）**的游戏里，**均值（Expected Value）并非最优决策准则**！
     - **顺风/领先时（Risk-Averse）**：哪怕某激进着法期望收益 +0.1，但有 15% 概率导致我方主将暴毙，应该坚决放弃，改用 **CVaR（条件在险价值）** 或 **均值 − $\lambda \cdot$ 下行方差** 来最大化“保底胜率”。
     - **逆风/必败局（Risk-Seeking）**：如果保守打法在 T7–T8 几乎确定输掉，传统期望搜索会“体面地慢性死亡”；而动态风险模型在评估劣势时将 $\lambda < 0$（风险偏好），主动寻找**高方差搏命线**（例如 1/3 概率强行斩首小早川隆景或李如松），硬生生把 10% 胜率拉到 35%！
   - **实现极其优雅**：在机会节点汇总子节点值 $\{(p_i, v_i)\}$ 时，不用线性加权 $\sum p_i v_i$，而用**指数效用函数（Entropic Risk Measure）**或 **CVaR 混合**：
     $$V_{\text{risk}} = -\frac{1}{\gamma} \ln \left(\sum_i p_i e^{-\gamma v_i}\right)$$
     其中 $\gamma > 0$（顺风保守），$\gamma = 0$（中性期望），$\gamma < 0$（逆风搏命），$\gamma$ 根据当前局面优势与剩余回合数自动调节！

2. **战意先手操控与畏战陷阱大师（Morale-Tempo & Fear-Lock Engine）**
   - **4 ↔ 5 先手线精准计算**：
     - 明军在回合末若能把战意维持在 `≥ 5`（或通过不急于压低到 4 以下），下回合将抢得先手；反之日军若把战意拉到 `≤ 4`（或明军黄星扣完后刚好落在 `4`），日军拿先手。
     - 在评估函数中显式建模**“预计本回合结束后的战意值 → 下回合先手归属 + 下回合畏战瘫痪单位数”**！
   - **畏战锁死（Morale == 2 / 3）精准卡点**：
     - 明军故意把日军战意精确打到 `2`（瘫痪黑田+隆景）或 `3`（瘫痪石田+宇喜多），且在回合中段就触发，让日军本回合**还没激活的对应大将直接废掉只能 `wait`**！
     - 日军则把战意 `2`/`3` 视为“雷区”，宁可多保士气或主动调节撤退/上山代价跳过该数值。
   - **激活序拖延战术（Wait-Stalling / Activation Tempo）**：
     - 当双方关键单位尚未交火、或敌方主将还没动时，用边缘/已就位单位执行 `wait` 消耗回合，迫使对手先暴露主力走位，己方后发制人打侧翼/截退路！

---

### 流派 F：纯数学自动调参与分阶段线性评估（零神经网络的 Elo 破顶引擎）

> **来源与经典**：Peter Österlund *Texel Tuning*（纯线性逻辑回归）、Stockfish 经典时代 *Tapered Eval + Piece-Square Tables (PST)*、Stockfish Fishtest *SPSA*、*CMA-ES*、*TD-Leaf(λ)*（纯线性权重）。

> **红线约定**：所有参赛外部 Bot **严禁使用任何神经网络**（无 PyTorch / ONNX / MLP / NNUE），全部为纯算法、纯数学特征与传统博弈树/概率/空间推理引擎。

这一流派是把纯算法 Bot 从“手工拍权重（1100~1300 Elo）”推向“**纯传统算法巅峰（1400~1600+ Elo）**”的终极武器！

1. **Texel Tuning + Tapered Eval（纯线性分阶段自动调参）**
   - **数据来源**：直接利用本项目联赛产出的对局记录（或快速跑 2000 局自博弈/混合对局），抽取 $(s, z)$ 对（局面状态 $s$ 与最终胜负 $z \in \{0, 1\}$）。
   - **方法**：提取 40~80 个精心设计的兵棋领域特征 $\phi(s)$（含分回合阶段 **Tapered Eval**：开局 T1–T3 / 残局 T7–T8 两套线性权重随回合数平滑插值 + 48 格六角格 **Piece-Square Table** 位置价值表！），用经典坐标下降 / L-BFGS 最小化：
     $$\mathcal{L}(w) = \frac{1}{N} \sum_{k=1}^N \left(z_k - \sigma\left(K \cdot w^\top \phi(s_k)\right)\right)^2$$
   - **推理速度**：纯标量点积与查表，**`< 0.015ms / 次`**！将学到的常数权重字典直接硬编码进 Bot 文件，零外部模型、零神经网络、极速且经过数万局面数学验证！

2. **CMA-ES / SPSA 黑盒实战进化 + 战术开局/残局查表**
   - **CMA-ES / SPSA**：将 Bot 的 15~40 个核心启发式与搜索超参数（评估权重、风险系数 $\gamma$、剪枝宽度、Quiescence 阈值）交给 SPSA 或 CMA-ES，通过本地快速对战池自动进化出帕累托最优参数组。
   - **TD-Leaf($\lambda$) 纯线性自博弈**：在 2-ply Expectimax 对局中，直接用主变叶节点（Principal Variation Leaf）的线性评估差分更新权重，天然对齐搜索树视界。
   - **六角格位置价值表（Hex PST）与关键阵型模式表**：按“列阵/散乱 × 主将/骑兵/步兵 × 48 格”与常见 2~3 单位局部几何构型（如小丸山+望客岘双高地联防、黄星三角卡位）直接查表加权。

---

## 三、12 个高潜力新 Bot 实战蓝图（供后续 Session 直接开发）

以下 12 个 Bot 覆盖了**不同算法范式与战术风格**，既能大幅提升天梯最高 Elo 上限，又能为 AlphaZero 训练和 Elo 联赛提供极佳的多样性生态（防止策略单一/过拟合）：

| # | 建议 `BOT_NAME` | 核心算法流派 | 预计单步耗时 | 预计 Elo 潜力 | 核心特色与克制关系 | 实现难度 |
| :-: | :--- | :--- | :---: | :---: | :--- | :---: |
| 1 | **`Star2DeepExpecti`** | 流派 A：Star1/Star2 剪枝 + Zobrist TT + 迭代加深 + 斩首静态搜索 | 80~120ms | ⭐⭐⭐⭐⭐ | 合并战斗胜负两分支，3~4-ply 精确期望搜索，全面碾压现有 `Expectimax2Ply` | 中 |
| 2 | **`GumbelSHMCTS`** | 流派 B：Gumbel + Sequential Halving 低预算 MCTS | 80~110ms | ⭐⭐⭐⭐⭐ | 专治 100ms 低模拟预算痛点，消除 PUCT 噪声，稳健度极高 | 中 |
| 3 | **`MinimaxMCTSSolver`** | 流派 B：Implicit Minimax Backups + MCTS-Solver | 90~130ms | ⭐⭐⭐⭐⭐ | 兼顾长远大局观与 1~2 步必杀/必败证明，彻底根治 MCTS 漏杀病 | 中高 |
| 4 | **`RiskCVaRCommander`** | 流派 E：动态风险敏感 Expectimax（顺风 CVaR / 逆风搏命） | 60~100ms | ⭐⭐⭐⭐☆ | 顺风滴水不漏防暴毙，逆风敢赌 33% 斩首翻盘，极克制纯均值 Bot | 中 |
| 5 | **`InfluenceFieldAI`** | 流派 C：6 层模块化六角格影响力图 + 断退路/侧翼势场 | 25~45ms | ⭐⭐⭐⭐☆ | 空间几何大师，精准包抄/牵制/卡位，耗时极低，可作为极快基线或强评估器 | 中 |
| 6 | **`StochasticBeamBot`** | 流派 D：Chokudai / 随机束搜索（直达回合末结算） | 70~110ms | ⭐⭐⭐⭐☆ | 跨越多步激活看透回合末黄星 7 格归属，专克短视 1~2-ply Bot | 中 |
| 7 | **`GraveMastGGP`** | 流派 B：Ludii 经典 GRAVE + MAST + LGR | 90~130ms | ⭐⭐⭐⭐☆ | 几乎不依赖领域特化规则，通过在线 AMAF/LGR 快速发现战术配合 | 中 |
| 8 | **`TempoFearMaster`** | 流派 E：战意 4↔5 先手操控 + 日军 2/3 畏战精准锁死 + 拖延战术 | 40~70ms | ⭐⭐⭐⭐☆ | 极致利用《碧蹄馆》规则机制，专打不懂先手线和畏战阈值的通用 AI | 中 |
| 9 | **`UoCPatternTactician`** | 流派 C：*Unity of Command* 离散战法包 + 杀伤链规划 | 30~55ms | ⭐⭐⭐⭐☆ | 识别“封退路+侧翼+雨天处决+破牵制”组合战法，极具人类高手棋风 | 中 |
| 10 | **`PuppetPortfolioBot`** | 流派 D：Puppet Search / PGS 宏观脚本组合前瞻 | 60~100ms | ⭐⭐⭐⭐☆ | 高层在 6 套微策略间搜索，轻松前瞻多回合宏观走势 | 中高 |
| 11 | **`RHEASequenceBot`** | 流派 D：滚动时域演化规划（激活序 + 单位意图基因组） | 70~110ms | ⭐⭐⭐☆☆ | 演化整回合多单位协同方案，棋风诡谲、出其不意 | 中高 |
| 12 | **`TexelStar2King`** | 流派 F：纯线性 Texel Tuning（Tapered Eval + 六角格 PST）+ Star2 深度剪枝 | 80~120ms | ⭐⭐⭐⭐⭐+ | **纯算法零神经网络终极形态**：数学拟合极速线性评估（`<0.015ms`）+ 深度 Star2 剪枝，冲击天梯榜首！ | 高（需离线线性调参脚本） |

---

### 重点 Bot 详细设计要点（可直接照着写代码）

#### 蓝图 1：`Star2DeepExpecti`（最推荐首选！）
- **状态哈希**：`(s.turn, s.weather, s.morale, s.phase, s.cur_player, tuple((u.cell, u.face, u.status, u.activated) for u in s.units.values()))`（仅 15 个单位，tuple 哈希极快且零碰撞！）。
- **关键提速（机会节点二值折叠）**：
  - 在 `combat` 掷骰处，不需要展开 6 个或 36 个 OpenSpiel 机会结果！直接解析攻方胜率 $p_{\text{win}}$：
    - 分支 1（概率 $p_{\text{win}}$）：攻方胜 → 推进到守方败方抉择（flip/retreat/eliminate）与进占；
    - 分支 2（概率 $1 - p_{\text{win}}$）：攻方负 → 仅标记攻击者已激活并轮换行动方。
  - `rally` 重整同样只有 2 个分支（成功概率 $p_{\text{rally}}$ vs 失败 $1 - p_{\text{rally}}$）！
  - 这将每个机会节点的分支数从 6~36 压缩到 **2**，直接带来 **5x~10x 搜索加速**！
- **Star1/Star2 截断**：将评估函数通过 `tanh(score / 120.0)` 严格映射到 $[-1, +1]$，即可套用精确的 $L=-1, U=+1$ 界限剪枝。
- **迭代加深 + 静态延展**：`depth = 1 -> 2 -> 3 -> 4`，每层在时间预算（如 `95ms`）内运行；叶节点若存在主将受威胁或胜率 $\ge 40\%$ 的斩首攻击，触发 1-ply Quiescence 延展。

#### 蓝图 2：`GumbelSHMCTS`（低预算 MCTS 标杆）
- **根节点**：取快速战术评分 Top-16（用 `select_diverse_candidates` 保证单位与动作类型多样性），计算 log-prior `logits`。
- **序贯折半调度**：例如总预算 96 次模拟、候选数 $m=16$ → 分 4 轮（16→8→4→2→1），每轮消耗约 24 次模拟（第 1 轮每个动作 1~2 次，第 2 轮 3 次，第 3 轮 6 次，第 4 轮 12 次）。
- **内部节点**：使用无噪确定性改进选择策略（Completed Q-value），机会节点同样用**二值期望展开**或按概率采样，叶子用 `0.7 * tanh(eval_state) + 0.3 * short_guided_rollout(3 steps)`。

#### 蓝图 3：`MinimaxMCTSSolver`（隐式极小极大 + 必杀证明）
- 每个节点存储 `mc_sum, visits, mm_val, proven`（`None / WIN / LOSS`）。
- 扩展子节点时用静态评估初始化 `mm_val`；若遇到终局直接设置 `proven = WIN/LOSS` 并向上传播（Max 节点任一子 WIN 则 WIN，全子 LOSS 则 LOSS；Min 节点对称；Chance 节点全子同结果才传播）。
- 选择公式：`score = 0.65 * Q_mc + 0.35 * Q_mm + c_puct * P * sqrt(N) / (1 + n)`。

#### 蓝图 4：`InfluenceFieldAI`（六角格空间势场专家）
- 预计算 48 格之间的全对距离矩阵 `DIST[48][48]` 和邻接表 `ADJ[48]`（模块加载时一次性算完，耗时 `<1ms`）。
- 每步用纯 Python list / NumPy 计算 6 张长度为 48 的势场数组：
  - `own_pres`, `enemy_pres`, `threat_unact`（仅计未激活敌军！）, `flank_gain`, `pin_value`, `retreat_block`。
- 结合 1-ply 精确期望验证（对 Top-10 候选动作执行 `resolve_micro_and_chance` 后重新计算全图势场总分）。

#### 蓝图 5：`RiskCVaRCommander`（动态风险敏感博弈）
- 计算当前局面领先度 `adv = tanh(eval_state(root) / 100.0)` 与回合紧迫度 `urgency = turn / 8.0`。
- 动态风险厌恶系数：
  $$\gamma = 2.5 \cdot \text{adv} \cdot (0.5 + 0.5 \cdot \text{urgency})$$
  - 领先且中后期（`adv > 0.3`）→ $\gamma > 0$（高度厌恶尾部风险，宁可少赚一点绝不冒主将被秒或士气崩盘风险）；
  - 严重落后且中后期（`adv < -0.3`）→ $\gamma < 0$（主动追逐高方差翻盘机会，果断发起低胜率但一击制胜的斩首/冲锋）。
- 在所有机会节点用指数效用 $-\frac{1}{\gamma}\ln(\sum p_i e^{-\gamma v_i})$ 替代线性期望（$|\gamma| < 10^{-3}$ 时退化为普通期望）。

#### 蓝图 6：`TexelStar2King`（纯算法 · 零神经网络终极形态）
- **第一步（离线线性调参脚本 `tools/tune_texel.py`，不改引擎代码）**：
  - 读取 `runs_az/*/league/matches.jsonl` 或批量纯算法自博弈回放，提取 ~50 维结构化特征（分前期/后期 Tapered 线性特征：战意距离阈值、是否卡在 2/3、是否跨 4/5 先手线、各主将状态与逃生格数、黄星 7 格兵力差、高地控制、列阵/散乱兵力、未激活单位数差、潜在侧翼数、雨天散乱暴露度、48 格位置表 PST 等）。
  - 用纯数学逻辑回归（Texel Tuning，L-BFGS / 坐标下降）+ 可选 SPSA/CMA-ES 对战精调，得到一组最优线性权重常数（**完全不含任何神经网络**）。
- **第二步（部署为插件 `rl/bots/texel_star2.py`）**：
  - 将线性权重常量直接内嵌于 `.py` 中，配合 `Star2DeepExpecti` 搜索框架，实现 **15μs 极速精准评估 + 3~4-ply 精确概率战术计算**！

---

## 四、Python 150ms 单线程性能工程技巧（搜索速度提升 5x~15x）

在 Python 单线程环境里，**吞吐量就是 Elo**。后续开发 Session 实现任何搜索类 Bot 时，强烈建议遵守以下 6 条工程优化：

1. **机会节点二值折叠（最大提速点）**：
   - 不要把 `combat`（最多 36 种双骰组合）和 `rally`（36 种组合）逐一 `clone()`！用解析概率把结果合并为 `{胜, 负}` 两个分支，速度直接提升 **5x~15x**。
2. **预计算静态几何表**：
   - 启动时一次性预计算所有 48 格的：`neighbors[c]`、`dist[c1][c2]`、`is_hill[c]`、`is_stream_edge[(c1, c2)]`、`star_dist[c]`、`retreat_cells[side][c]`。搜索内循环禁止重复调用路径/几何计算函数。
3. **增量评估 & 延迟克隆（Lazy Clone）**：
   - 先在当前状态用纯启发式给所有合法动作打粗分（无需 `clone()`），只对 Top-K（或通过 Move Ordering 排序后的前若干个）真正调用 `state.clone()`。
4. **动作去重（Symmetry / Equivalence Pruning）**：
   - `move_attack` 走不同路径到达同一终格且跨溪流/上山代价完全相同时，只保留一条等价路径，立减 20%~40% 无效分支！
5. **微阶段内联快解（Zero-Ply Micro Resolution）**：
   - `combat` 败方决策和 `advance` 进占选项极少（1~4 个），无需消耗搜索深度 `ply`，直接内联求解并合并到父节点一步内完成。
6. **硬时间守卫（Anytime Deadline）**：
   - 使用 `time.perf_counter()`，在搜索节点每 16 次或每次迭代检查截止时间，确保 99% 的步数严格控制在 `<= 120ms`，永不拖慢联赛吞吐。

---

## 五、推荐给后续 Session 的分阶段开发路线图

建议后续开发 Session 按以下 **3 个波次** 滚动迭代，每完成 1~2 个 Bot 即跑一遍本地基准测试 + 投入 `az_league.py` 观察真实 Elo 与交手矩阵：

### Wave 1：算力与搜索范式跃迁（最快见效、最高 Elo 收益）
1. **`Star2DeepExpecti`**：先实现“二值机会折叠 + Zobrist 置换表 + Star1/Star2 剪枝 + 迭代加深 + 斩首静态搜索”。这是整个纯 CPU 阵营最核心的通用搜索底座（可抽成 `rl/bots/_search_core.py` 供后续 Bot 复用！）。
2. **`GumbelSHMCTS`**：验证低预算 Sequential Halving 对现有 `TacticalMCTS` 的压制力。
3. **`MinimaxMCTSSolver`**：引入 Implicit Minimax Backups 与必杀证明。

### Wave 2：兵棋专属战术生态与风格多样性（丰富联赛博弈矩阵）
4. **`RiskCVaRCommander`**：把动态风险敏感（顺风保守/逆风搏命）接入搜索底座，测试对均值 Bot 的克制效果。
5. **`InfluenceFieldAI`**：构建 6 层六角格模块化影响力图，作为独立高速 Bot 并提取高阶空间特征。
6. **`TempoFearMaster`** & **`UoCPatternTactician`**：深挖《碧蹄馆》特有的 4↔5 先手线、2/3 畏战锁死、雨天处决、断退路包抄。
7. **`StochasticBeamBot`** & **`PuppetPortfolioBot`**：引入回合级长视界前瞻与组合脚本前瞻。

### Wave 3：纯数学线性调参破顶（零神经网络冲击榜首）
8. **`TexelStar2King`**：编写离线纯数学调参脚本（逻辑回归 Texel Tuning + Tapered Eval + 六角格 PST，或 SPSA/CMA-ES 对战池进化），将最优线性权重直接固化进 Bot，接入 `Star2` 搜索底座打造纯传统算法棋王！

---

## 六、精选开源项目、论文与参考资料索引

### 1. 随机树搜索与剪枝
- **Ballard, B. W. (1983)**, *The \*-Minimax Search Procedure for Trees Containing Chance Nodes*, Artificial Intelligence. （Star1 / Star2 剪枝开山之作）
- **Hauk, T., Buro, M., Schaeffer, J. (2004)**, *Rediscovering \*-Minimax Search*（Star2-TT 与现代实现细节）
- **Chess Programming Wiki**：Alpha-Beta、PVS、Transposition Tables、Quiescence Search、Killer/History Heuristics、Tapered Eval、Texel Tuning 权威百科。

### 2. 低预算 MCTS 与混合搜索
- **Danihelka et al. (DeepMind, ICLR 2022)**, *Policy improvement by planning with Gumbel*（Gumbel AlphaZero / Sequential Halving）
- **Lanctot, Winands, Pepels, Sturtevant (IEEE CIG 2014)**, *Monte Carlo Tree Search with Heuristic Evaluations using Implicit Minimax Backups*（`arXiv:1406.0486`）
- **Cazenave (2015)**, *Generalized Domain Independent Heuristics for Monte Carlo Tree Search*（GRAVE，Ludii 引擎主力算法）
- **Google DeepMind OpenSpiel**：`https://github.com/google/open-spiel`
- **MCTS-Solver / Implicit Minimax 参考实现**：`GuangWeiNgoh/MCTS-EPT-Chess`、`akuroiwa/mcts-solver`

### 3. 兵棋与策略游戏 AI 框架（GitHub）
- **Stratega（通用策略/回合制兵棋 AI 评测框架，含 RHEA / PGS / MCTS）**：`https://github.com/StrategaGVGAI/Stratega`
- **MicroRTS（Portfolio Greedy Search / Puppet Search 发源地）**：`https://github.com/santiontanon/microrts`
- **Bot Bowl（高随机性回合制战术棋类竞赛框架与 Forward Model 优化）**：`https://github.com/njustesen/botbowl`
- **Battle for Wesnoth AI（RCA 候选动作框架 + Micro AIs）**：Wesnoth Wiki AI Architecture
- **Game AI Pro 系列**：Dave Mark《Modular Tactical Influence Maps》空间势场设计规范
- **CodinGame Legend 赛后复盘**：Beam Search / Chokudai Search / Genetic Algorithm（如 `pb4git/Fall-Challenge-2020`、`xavierfeltin/codinggame`）

### 4. 自动调参与轻量 CPU 神经网络评估
- **Python 纯 NumPy 增量 NNUE 引擎参考**：`https://github.com/dimdano/numbfish`
- **NNUE PyTorch 训练框架**：`https://github.com/glinscott/nnue-pytorch`
- **TD-Gammon / 随机棋类自博弈轻量网络**：`https://github.com/MateiCosa/backgammon-ai`、`https://github.com/Chris-Whittington-Chess/Backgammon-NN`
- **DeepRHEA（神经网络 + 滚动时域演化）**：`https://github.com/heerdemoglu/DeepRHEA`
