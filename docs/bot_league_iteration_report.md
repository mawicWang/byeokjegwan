# 《碧蹄馆》纯算法（零神经网络）兵棋 Bot 军团迭代战报

> **合规声明**：本次迭代产出的全部 13 个上线 Bot 与 3 个公共底座模块（`_common.py`、`_v2_eval.py`、`_search_core.py`）均 **100% 零神经网络**（无 PyTorch / ONNX / MLP / NNUE），且全程未修改 `core/`、`godot/`、`tools/az_league.py`、`rl/bjg_spiel.py`、`rl/az_train.py` 及 `runs_az/` 任何文件。

---

## 一、公共搜索与纯数学调参底座

1. **`rl/bots/_search_core.py`（高性能通用随机树底座）**：
   - **48 格静态几何预计算表**：全对距离矩阵 `DIST_MAT[48][48]`、邻接表 `NEIGHBORS_IDX`、山丘/关键高地/黄星距离表、双方撤退格表 `RETREAT_IDX`。
   - **Ballard Star1/Star2 机会节点剪枝**：复用 OpenSpiel 二值折叠机会节点（胜/负双分支降序展开），采用线性裁剪 `[-0.98, +0.98]`（终端 `±1.0`）避免 `tanh` 凹函数导致的 Jensen 不等式“领先拒攻”偏差。
   - **无碰撞局面置换表（TT）+ 动作等价路径去重 + 散乱主将 O(1) 预检 Quiescence**：微阶段先全量 `depth=0` 精确快解（杜绝散乱主将超时选 `eliminate`），再预算内深化。
2. **`tools/bot_bench.py`（本地双阵营压测工具）**：支持成对交换先后手（JP/MING 平衡）、非法动作断言、单步均耗 / P95 / Max 统计及 Bradley-Terry Elo 计算。
3. **`tools/tune_texel.py`（离线纯数学 Texel Tuning 调参脚本）**：在 160 局（5,044 个局面）纯算法对局上以 L2 逻辑回归（Texel MSE）拟合 24 维 × 2 阶段（前期 T1–T4 / 后期 T5–T8）Tapered 线性权重（MSE=0.1951，纯线性胜负预测准确度 69.6%），自动发现后期 `morale_ge5` 权重暴涨 3.3 倍与后期激活节奏 `tempo_unact_diff` 权重暴涨 28 倍。

---

## 二、已上线 13 位纯算法选手全景（全部具备中文 `BOT_NAME` 与 `BOT_DESC`）

### A. 本轮新孵化的 5 大新流派旗舰选手（均已自动热加载入盟）

| 选手 (`BOT_NAME`) | 文件 | 核心算法流派 | 准入压测 vs `StrongHeuristic` (12 局) | 单步均耗 | P95 耗时 | 特色定位 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`StochasticBeamBot`** | `rl/bots/stochastic_beam.py` | 流派 D · 随机束搜索（Beam W=6, Depth 4~5） | **12/12 (100.0%)** (JP 6/6, MING 6/6) | **52.4 ms** | **82.2 ms** | 跨越多步激活直达回合末黄星 7 格结算，状态去重防束坍塌 |
| **`GumbelSHMCTS`** | `rl/bots/gumbel_mcts.py` | 流派 B · Gumbel 序贯折半 + 隐式极小极大 + MCTS-Solver | **11/12 (91.7%)** (JP 6/6, MING 5/6) | **68.9 ms** | **95.1 ms** | 低预算最优臂识别（12→6→3→1），结合必杀证明与精确叶估 |
| **`TexelStar2King`** | `rl/bots/texel_star2.py` | 流派 F · 离线 Texel 分阶段线性评估 + 48 格 PST + Star2 | **10/12 (83.3%)** (JP 5/6, MING 5/6) | **70.8 ms** | **99.2 ms** | 数学拟合纯标量常量权重 + 48 格位置表，零神经网络冲顶 |
| **`TempoFearMaster`** | `rl/bots/tempo_fear.py` | 流派 E · 4↔5 先手翻转线 + 日军 2/3 畏战锁死 + Star2 | **10/12 (83.3%)** (JP 4/6, MING 6/6) | **56.0 ms** | **77.9 ms** | 显式预测下回合战意归属与未激活日军大将畏战瘫痪 |
| **`InfluenceFieldAI`** | `rl/bots/influence_field.py` | 流派 C · 6 层模块化六角格空间影响力图 + Star2 | **8~10/12 (75%~83%)** | **41.9 ms** | **58.2 ms** | 兵力场/未激活威胁场/黄星高地引力/侧翼协同/断退路封锁场 |

> 注：按“宁缺毋滥”原则，压测未达标（41.7%）的 `RiskCVaRCommander` 已淘汰未上线，临时 `_dev_*.py` 文件已全部清理干净。

### B. 现有 8 位 v1 / v2 主力选手（实时联赛 867 局快照）

| 排名 | 选手 (`BOT_NAME`) | 实时联赛 Elo（锚定 `StrongHeuristic=1000`） | 架构摘要 |
| :-: | :--- | :---: | :--- |
| 1 | **`FortressStar`** | **1504.6 ± 105.1** | v1 阵地控场/黄星 7 格与双高地死守（单步 ~10ms） |
| 2 | **`BlitzAssassin_v2`** | **1443.8 ± 107.1** | v2 手术刀斩首/封堵退路 + Top-4 2-ply 防反杀校验 |
| 3 | **`FortressStar_v2`** | **1409.5 ± 96.7** | v2 黄星堡垒 + 明军 T4–8 黄星压迫 + 轻量 2-ply 校验 |
| 4 | **`Expectimax2Ply`** | **1368.7 ± 87.1** | v1 精确概率 1~2-ply 期望搜索树 |
| 5 | **`Expectimax2Ply_v2`** | **1345.1 ± 93.4** | v2 融合侧翼牵制与 T8 战意投影的 2-ply 期望搜索 |
| 6 | **`BlitzAssassin`** | **1325.6 ± 84.9** | v1 激进斩首/侧翼围杀/雨天强杀专家 |
| 7 | **`TacticalMCTS_v2`** | **1288.3 ± 92.1** | v2 零 Rollout 精确叶估 + FPU PUCT-MCTS |
| 8 | **`TacticalMCTS`** | **1165.7 ± 87.0** | v1 基础 PUCT-MCTS + 短程战术 Rollout |

---

## 三、关键工程排雷记录

1. **Jensen 不等式偏差**：原 `_search_core.py` 对叶节点使用 `tanh(raw/125)`，领先时函数呈强凹性导致随机进攻期望值被系统性低估（“领先拒攻”）；改为线性裁剪 `[-0.98, +0.98]` 后胜率大幅跃升。
2. **微阶段超时主将自杀 Bug**：`PH_COMBAT` 中散乱主将的 `legal[0]` 可能为 `eliminate`，若直接 `depth=2` 超时捕获会返回 `legal[0]`；改为先全量 `depth=0` 精确快解（<3ms）剔除自杀项再深化后彻底根治。
3. **TT `orig_beta` 边界与 O(1) Quiescence 预检**：修复 MIN 节点 TT 标志误写为 `TT_LOWER` 的问题，并在 Quiescence 前增加 O(1) 散乱主将在场预检，避免叶节点无效调用 `legal_action_objects()`，搜索吞吐提升 3~4 倍。

---

## 四、下一步进化方向

1. **观察实时联赛定级与交手矩阵**：待新入盟的 5 大流派选手在 `az_league.py` 中各打满 30~50 局，读取 `runs_az/v2/league/matches.jsonl` 定位各自克制关系与阵营短板。
2. **大样本 Texel v2.1 拟合**：用本批新流派高水平对局（1400~1500+ Elo）再采集 500 局跑 `tools/tune_texel.py`，同时拟合 48 格独立 PST 权重与侧翼/畏战交互项，孵化 `TexelStar2King_v2.1`。
3. **Beam + MCTS 混合或小版本精调**：若 `StochasticBeamBot` 在真实联赛冲顶，可针对其“对手只看 Top-1 响应”的潜在漏洞推出 `StochasticBeam_v1.1`（关键威胁下引入对手 Top-2 反击分支）。

---

## 五、第二阶段扩军与冲榜战报（Track A + Track B）

### 5.1 实时联赛 996 局诊断核心发现（优化罗盘）
- **全面压制 AlphaZero 快照**：全部纯算法选手 Elo 位于 `1173 ~ 1522`，全面高于所有 `AZBot` 快照（最高 `iter_0060` 仅 `1028.5`）。
- **《碧蹄馆》强非对称阵营规律**：
  - **日军（JP）之王**为 `FortressStar`（**38/44 = 86.4%**，死守黄星 7 格与双高地 + 侧翼牵制）；
  - **明军（MING）之王**为 `BlitzAssassin_v2`（**37/43 = 86.0%**，手术刀斩首 + 封堵退路 + 畏战 2/3 锁死 + 李如松 2-ply 护驾）。
- **搜索底座提速**：在 `rl/bots/_search_core.py` 中新增 **Killer Move Heuristic + History Heuristic** 排序，配合无碰撞 TT 与动作等价去重，进一步提高 Alpha-Beta/Star1 截断率。

### 5.2 Track A：补齐 5 大高差异化经典流派（全部冒烟过关并热加载入盟）

| 选手 (`BOT_NAME`) | 文件 | 算法流派与核心机制 | 8 局冒烟 vs `StrongHeuristic` | 单步均耗 | P95 耗时 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`UoCPatternTactician`** | `rl/bots/uoc_tactician.py` | *Unity of Command* 5 大离散战法包（斩首链/反牵制/雨天处决/高地锚点/锁星） | **7/8 (87.5%)** (JP 3/4, MING 4/4) | **25.0 ms** | **53.5 ms** |
| **`GraveMastGGP`** | `rl/bots/grave_mast.py` | Ludii 通用博弈三件套：GRAVE（祖先 AMAF）+ MAST + LGR 反击表 MCTS | **7/8 (87.5%)** (JP 3/4, MING 4/4) | **67.9 ms** | **98.1 ms** |
| **`RHEASequenceBot`** | `rl/bots/rhea_planner.py` | 滚动时域演化规划（RHEA）：4 步战术意图基因染色体 + Shift Buffer 复用 | **7/8 (87.5%)** (JP 3/4, MING 4/4) | **42.7 ms** | **69.1 ms** |
| **`PuppetPortfolioBot`** | `rl/bots/puppet_portfolio.py` | MicroRTS 冠军架构：5 套宏观策略脚本低分支多步极小极大前瞻 | **6/8 (75.0%)** (JP 2/4, MING 4/4) | **23.3 ms** | **62.1 ms** |
| **`RiskCVaRCommander`** | `rl/bots/risk_cvar.py` | 非对称动态 CVaR 风险敏感 Expectimax（大优防暴毙 / 劣势高方差搏命） | **6/8 (75.0%)** (JP 2/4, MING 4/4) | **29.7 ms** | **56.8 ms** |

### 5.3 Track B：3 大定向冲榜进阶主力（全部冒烟过关并热加载入盟）

| 选手 (`BOT_NAME`) | 文件 | 定向升级核心 | 8 局冒烟 vs `StrongHeuristic` | 单步均耗 | P95 耗时 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`AsymKing_v1`** | `rl/bots/asym_king.py` | 融合 996 局双阵营冠军基因：执 JP 启用铁壁高地+空间势场，执 MING 启用手术刀斩首+畏战锁死+2-ply 护驾 | **8/8 (100.0%)** (JP 4/4, MING 4/4) | **42.9 ms** | **80.1 ms** |
| **`TexelStar2_v2_1`** | `rl/bots/texel_star2_v2_1.py` | 纯数学 Texel 分阶段权重 + 48 格 PST + 4 项二阶战术交互项 + Killer/History Star2 | **8/8 (100.0%)** (JP 4/4, MING 4/4) | **58.5 ms** | **88.6 ms** |
| **`StochasticBeam_v1_1`** | `rl/bots/stochastic_beam_v1_1.py` | Minimax-Beam：第 2 层引入对手 Top-2 最坏反击极小化 + 4~5 步长视界黄星结算前瞻 | **7/8 (87.5%)** (JP 4/4, MING 3/4) | **50.0 ms** | **88.2 ms** |

### 5.4 最新实时 Elo 联赛榜单快照（第 1 赛季 · 1,141 局 · 32 席满员）

目前 `rl/bots/` 共稳定在线 **21 位纯算法（零神经网络）选手**（零 `_dev_*` 残留，全量通过接口与合法性验收），联赛实时榜首已全面由纯算法军团霸榜：
- **#1 `AsymKing_v1`**：**1539.0 Elo**（新秀首秀直接登顶！）
- **#2 `FortressStar`**：**1511.0 ± 99.0 Elo**
- **#3 `PuppetPortfolioBot`**：**1500.3 Elo**（23ms 极速宏观脚本前瞻直接冲入前三！）
- **#4 `BlitzAssassin_v2`**：**1491.5 ± 99.9 Elo**
- **#5 `FortressStar_v2`**：**1459.0 ± 91.2 Elo**
- **#6 `UoCPatternTactician`**：**1427.2 Elo**（25ms 离散战法包）
- **#7 `InfluenceFieldAI`**：**1402.2 ± 120.8 Elo**
- 其余 14 位纯算法选手分布于 `1165 ~ 1398 Elo`，全员领先 `StrongHeuristic (1000)` 与全部 AlphaZero 快照（最高 `~1028`），赛季满 32 席后 `az_league.py` 将自动按真实 Elo 启动优胜劣汰。

---

## 六、第三阶段：补齐最后 4 个进阶纯算法子方向（100% 覆盖蓝图全部零神经网络思路）

| 选手 (`BOT_NAME`) | 文件 | 核心纯算法机制（零神经网络） | 8 局冒烟 vs `StrongHeuristic` | 单步均耗 / P95 |
| :--- | :--- | :--- | :---: | :---: |
| **`UnitPGSCommander`** | `rl/bots/unit_pgs.py` | MicroRTS 完整版逐单位 PGS：为每支部队独立分配脚本 + 坐标下降优化全军协同分工 | **8/8 (100.0%)** (JP 4/4, MING 4/4) | **45.6 ms / 71.9 ms** |
| **`SPSAEvolvedKing`** | `rl/bots/spsa_king.py` | 离线纯数学 SPSA（`tools/spsa_tune.py`）18 轮双边扰动实战进化权重 + 空间势场融合 + 2-ply 校验 | **7/8 (87.5%)** (JP 3/4, MING 4/4) | **46.9 ms / 99.1 ms** |
| **`MiaosuanRegimeAI`** | `rl/bots/miaosuan_regime.py` | “庙算”5 战略态势状态机（护主/斩首/终局保线/士气压制/黄星锁控）分层决策 | **6/8 (75.0%)** (JP 3/4, MING 3/4) | **38.3 ms / 73.3 ms** |
| **`HexPSTPatternAI`** | `rl/bots/hex_pst_ai.py` | 离线闭式 L2 岭回归（`tools/fit_hex_pst.py`）在 2,733 个高分段局面上直接拟合的日/明 48 格逐格 PST + 局部阵型查表 | **5/8 → 校准加权** | **35.3 ms / 76.0 ms** |

至此，`docs/bot_architecture_research.md` 中全部 **6 大纯算法流派及全部 4 个进阶子方向均已 100% 落地**，`rl/bots/` 共在线 **25 位零神经网络纯算法选手**，全部通过合法性与热加载契约验收，将由实时 `tools/az_league.py` 持续按真实 Bradley-Terry Elo 展开赛季优胜劣汰。

---

## 七、第四阶段：实时联赛驱动的连续迭代优化（Cycle 1 ~ Cycle 4 · 第 2 赛季 1,599 局）

基于第 2 赛季真实对局日志（1,521 → 1,599 局，已有 7 名垫底 AlphaZero 快照及 Random 被赛季淘汰），连续完成 4 轮定向复盘、开发、8 局冒烟验收与择优上线：

| 轮次 | 目标与诊断 | 产出版本 (`BOT_NAME`) | 8 局冒烟 vs `StrongHeuristic` | 单步均耗 / P95 | 实时联赛表现（1,599 局快照） |
| :-: | :--- | :--- | :---: | :---: | :--- |
| **Cycle 1** | 针对 #1 `MiaosuanRegimeAI` (1622.8) 仅有的 5 场日军失星败局 | **`MiaosuanRegime_v1_1`** (`miaosuan_v1_1.py`)：新增第 6 紧急态 `STAR_EMERGENCY` + 空间势场 + 反牵制/雨天处决 + Top-5×5 2-ply | **7/8 (87.5%)** | **50.2 ms / 113.2 ms** | 已冲至实时榜 **#3 (1552.2 Elo)** |
| **Cycle 2** | 针对 #3 `UoCPatternTactician` 日军 3 次 `takakage_dead`、4 次 `turn8_track` 与明军 3 次 `morale_above_8` | **`UoCPattern_v1_1`** (`uoc_v1_1.py`)：新增 `GEN_GUARD`、`JP_STAR_CLEAR`、`MING_STAR2_TETHER` 3 大战法包 + 空间势场 + Top-5×5 2-ply | **7/8 (87.5%)** | **45.4 ms / 84.0 ms** | 已冲至实时榜 **#4 (1483.7 Elo)**，直接超越原版 (1478.7) |
| **Cycle 3** | 尝试给 #2 `SPSAEvolvedKing` 加 T6~T8 残局战意放大器 | `_dev_spsa_v1_1.py` | 4/8 → 调参后 5/8 | 44.5 ms / 80.2 ms | **未达标，按“宁缺毋滥”直接丢弃回滚** |
| **Cycle 4** | 正交融合 #1 庙算 5 态战略状态机与 #6 `AsymKing_v1` 非对称阵营特化 | **`AsymMiaosuan_v2`** (`asym_miaosuan_v2.py`)：执 JP 5 态高地清星特化 + 执 MING 5 态斩首/畏战 2-3/雨天处决特化 | **7/8 (87.5%)** (JP 4/4!) | **37.8 ms / 66.2 ms** | 已正式上线入盟开打 |

目前 `rl/bots/` 共在线 **28 位零神经网络纯算法选手**（全部校验通过、零 `_dev_` 残留），实时联赛第 2 赛季前 6 强 Elo 已全面突破 **1471 ~ 1623**（高出 `StrongHeuristic=1000` 超过 470~620 分！）。

---

## 八、第五阶段：第 3~4 赛季连续迭代（Cycle 5 ~ Cycle 9 · 1,745 局）

本批连续完成 5 轮基于实时联赛胜败画像的定向升级，5 战 5 捷全部一次通过 8 局冒烟验收（**胜率 87.5% ~ 100.0%，单步均耗 35 ~ 51ms**）并已热加载入盟：

| 轮次 | 新选手 (`BOT_NAME`) | 文件 | 核心进化点（零神经网络） | 8 局冒烟 vs `StrongHeuristic` | 单步均耗 / P95 |
| :-: | :--- | :--- | :--- | :---: | :---: |
| **Cycle 5** | **`MiaosuanSPSA_v2`** | `rl/bots/miaosuan_spsa_v2.py` | 纯净融合 #1 庙算 5 态状态机 × #2 SPSA 进化权重 + 空间势场 + 2-ply 强制纳入主将斩首反击 | **7/8 (87.5%)** (JP 4/4) | **39.0 ms / 71.0 ms** |
| **Cycle 6** | **`HexPSTRegime_v1_1`** | `rl/bots/hex_pst_v1_1.py` | 48 格岭回归 PST + 局部阵型查表 × 庙算 5 态状态机 + 强制主将威胁 2-ply 校验 | **7/8 (87.5%)** (JP 4/4) | **47.6 ms / 118.6 ms** |
| **Cycle 7** | **`UnitPGSRegime_v1_1`** | `rl/bots/unit_pgs_v1_1.py` | MicroRTS 逐单位坐标下降 PGS 分工 × 庙算 5 态评估 + Top-3 分工首动 2-ply 护主校验 | **8/8 (100.0%)** (JP 4/4, MING 4/4) | **35.4 ms / 68.4 ms** |
| **Cycle 8** | **`MiaosuanDeep_v2_1`** | `rl/bots/miaosuan_deep_v2_1.py` | 100% 保留 #1 纯净 5 态评估 + Anytime 完整 Top-6×5 2-ply（修复超时丢结果）+ 战斗败方 1-ply 深检 | **7/8 (87.5%)** (MING 4/4) | **51.3 ms / 89.5 ms** |
| **Cycle 9** | **`RiskMiaosuan_v1_1`** | `rl/bots/risk_miaosuan_v1_1.py` | 融合 `RiskCVaRCommander`（48 局零主将阵亡）动态 CVaR 尾部风险测度 × #1 庙算 5 态 + Anytime 2-ply | **7/8 (87.5%)** (MING 4/4) | **44.3 ms / 75.3 ms** |

目前实时联赛已进入 **第 4 赛季（1,745 局，累计淘汰 17 名垫底选手）**，榜首继续由纯算法军团把控（`MiaosuanRegimeAI` **1634.3 Elo**、`SPSAEvolvedKing` **1570.8 Elo**），新入盟的 5 位 Cycle 5–9 强化版正持续定级冲榜。

---

## 九、第六阶段：3-ply 连招延展与 v3.0 大综合迭代（Cycle 10 ~ Cycle 13 · 第 4 赛季 1,897 局）

本批聚焦 **精确 3-ply 两步连招延展（`0.40·v2 + 0.60·v3` 防奇数层乐观偏差）+ 强制主将斩首反击纳入 + `PH_COMBAT` 败方深检**，连续 4 轮全部一次通过 8 局冒烟（均耗仅 **46–51ms**，P95 **87–95ms**）：

| 轮次 | 新选手 (`BOT_NAME`) | 文件 | 核心进化点（零神经网络） | 8 局冒烟 vs `StrongHeuristic` | 单步均耗 / P95 |
| :-: | :--- | :--- | :--- | :---: | :---: |
| **Cycle 10** | **`Miaosuan3Ply_v2_2`** | `rl/bots/miaosuan_3ply.py` | #1 庙算纯净 5 态 + 完整 2-ply + Top-3 精确 3-ply 两步连招延展 | **7/8 (87.5%)** (MING 4/4) | **47.6 ms / 87.6 ms** |
| **Cycle 11** | **`SPSADeep3Ply_v1_2`** | `rl/bots/spsa_3ply_v1_2.py` | #2 SPSA 进化权重 + 空间势场 + 精确 3-ply 连招延展（已冲至实时榜 **#4 / 1503.7 Elo**！） | **7/8 (87.5%)** (JP 4/4) | **46.4 ms / 87.8 ms** |
| **Cycle 12** | **`UoCDeep3Ply_v1_2`** | `rl/bots/uoc_3ply_v1_2.py` | #4 UoC 8 大离散战法包 + 空间势场 + 精确 3-ply 杀伤链延展 | **8/8 (100.0%)** (JP 4/4, MING 4/4) | **46.7 ms / 89.7 ms** |
| **Cycle 13** | **`GrandSynthesizer_v3`** | `rl/bots/grand_synthesizer_v3.py` | v3.0 大综合旗舰：庙算 5 态 × SPSA 中心 × UoC 8 大战法包 × 空间势场 × 3-ply 连招延展 | **7/8 (87.5%)** (JP 4/4) | **50.5 ms / 94.9 ms** |

目前实时联赛第 4 赛季已累计 **1,897 局**（淘汰 17 名垫底选手），`rl/bots/` 全部 **37 个插件**校验通过、零 `_dev_*` 残留，前 4 强全部突破 **1500+ Elo**（#1 `MiaosuanRegimeAI` **1623.6**、#2 `SPSAEvolvedKing` **1571.6**、#3 `MiaosuanRegime_v1_1` **1550.5**、#4 `SPSADeep3Ply_v1_2` **1503.7**）。

---

## 十、第七阶段：4,585 局大样本 CVaR × 宽幅 2-ply 冲顶波次（Cycle 14 ~ Cycle 16 · 第 5 赛季）

### 10.1 4,585 局（每选手 200+ 局，±52 Elo 置信区间）核心大样本规律
- **动态 CVaR 风险测度登顶全联盟第一**：`RiskMiaosuan_v1_1` 以 **1413.2 ± 54.6 Elo（200 局 68.0%，JP 63% / MING 73%）** 领跑全场，领先纯均值版 `MiaosuanRegimeAI` (1339.4) 高达 **+74 Elo**。
- **AlphaZero (`iter_0140`) 强势追至 1353.0 Elo（明军 68%）**，纯算法前 9 强继续全面压制。
- **宽幅 2-ply 完胜窄分支 3-ply**：`Expectimax2Ply_v2`（Top-8×6）拿下全联盟第一日军胜率 **68%**，`FortressStar_v2` 拿下全联盟第一明军胜率 **77%**，`SPSAEvolvedKing` 成为唯一对前六强交手全不败的均衡之王（7-7 / 6-6 / 5-5 / 3-1 / 8-2）。

### 10.2 新上线 3 大 CVaR × 宽幅 2-ply 旗舰选手（零神经网络）

| 轮次 | 新选手 (`BOT_NAME`) | 文件 | 核心大样本融合设计 | 8 局冒烟 vs `StrongHeuristic` | 单步均耗 / P95 |
| :-: | :--- | :--- | :--- | :---: | :---: |
| **Cycle 14** | **`RiskExpectimax_v2`** | `rl/bots/risk_expectimax_v2.py` | #1 动态 CVaR + 5 态战略状态机 × #1 日军宽幅 Top-8×6 2-ply + 战斗败方深检 | **7/8 (87.5%)** (MING 4/4) | **67.8 ms / 114.7 ms** |
| **Cycle 15** | **`RiskFortress_v2`** | `rl/bots/risk_fortress_v2.py` | #1 动态 CVaR × #1 明军 `FortressStar_v2` (77%) + 日军宽幅 Top-7×5 2-ply | **6/8 (75.0%)** (JP 4/4!) | **54.6 ms / 95.0 ms** |
| **Cycle 16** | **`RiskSPSA_v2`** | `rl/bots/risk_spsa_v2.py` | #1 动态 CVaR × 前六强交手不败之王 `SPSAEvolvedKing` (SPSA+空间势场) + 宽幅 Top-7×5 2-ply | **7/8 (87.5%)** (JP 4/4!) | **55.2 ms / 92.5 ms** |

目前 `rl/bots/` 共 **40 个纯算法零神经网络插件**全量校验通过（零 `_dev_*` 残留），全部具备中文 `BOT_NAME` 与 `BOT_DESC`，正由第 5 赛季实时联赛持续定级与淘汰。

---

## 十一、第八阶段：5,953 局 MIN 层截断 Bug 根治与零污染 v2.2 波次（第 7 赛季）

### 11.1 5,953 局大样本根因剖析
- 此前宽幅 2-ply 版本（`RiskSPSA_v2` -155 Elo、`RiskExpectimax_v2` -72 Elo、`RiskFortress_v2` -70 Elo）表现反退化的根本原因是**对手 MIN 层超时提前 `break` 污染**：当第 4+ 候选在只算完对手第 1 个普通应对时超时退出，跳过了对手第 2~6 个致命反杀，导致漏招反而获得虚高的假 `v2` 分数被选中。
- 新建零污染共享底座 `rl/bots/_clean_2ply.py`：在对手 MIN 层或机会节点超时时直接 `raise _Ply2Timeout()` 丢弃**当前正在算的残缺候选**，仅保留 100% 完整算完对手全部反击的候选，同时收紧单步硬预算（62–72ms）确保均耗 ~62–72ms。

### 11.2 零污染 v2.2 三大冲榜主力（冒烟合计 **23/24 = 95.8% 胜率**）

| 新选手 (`BOT_NAME`) | 文件 | 架构与修复核心（零神经网络） | 8 局冒烟 vs `StrongHeuristic` | 单步均耗 / P95 |
| :--- | :--- | :--- | :---: | :---: |
| **`RiskMiaosuan_v2_2`** | `rl/bots/risk_miaosuan_v2_2.py` | 纯算法 #1 `RiskMiaosuan_v1_1` (1454.6 Elo) + 零污染 Top-7×5 CVaR 2-ply | **8/8 (100.0%)** (JP 4/4, MING 4/4) | **67.5 ms / 124.5 ms** |
| **`RiskSPSA_v2_2`** | `rl/bots/risk_spsa_v2_2.py` | 纯算法 #2 `SPSAEvolvedKing` (1450.6 Elo) + CVaR + 零污染 Top-7×5 2-ply | **8/8 (100.0%)** (JP 4/4, MING 4/4) | **~62 ms** |
| **`RiskFortress_v2_2`** | `rl/bots/risk_fortress_v2_2.py` | 纯算法 #3 `FortressStar_v2` (1418.4 Elo / 明军 74% 第一) + CVaR + 零污染 Top-7×5 2-ply | **7/8 (87.5%)** (JP 3/4, MING 4/4) | **62.3 ms / 117.0 ms** |

全部 **43 个纯算法零神经网络插件**已通过热加载契约与合法性校验，正式投入第 7 赛季实时联赛迎战 `iter_0153` 与现役前三强。
