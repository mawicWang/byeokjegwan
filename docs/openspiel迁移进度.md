# OpenSpiel 迁移进度（2026-12-20）

## 任务
放弃自研 PPO，改用 DeepMind OpenSpiel（已装 2.0.2 wheel）重设计训练与模型，看效果。
用户要求精读官方文档/源码（已做：tic_tac_toe.py 模板、mcts.py、alpha_zero evaluator、backgammon chance 模式、evaluate_bots、lru_cache）。
官方 alpha_zero.py 依赖 JAX 不可用 → 自写 PyTorch 训练循环 + 官方 mcts.MCTSBot。
Gemini 建议已审校：采纳 Hex-Conv/边方向平面/FiLM/禁镜像/价值GAP；驳回"动作空间300-400维"（实际40392）与 Gumbel MuZero（JAX 不可用）；纠正玩家索引（0=JP,1=MING）。

## 已完成
### 引擎改造（core/bjg_core/state.py + hex.py，全部等价优化，28 项测试通过）
- `Game.dice_hook`（默认 None 走原 RNG）+ `_roll(kind,n,**info)` 统一掷骰入口；5 处掷骰接入：weather(2骰)/combat(1或2骰,info含terrain,total,defense)/rally(2骰,info含need)/bombard(1骰)。
- `unit_at` O(1)：`self._occ` 占位索引 + `_set_cell(u,cell)` 统一改格入口 + `_rebuild_occ()`；deserialize 后重建。
- `legal_actions` 状态级缓存 `_legal_cache`（step 前失效；deserialize 置 None）；对拍 60 局零差异。
- hex.py 新增 `neighbors_cached` / `neighbors_with_dirs`（预计算查表，方向 0=W 1=E 2=NW 3=NE 4=SW 5=SE）。
- pytest 已装入 .venv（阿里云镜像）。回归耗时 7s。

### rl/bjg_spiel.py（适配层，已验证）
- 注册名 `python_bjg`；GameType SEQUENTIAL/EXPLICIT_STOCHASTIC/PERFECT_INFORMATION/ZERO_SUM/TERMINAL；参数 bombard=False（parameter_specification 用普通 dict {"bombard": False}，pyspiel 无 GameParameter）。
- 玩家 0=JP 1=MING；`_SIDE_OF_PLAYER`/`_PLAYER_OF_SIDE`。
- **二值机会节点**（精确概率）：weather [(0,5/6晴),(1,1/6雨)]；combat [(0,1-p),(1,p)]，p=_combat_win_prob(total,defense,terrain)（need=def-total；advantage: 1-((need-1)/6)²；disadvantage: ((7-need)/6)²；none: (7-need)/6；边界钳制）；rally 2d6 和精确计数；bombard 4 结果 id=弹数 [1/6,2/6,2/6,1/6]。零概率过滤。`_outcome_dice` 给代表骰。
- **机会计数链** `_resolve_pending`：玩家动作后探针骰([1]*n)试运行收集请求序列，每确认一个机会结果重放一次，直到全部落实才提交 `self._gm`。`_pending={"action_id","dice"}`、`_chance_req=(kind,n,info)`。
- clone() 手动浅拷贝（_clone_engine：copy.copy state/units，事件列表浅拷贝）34µs；obs 59µs；legal 1µs；serialize 0.04ms。
- 序列化：`_to_struct` 返回 {"engine": gm.serialize(), "pending_action", "pending_dice"}；`game.new_initial_state(dict或StateStruct)` 恢复（含 mid-chance）；`game.deserialize_state(str)` 官方历史重放也可用。serialize() 返回官方 history 字符串（非 JSON）。
- 观测：BjgObserver，board[30,6,9]（静态17+entry2+动态11）+global[92]（17标量+15单位×5），OBS_SHAPE=(1712,)。视角旋转（pov 默认 JP）。静态平面预计算 _STATIC。终局不可取观测。
- Bot：BjgRandomBot(player_id, rng=np RandomState)、BjgHeuristicBot(player_id, seed)（包 rl/agents.HeuristicAgent，经 action_id 转换）。
- `load_game(bombard=False)` 便捷函数。

### 实测性能
- 随机对局 ~94 步/局（含 ~13 机会节点），300 局 6.1s；JP/MING 随机胜率约 43/57。
- MCTS+RandomRolloutEvaluator：48 sims/s（rollout 到终局太慢，仅基线用）。
- **MCTS+哑评估器（无 rollout，PUCT）：64 sims 5697/s；256 sims 2315/s** → 训练用价值网络评估器完全可行。
- 官方接口：`mcts.MCTSBot(game, uct_c, max_simulations, evaluator, solve=True, random_state=np.random.RandomState, child_selection_fn=mcts.SearchNode.puct_value, dirichlet_noise=(eps,alpha), dont_return_chance_node=True)`；`bot.mcts_search(state)` 返回根 SearchNode（children 有 action/explore_count/total_reward/prior/player）；`bot.step_with_policy(state)` 返回 (policy,action)。
- Evaluator 契约：evaluate(state)→np.array([v,-v])（视角=current_player）；prior(state)→[(action,prob)] 仅合法动作；chance 节点返回 state.chance_outcomes()。官方 AlphaZeroEvaluator 用 lru_cache.LRUCache(max_size).make(key,fn)，key=obs.tobytes()+mask.tobytes()。
- `evaluate_bots(state, bots, rng)`（from open_spiel.python.algorithms.evaluate_bots import evaluate_bots），rng=np.random.RandomState。
- 机器：10 核 32GB Apple Silicon，torch 2.15.0 CPU。

### rl/bjg_net.py（刚写完，未测试）
- HexConv：7 方向（6邻+自身）各一个 Linear(cin,cout,bias=False)，gather 索引 [7,54]（越界指向自身），x[B,C,54]。
- BjgNet(ch=64,n_blocks=4,gdim=128,policy_rank=64)：stem HexConv(30→64)+GroupNorm(8) → 4×HexResBlock(双HexConv+GroupNorm+FiLM(g→2ch)) → GAP(64) ⊕ g_mlp(92→128→128) → fuse 2×ResMLP(192,LayerNorm) → policy 192→64→40392；value 192→64→1→tanh。
- forward(board[B,30,6,9], glob[B,92]) → (logits, value[B])。
- infer(obs扁平, legal_ids) → ({aid:prob}, v)（inference_mode）。
- obs_batch_to_tensors / split_obs / count_params 辅助。
- N_BOARD=1620；从 bjg_spiel import N_PLANES=30, N_GLOBAL=92, BOARD_SHAPE, OBS_SHAPE。

### rl/az_train.py（Todo #2 完成，已验证）
- NetworkEvaluator：官方契约 evaluate→[v,-v]、prior→合法(action,prob)；LRU key=obs.tobytes()+mask.tobytes()，**切分偏移=N_OBS*4=6848**（不是 N_BOARD*4）；cache_hits 用 cache.info().hits。
- AZBot：mcts.MCTSBot(solve=False, PUCT, dont_return_chance_node=True, dirichlet)；search() 自建温度采样（t=1 前12决策，之后 argmax），返回根访问分布；**注意 MCTSBot.step_with_policy 返回的是 one-hot 不是访问分布**，必须用 mcts_search+children explore_count。
- ReplayBuffer：稀疏 (acts,probs)+obs+z（按视角翻转），容量150k，含 state_dict 断点。
- train_steps：仅合法动作 CE（target.sum>0 掩码行）+价值 MSE，grad clip 5。
- eval_matches：官方 evaluate_bots，model 交替执 JP/MING；对手 BjgRandomBot(rng=RandomState)/BjgHeuristicBot(seed)；另有 GreedyNetBot 裸网络快评。
- checkpoint：net/opt/iter/buffer/rng_np/torch_rng，原子替换 .tmp→pt；--resume 验证通过。
- 实测：真实网络自博弈 ~400 sims/s（含 Python 搜索开销；单线程推理1.2ms 是瓶颈）；sims=64 一局 ~9s（55决策）、128 ~29s、256 ~56s。LRU 命中 ~50%。
- 冒烟：6局+30步训练+评估 30.7s 通过；vs random 4:0、vs heuristic 1:3（仅6局训练，正常）。

## 进行中
- Todo #3：正式训练 runs_az/main1（后台进程 proc_55，日志 runs_az_main1.log）：
  `--iters 400 --games-per-iter 8 --sims 64 --train-sims 128 --steps-per-iter 48 --batch 128 --eval-every 25 --eval-games 10 --checkpoint-every 10`
  预计 ~80s/迭代，总计 ~9h。每25迭代评估 vs random/heuristic 各10局（交替执子）+裸网络4局。
  完成后：汇报胜率曲线与最终效果（对照旧 PPO vs heuristic 0:20），更新本文档。
- 中断恢复：`--resume runs_az/main1/checkpoint.pt --iters <更大值> --out runs_az/main1`（同参数）。

## 看板与数据审计（2026-12-20 午后）
- 网页版：TensorBoard（官方 ppo_example 同款），http://127.0.0.1:6016，logdir=runs_az；
  桥接 rl/az_dashboard.py --tensorboard 增量写（.last_step 标记），刷新循环每分钟；静态图 --run 直接重跑。
- 已修 bug：① az_train 日志 sims_per_s 误用累计决策数（虚高3-4万）→改 iter_decisions（运行中进程仍用旧码，
  该字段历史值不可信；看板吞吐用 buffer 增量/耗时，正确）；② TB 全量重写致重复点→增量写+清旧事件文件（已移废纸篓）；
  ③ 评估前胜率 0 占位→只在真实评估迭代写点。
- 审计结论：网页数值与 log.jsonl 逐一相符（iter100: vs_random 9:1, vs_heuristic 2:8, greedy 0:5）。
- 训练状态 @iter123/984局：ploss 8.3→3.4 平台期，vloss~0.28；自博弈 JP 胜率 41%（随机基线43%）。
  评估 vs heuristic：iter25 1:9 → iter50 4:6 → iter75 3:7 → iter100 2:8（波动，无上升趋势）；
  **分阵营：JP 全败、MING 多数胜**——JP 策略明显弱，疑似日军视角学习不足（待查：样本阵营分布/价值偏置）。
  对照旧 PPO 0:20 已有进步，但远未稳定超越启发式。

## 当前任务：对局回放（用户最新要求）
- 用户原话："还是和之前一样，用最新的评估的对局历史，replay给我看看，我感受一下，循环播放，不要重复哦"
- 旧做法线索：tools/model_play.py（TCP 接 Godot UI，--side BOTH --games 0 无限循环 --reload 跟随最新ckpt --sample 采样多样性）；
  但它用旧 ppo.Policy+encode_obs(198维)，与新 AZ 模型不兼容，需写 tools/az_play.py 适配：
  BjgNet 加载 runs_az/main1/checkpoint.pt（ck["net"]），动作转换用 rl.bjg_env.ACTIONS/action_id，
  引擎侧 Game.deserialize(resp["state"])、g.legal_actions() 对象列表、g.state.phase=="gameover"。
  采样出招保证局局不同；双方模型自动观战；每局新 seed。
- 待查：run_game.sh 如何启动 UI 与 TCP 端口；core 内 API 服务文件（cmd: hello/new/serialize/act，sync 广播）。
- 项目根有 assets/map.jpg、godot/（勿改 godot）；tmp_preview 有旧预览图。
- 训练 proc_55 仍在跑（iter123+），TensorBoard proc_84 端口6016，刷新循环 proc_85。

## 空过诊断（iter140，用户观察到大量空过）
- 不是 bug，是学出的退化保守策略（双方都"动手就输、不动保本"）：
  - 缓冲 33450 个行动阶段样本：pass 平均目标质量 0.332，55.6% 决策 pass 为最优；
    pass 样本平均价值 +0.006，非 pass 样本 -0.400 → 网络学到"行动=输"。
  - 裸网络首个行动决策 pass 先验 0.484（61 个合法动作）。
  - 4 局自博弈（sims64/temp12/noise0.25,0.5）：JP 每局 pass≈7（约每回合让一次），
    局1 JP 仅 1 move+8 pass 却获胜（MING 23 次 wait 龟缩，黄星2格无明军→战意每回合+1→>8）。
  - 规则机制：回合末黄星检查（周边6格有明军→战意-1；2格内无明军→+1），
    初始5，双方不动→8回合战意8→JP胜；明军靠近→-1/回合→<1 明军胜。
    进攻方风险大（攻击骰/散乱/上山-士气/撤退+对手士气/斩首立即败）→自博弈互龟→pass 自我强化。
  - 评估 JP 全败原因：启发式 MING 会进攻压战意，JP 模型龟缩不防守黄星→崩盘。
- 候选修复方向（待用户确认）：①自博弈前 N 决策禁 pass/wait 强制开局展开；
  ②加大探索（temp-moves 12→30、noise-alpha 0.5→1.0、sims 提升）；③对手池混入启发式防互龟坍缩。
- 观战已提速：tools/az_play.py --sims 32 --delay 0.2（proc_94，端口51937，UI proc_91）。

## 五项修复执行计划（用户已授权，proc_55 已停 exit143）
1. H1 rl/bjg_spiel.py:88 `_build_static_planes`：`for d,nb in enumerate(H.neighbors(...))` 改
   `for nb in H.neighbors(...): d=H.neighbor_dir(cell,nb)`；_STATIC 构建后加断言：
   (2,0)-(2,1) 溪流+桥 dir E=1 → p[6,2,0]==1 且 p[12,2,0]==1；(5,0)-(4,0) 溪流 dir NE=3 → p[8,5,0]==1；
   再全格遍历对照 neighbor_dir 校验。
2. H2 rl/az_train.py：默认 noise-eps 0.25→0.3、noise-alpha 0.5→0.2、temp-moves 12→28；
   self_play 加 opp_prob=0.25：随机选一侧用 BjgHeuristicBot（bjg_spiel 已导出），
   对手决策不记样本；新增 CLI --opp-prob 默认 0.25。
3. M5 rl/bjg_spiel.py:188 `g.events = list(gm.events)` → `g.events = []`（克隆仅 MCTS 用，
   step 返回 events[start:] start=0 仍正确）。
4. M6 rl/bjg_net.py HexConv.forward：保留 linears ModuleList（checkpoint 键兼容），
   forward 里 W=torch.stack([l.weight...]) [7,cout,cin]；xg=xf[:,gather,:] [B,7,54,C]；
   out=torch.einsum('bdnc,doc->bno',xg,W)+bias → transpose。改后随机权重数值等价校验。
5. H3 rl/az_train.py NetworkEvaluator：key=obs.tobytes()（去 mask）；缓存改存 (全量logits,v)，
   prior() 时按当前 state.legal_actions 过滤+softmax（防同 obs 不同 legal 碰撞）；
   _infer 不再从 key 切 mask；cache_size 降为 20000（每局新建 bot，实际唯一叶 ~3k）。
   注意 _OBS_BYTES/state_legal_from_mask 相关代码同步清理；az_play/GreedyNetBot 走 net.infer 不受影响。
- 冒烟：--iters 2 --games-per-iter 4 --sims 64 --steps-per-iter 20 --batch 64 --eval-every 2
  --eval-games 4 --checkpoint-every 2 --out runs_az/smoke_fix；核对 sims_per_s（旧基线 ~400）、
  无报错、缓冲 pass argmax 占比（旧 55.6%）。
- 然后 runs_az/main1 移入废纸篓（用户授权清空），重启训练原命令：
  `.venv/bin/python rl/az_train.py --iters 400 --games-per-iter 8 --sims 64 --train-sims 128
  --steps-per-iter 48 --batch 128 --eval-every 25 --eval-games 10 --checkpoint-every 10
  --out runs_az/main1 > runs_az_main1.log 2>&1`（新默认噪声/温度/对手混入自动生效）。
- 周边进程：proc_84 TB:6016、proc_85 刷新循环（读 main1/log.jsonl，清场时先 ps 查其命令，
  必要时停掉待新训练启动后重启）；proc_91 Godot UI + proc_94 观战（端口 51937，每局重载
  checkpoint，清场后短暂沿用旧权重属预期）。
- 本会话已 Read 覆盖：bjg_spiel.py 全文、bjg_net.py 全文、az_train.py 全文、bjg_env.py 全文、
  hex.py 全文（Edit 前置条件已满足）。core/ 不许改。

## 回放真实对局历史（用户纠正：az_play 是现跑演示局；要最新真实评估/自博弈历史，循环不重复）
事实：BjgState 无 action_history（Python 自定义 State），须训练侧自记动作序列。
server 接口：cmd load {"state":dict}→Game.deserialize+广播 obs(exclude 请求方)；
cmd serialize→{"state":...}；BjgState.engine 可用。
计划：
1. az_train.py：self_play/eval_matches 加 records 列表参数，每局 append
   {"initial": 初始 engine.serialize(), "history": [int a...含 chance], "returns": list,
    "opp":..., "model_side":..., "greedy":...}；main 写 out/games/selfplay_iter%04d.jsonl、
   eval_iter%04d.jsonl（每迭代/每评估一组文件）。
2. 新建 tools/az_replay.py：Client 照抄 az_play；读 games 目录 --kind eval 优先；
   按 (文件名,局序) 播未播过的；每局 cmd load initial，再逐步本地
   game.new_initial_state({"engine":initial,"pending_action":-1}) apply_action，
   每步后 cmd load bs.engine.serialize()（UI 经广播刷新）；follow 循环等新文件不重复。
3. 停 proc_110(az_play)；离线用最新 ckpt 跑同配置评估(eval_matches sims=128 10局
   vs random/heuristic + greedy)带 records 落盘 → 立即有得播；起 az_replay --follow。
4. proc_107 旧码无记录 → kill，原命令加 --resume runs_az/main1/checkpoint.pt 重启
   （权重/缓冲不丢，回退<10迭代），此后训练自动落历史。
进程：proc_107 训练旧码、proc_108 TB刷新、proc_110 az_play、proc_84 TB:6016、proc_91 UI 端口51937。
训练原命令：.venv/bin/python rl/az_train.py --iters 400 --games-per-iter 8 --sims 64 --train-sims 128
--steps-per-iter 48 --batch 128 --eval-every 25 --eval-games 10 --checkpoint-every 10 --out runs_az/main1
五项修复已验证：H1 断言过、M6 误差1.4e-6、M5 34µs、H3 键6848B、H2 冒烟 pass 19.5%、sims/s 732-801。
已完成：az_train 记录 selfplay/eval 每局 initial+history+returns 落 games/*.jsonl；
tools/az_replay.py 新建（load 重建+逐步 load 广播，follow 不重复，kind both=评估优先自博弈垫场）；
离线评估 iter50 25局落 eval_iter0050.jsonl（vs_random 8:2 / vs_heuristic 1:9 / greedy 0:5）；
训练 proc_123 从 iter50 续跑（buffer 14516）带记录；回放 proc_124 kind both。

## 并行化+回放升级方案（用户要求：并发自对弈/训练提速；回放只看最新最优评估局）
OpenSpiel Python MCTS 单 bot 单线程；官方并行模式=多进程自对弈+异步训练。设计：
1. az_train.py 加 --workers（默认4）：mp.get_context("spawn").Pool；顶层 _sp_worker(args)
   （torch.set_num_threads(1)、自建 net/game/rng，读 out/weights_cur.pt {"version","net"}，
   调 self_play(records=[rec]) 返回 (samples,result_jp,decisions,rec,infer,hits)）。
   主进程每迭代前写 weights_cur.pt（version=it）+ pool.map_async 预取下一迭代 8 局
   （流水线：训练步与下一迭代自对弈重叠）；主线程 torch 2 线程做 train_steps。
   workers=0 走原串行路径。iter1 需先同步取一批。缓冲/优化器只在主进程。
2. eval_matches 拆单局函数 _eval_one(game,net,seed,sims,opp,side,greedy,uct_c)→(win,detail,rec)，
   顶层 _eval_worker 包装；主进程 pool.map 并行 25 局；rng 种子由主进程派发保证可复现。
3. sims_per_s 统计口径不变（iter_decisions*sims/t_play）；流水线后 t_play≈max(0,取结果等待)。
4. tools/az_replay.py 重写选择逻辑：只读最新 eval_iter*.jsonl（按迭代号排序取最大），
   排序 key：模型获胜优先 > opp==heuristic > 非greedy > 局序；只播获胜局（无获胜局则播全部并提示）；
   轮询发现更大迭代号文件→立即切新列表重播；同文件内不重复；播完 sleep 等新文件。
5. 停 proc_123（旧串行训练）与 proc_125（旧回放）；冒烟 --workers 4 --iters 2 对比 sims_per_s
   （串行基线 732-801，期望 >2000）；然后 --resume runs_az/main1/checkpoint.pt 续跑正式训练
   （原参数 + --workers 4）；起新回放。
注意：spawn worker import rl.az_train 不触发 main（有 __main__ 守卫）。
落地修订：权重改按版本独立文件 weights_{version}.pt（原子写，保留最近3个sp+1个eval自动清理），
worker 按任务携带的 version 加载，彻底消除覆盖竞态；worker 初始化 torch.set_grad_enabled(False)
（推理免建图），train_steps 自管梯度开关。
实测（M4：4P+6E）：workers=4 流水线 sims/s 1083→1178；workers=6 达 1981→2451（稳态 wait≈0，
自对弈完全被训练步掩盖）。正式训练每迭代 33-44s（串行）→14-18s（并行6），约2.4倍；
剩余瓶颈=主进程训练步（batch128 前向65ms+反向，约300ms/步）。
已试无效：残差块 gradient checkpointing 仅省12%；torch AOTInductor 编译反而变慢（98ms vs 65ms），不采用。
训练现状：proc_135 并行6续跑（resume iter110，buffer 31k+）；回放 proc_132 只播最新评估获胜局
（iter100：vs_random 9:1 / vs_heuristic 2:8，模型执明军已能赢启发式）。
进程现状：proc_135 并行训练、proc_132 新回放、proc_108 TB刷新、proc_84 TB:6016、proc_91 UI 端口51937。

## 破平台期配置切换（用户批准，iter150 评估点后落地）
诊断：iter40 起 ploss 走平（4.13→3.99）、vloss 微升、vs_heuristic 100 迭代无进步（iter125 0:10、
iter150 2:8 且 MING 执子 4/5 vs JP 0/5）→ 目标信噪比不足而非样本量不足。
代码改动（rl/az_train.py）：ReplayBuffer.trim_to(n)；resume 时 opt lr 以命令行为准 + buffer 裁剪；
eval 日志加 vs_{opp}_by_side（JP/MING 各 n/2 局胜数）。
新配置（proc_146，caffeinate -is 防休眠，resume iter170）：--iters 1500 --games-per-iter 16
--sims 128 --train-sims 256 --steps-per-iter 48 --batch 128 --lr 5e-4 --buffer 30000
--eval-every 25 --eval-games 20 --checkpoint-every 10 --workers 6。
续跑验证：buffer 48709→30000（trimmed 18709）、lr=0.0005 生效；稳态 iter_s 45-52s、
sims_per_s 1392-1691、每迭代新增约 600 样本（旧 293）；自对弈不再完全被训练掩盖（wait 22-27s），
属 sims 翻倍的预期代价。观察点：iter200/225 评估看 vloss 是否下探、JP 执子是否破 0。

## 三处训练细节修正（用户逐行审计后要求，已落地）
1. --train-sims 语义错位修正（rl/az_train.py）：原实现把 --train-sims 传给评估、
   自博弈只用 --sims。现 --sims 默认128（自博弈/训练数据预算），--train-sims 降为
   兼容别名（显式给出覆盖 --sims），新增 --eval-sims 默认128 统一评估。
   未采用 Playout Cap（用户给的二选一，选直接提预算；并行下吞吐可承受）。
2. board[29] 由"相邻敌军"（与一层 HexConv 冗余）改为敌方下回合威胁图：
   未激活且无畏战锁定的敌军，普通半径2（移动1+攻击1）、晴天骑兵半径3（奔袭2+攻击1，
   雨天退回2）；保守上界不模拟路径阻挡。预计算 _THREAT_R2/_THREAT_R3
   （H.cells_within）。验证：独立复算逐格一致、邻1全覆盖、维度1712不变。
3. g[10] 改 (index+1)/_N_UNITS，空队列=0 不再与0号单位李如松混淆。
pass 语义核实（core/bjg_core/state.py:396-408,608-610 + docs/规则规格.md:116,168）：
   单方 pass 锁定本回合（_begin_turn 清空 passed），双方皆 pass/无可动才结束阶段——
   与规格"双方连续放弃则阶段结束"一致；规格116行另有"全部激活也结束"分支。
   项目内无原版规则书 PDF，"第9页原文"无法逐字核对，以规则规格为唯一依据（既有约束）。
续训处理：特征语义变化 → --buffer 0 清空旧样本池（30000条旧语义样本全弃），
   权重保留（平面数/维度不变），新特征样本重新积累；lr 5e-4 不变。
进程：proc_154（caffeinate，resume iter190，--sims 128 --eval-sims 128 --buffer 30000
--reset-buffer）。插曲：首次用 --buffer 0 清池把容量也设成0，add_game 弹空队列崩溃
（proc_151 exit1）→ 新增 --reset-buffer 开关与容量解耦后重启正常。
重启后 iter192-193：iter_s ~30s、sims_per_s 2179-2349、新语义样本 ~590/迭代入池。
切换前 iter175 评估（20局制首轮）：vs_random 17:3。

## TensorBoard 停更修复（用户报告 6016 不动）
根因：az_dashboard.py convert() 用 buffer 差分当迭代决策数；--reset-buffer 清空+30000
上限裁剪后差分为负 → game_length.avg 负 → 直方图负索引越界 IndexError → 刷新循环
(proc_108) 每分钟崩一次，14:44 起停写。TB 服务(proc_84)本身正常。
修复：decisions=max(0,差分)（裁剪迭代吞吐如实记0不造数）；直方图索引 clamp 边界。
验证：刷新循环恢复 +90 iters（至 iter202），事件文件 15:38 恢复写入，网页30s自动重载。

## 约束
- pip 用 `-i https://mirrors.aliyun.com/pypi/simple/`；python=.venv/bin/python。
- 规则唯一依据 docs/规则规格.md；bombard 固定 False。
- 引擎改动后必须 pytest core/tests（28项）+ 随机对局冒烟。
- 不动 godot/；无 git。
- 旧编码 198 维 ckpt 不复用（新观测 1712 维）。
- N_ACTIONS=40392 来自 rl/bjg_env.py ACTIONS/ACTION_INDEX/action_id。