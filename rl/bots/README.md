# 碧蹄馆 Elo 联赛外部算法选手插件目录 (`rl/bots/`)

往本目录放入任意非下划线开头的 `.py` 文件，`tools/az_league.py` 会在每组对局间隙自动热加载并拉入实时 Elo 联赛！

## 插件接口契约

每个插件 `.py` 文件只需暴露两个符号：

```python
BOT_NAME = "MyBotName"  # 唯一选手名（勿与 Random / StrongHeuristic / iter_* 重名）
BOT_DESC = "一句话或详细策略概述（会展示在 Elo 直播看板的鼠标悬浮卡与选手详情页；也可直接写在模块顶部 docstring）"

def make_bot(player_id: int, seed: int):
    """返回符合 pyspiel.Bot 接口的实例（player_id: 0=JP, 1=MING）。"""
    ...
```

### `Bot` 实例最小接口
- `player_id() -> int`
- `restart_at(state) -> None`
- `step(state) -> int`：返回全局动作编号 `action_id(action)`（可用 `state.legal_action_objects()` 拿 `bjg_core.Action` 列表、`state.engine` 拿 `bjg_core.Game`、`rl.bjg_env.action_id(a)` 转动作 ID；也可直接用 `state.legal_actions(player_id)` 与 `state.clone()` 做树搜索！）。
- **性能要求**：单步平均决策耗时建议控制在 `<= 150ms`（避免拖慢联赛吞吐），且单线程运行。
