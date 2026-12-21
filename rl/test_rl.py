"""RL 管道单元测试：动作空间、OpenSpiel 适配、Follow-up 观测、Hex-ResNet 与 Masked 交叉熵。

运行：PYTHONPATH= .venv/bin/python -m pytest rl/test_rl.py -v
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

from bjg_core import Game, Action, data as D
from bjg_core.state import (
    JP, MING, FORMED, DISRUPTED, ONBOARD, PH_ACT, PH_ADVANCE, PH_COMBAT, RAIN
)
from rl.bjg_env import ACTIONS, N_ACTIONS, action_id
from rl.bjg_spiel import load_game, N_PLANES, N_GLOBAL, BOARD_SHAPE, OBS_SHAPE
from rl.bjg_net import BjgNet, count_params, split_obs
from rl.az_train import ReplayBuffer, train_steps


def test_action_space_pruned_and_complete():
    # 裁剪步兵 2 格 move_attack 后，动作数从旧版 40392 骤降近半（20880）
    assert N_ACTIONS < 22000, f"unexpected N_ACTIONS={N_ACTIONS}"
    for a in ACTIONS:
        if a.kind == "move_attack" and len(a.path) == 2:
            assert D.UNITS[a.unit]["cavalry"] is True
    # 50 局随机对局中，引擎产生的所有合法动作都必须命中 action_id
    for seed in range(50):
        g = Game(seed, opts={"bombard": seed % 2 == 0})
        rng = random.Random(seed + 100)
        while g.state.phase != "gameover":
            legal = g.legal_actions()
            for a in legal:
                aid = action_id(a)
                assert 0 <= aid < N_ACTIONS
            g.step(rng.choice(legal))


def test_followup_combat_and_advance_in_observation():
    game = load_game()
    # 构造两个棋盘布局相同但 combat 守方不同的状态，验证 obs 必须不同且 board[30] 精确标注守方格
    st1 = game.new_initial_state()
    gm1 = st1.engine
    gm1.state.phase = PH_COMBAT
    gm1.state.side_to_move = JP
    u_tk = gm1.state.units["takakage"]
    u_aw = gm1.state.units["awaya"]
    u_tk.status, u_tk.entered = ONBOARD, True
    u_aw.status, u_aw.entered = ONBOARD, True
    gm1._set_cell(u_tk, (2, 4))
    gm1._set_cell(u_aw, (3, 4))
    gm1.state.combat = {"attacker": "zhadashou", "defender": "takakage",
                        "win": True, "contributors": [], "defender_cell": (2, 4)}

    st2 = st1.clone()
    st2.engine.state.combat = {"attacker": "zhadashou", "defender": "awaya",
                               "win": True, "contributors": [], "defender_cell": (3, 4)}

    obs1 = np.asarray(st1.observation_tensor(0), np.float32)
    obs2 = np.asarray(st2.observation_tensor(0), np.float32)
    assert obs1.shape == OBS_SHAPE
    assert obs1.tobytes() != obs2.tobytes()
    b1, _ = split_obs(obs1)
    b2, _ = split_obs(obs2)
    assert b1[30, 2, 4] == 1.0 and b1[30, 3, 4] == 0.0
    assert b2[30, 3, 4] == 1.0 and b2[30, 2, 4] == 0.0

    # 验证 PH_ADVANCE 时 board[31] 标出进占单位格，board[32] 标出目标格
    st3 = st1.clone()
    gm3 = st3.engine
    gm3.state.phase = PH_ADVANCE
    gm3.state.side_to_move = MING
    gm3.state.advance_queue = ["zhadashou"]
    gm3.state.advance_cell = (2, 3)
    obs3 = np.asarray(st3.observation_tensor(1), np.float32)
    b3, g3 = split_obs(obs3)
    assert b3[31, 2, 2] == 1.0
    assert b3[32, 2, 3] == 1.0
    assert g3[17] == 0.0 and g3[18] == 0.0

    # 验证 passed 标志体现在 global[17..18]
    gm3.state.passed.add(JP)
    obs3_p = np.asarray(st3.observation_tensor(1), np.float32)
    _, g3_p = split_obs(obs3_p)
    assert g3_p[17] == 0.0 and g3_p[18] == 1.0


def test_net_and_masked_cross_entropy():
    net = BjgNet(ch=32, n_blocks=2, gdim=64, policy_rank=64)
    assert count_params(net) > 0
    game = load_game()
    st = game.new_initial_state()
    obs = np.asarray(st.observation_tensor(st.current_player()), np.float32)
    legal = st.legal_actions(st.current_player())
    probs, v = net.infer(obs, legal)
    assert abs(sum(probs.values()) - 1.0) < 1e-5
    assert -1.0 <= v <= 1.0

    # 验证 masked cross-entropy：训练 10 步后 ploss 显著低于 log(len(legal))
    buf = ReplayBuffer(100)
    dist = {a: (1.0 if i == 0 else 0.0) for i, a in enumerate(legal)}
    for _ in range(16):
        buf.add_game([(obs, dist, 0)], 1.0)
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    rng = np.random.RandomState(0)
    losses1 = train_steps(net, opt, buf, rng, n_steps=1, batch=8, device=torch.device("cpu"))
    losses2 = train_steps(net, opt, buf, rng, n_steps=15, batch=8, device=torch.device("cpu"))
    # setup 只有 2 个合法动作：初始 masked ploss 应接近 ln(2)≈0.69，绝不应是 ln(N_ACTIONS)≈9.5！
    assert losses1["ploss"] < 2.0, f"unmasked ploss detected: {losses1['ploss']}"
    assert losses2["ploss"] < 0.05, f"ploss failed to converge: {losses2['ploss']}"


def test_common_unified_utilities(tmp_path):
    from rl.common import (
        REASON_CN, REASON_CN_LONG, atomic_json_save, atomic_torch_save,
        cpu_state_dict, load_bot_factory, pick_device, scan_bot_plugins,
    )
    assert set(REASON_CN.keys()) == set(REASON_CN_LONG.keys())
    dev = pick_device("auto")
    assert dev.type in ("mps", "cpu")
    net = BjgNet(ch=16, n_blocks=1, gdim=32, policy_rank=32).to(dev)
    sd = cpu_state_dict(net)
    assert all(v.device.type == "cpu" for v in sd.values())

    jp = tmp_path / "sub" / "a.json"
    atomic_json_save({"ok": 1}, jp)
    assert jp.exists() and '"ok": 1' in jp.read_text()

    tp = tmp_path / "sub" / "w.pt"
    atomic_torch_save({"net": sd}, tp)
    assert "net" in torch.load(tp, map_location="cpu", weights_only=False)

    plugins = scan_bot_plugins()
    assert len(plugins) >= 1
    fac = load_bot_factory(plugins[0]["path"])
    assert callable(fac)
