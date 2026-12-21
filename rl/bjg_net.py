"""碧蹄馆 AlphaZero 式网络：Hex-Conv 残差塔 + FiLM + 低秩策略头 + 价值头。

架构（与 bjg_spiel.BjgObserver 的观测布局严格对应）
- 空间分支：board [30,6,9] → HexConv(30→64) → 4 个 Hex 残差块(64ch)，
  每块由全局向量生成的 FiLM(γ,β) 调制 → 全局平均池化(64)。
  HexConv 按 even-r 真实 6 邻域聚合：7 个方向（含自身）各一个 1×1 权重，
  用预计算 gather 索引把邻格特征搬到本格再线性组合，奇偶行各自正确。
- 全局分支：global [92] → MLP(92→128→128)。
- 融合：concat(64+128=192) → 2 个残差 MLP 块(192, LayerNorm)。
- 策略头（单输出）：192→64→N_ACTIONS(40392)，非法动作 logits 置 -inf。
- 价值头：192→64→1→tanh，输出当前视角胜率；零和 → [v, -v]。

禁止镜像/翻转增广（地形非对称、撤退方向锁死）；视角旋转已在观测层完成。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from bjg_core import hex as H, data as D  # noqa: E402
from rl.bjg_env import N_ACTIONS  # noqa: E402
from rl.bjg_spiel import (N_PLANES, N_GLOBAL, BOARD_SHAPE,  # noqa: E402
                          OBS_SHAPE, _ROWS, _COLS)

N_BOARD = N_PLANES * _ROWS * _COLS


def _hex_gather_index() -> torch.Tensor:
    """[7, 54] 的展平索引：方向 d 的邻格（越界指向自身）。
    方向顺序与 hex.neighbors_with_dirs 一致（W,E,NW,NE,SW,SE），第 7 个为自身。"""
    idx = torch.zeros(7, _ROWS * _COLS, dtype=torch.long)
    for r in range(_ROWS):
        for c in range(_COLS):
            flat = r * _COLS + c
            idx[6, flat] = flat
            for d, nb in H.neighbors_with_dirs((r, c), _ROWS, _COLS):
                idx[d, flat] = nb[0] * _COLS + nb[1]
            # 缺失方向保持 0 会被误用，统一指向自身
    for r in range(_ROWS):
        for c in range(_COLS):
            flat = r * _COLS + c
            have = {d for d, _ in H.neighbors_with_dirs((r, c), _ROWS, _COLS)}
            for d in range(6):
                if d not in have:
                    idx[d, flat] = flat
    return idx


class HexConv(nn.Module):
    """方向敏感六角卷积：out = W_self·x + Σ_d W_d·x(neighbor_d)。"""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.linears = nn.ModuleList([nn.Linear(cin, cout, bias=False)
                                      for _ in range(7)])
        self.bias = nn.Parameter(torch.zeros(cout))

    def forward(self, x, gather):
        # x: [B, C, 48]; gather: [7, 48]
        # 7 方向合并为单次原生 F.linear GEMM（linears 保留以 100% 兼容已有检查点键名）
        B, C, N = x.shape
        xg = x.transpose(1, 2)[:, gather, :].permute(0, 2, 1, 3).reshape(B, N, 7 * C)
        W = torch.cat([l.weight for l in self.linears], dim=1)
        return F.linear(xg, W, self.bias).transpose(1, 2)


class HexResBlock(nn.Module):
    def __init__(self, ch: int, gdim: int):
        super().__init__()
        self.c1 = HexConv(ch, ch)
        self.c2 = HexConv(ch, ch)
        self.n1 = nn.GroupNorm(8, ch)
        self.n2 = nn.GroupNorm(8, ch)
        self.film = nn.Linear(gdim, 2 * ch)

    def forward(self, x, g, gather):
        gamma, beta = self.film(g).chunk(2, dim=-1)
        h = F.relu(self.n1(self.c1(x, gather)))
        h = self.n2(self.c2(h, gather))
        h = h * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        return F.relu(x + h)


class ResMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.l1 = nn.Linear(dim, dim)
        self.l2 = nn.Linear(dim, dim)
        self.n = nn.LayerNorm(dim)

    def forward(self, x):
        h = F.relu(self.l1(x))
        return F.relu(x + self.n(self.l2(h)))


class BjgNet(nn.Module):
    def __init__(self, ch: int = 64, n_blocks: int = 4, gdim: int = 128,
                 policy_rank: int = 128):
        super().__init__()
        self.register_buffer("gather", _hex_gather_index())
        self.n_cells = _ROWS * _COLS
        self.stem = HexConv(N_PLANES, ch)
        self.stem_norm = nn.GroupNorm(8, ch)
        self.g_mlp = nn.Sequential(
            nn.Linear(N_GLOBAL, gdim), nn.ReLU(),
            nn.Linear(gdim, gdim), nn.ReLU())
        self.blocks = nn.ModuleList([HexResBlock(ch, gdim)
                                     for _ in range(n_blocks)])
        # 空间保留输出头：用 1x1 卷积降通道后展平全部 48 格，不再用全局平均池化抹平坐标
        self.p_conv = nn.Conv1d(ch, 16, kernel_size=1)
        self.p_norm = nn.GroupNorm(4, 16)
        self.policy = nn.Sequential(
            nn.Linear(16 * self.n_cells + gdim, policy_rank),
            nn.LayerNorm(policy_rank),
            nn.ReLU(),
            nn.Linear(policy_rank, N_ACTIONS))
        self.v_conv = nn.Conv1d(ch, 8, kernel_size=1)
        self.v_norm = nn.GroupNorm(4, 8)
        self.value = nn.Sequential(
            nn.Linear(8 * self.n_cells + gdim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh())

    def forward(self, board: torch.Tensor, glob: torch.Tensor):
        """board [B,33,6,8], glob [B,94] → (logits [B,N_ACTIONS], value [B])。"""
        B = board.shape[0]
        x = board.reshape(B, N_PLANES, -1)
        g = self.g_mlp(glob)
        x = F.relu(self.stem_norm(self.stem(x, self.gather)))
        for blk in self.blocks:
            x = blk(x, g, self.gather)
        p_feat = F.relu(self.p_norm(self.p_conv(x))).reshape(B, -1)
        v_feat = F.relu(self.v_norm(self.v_conv(x))).reshape(B, -1)
        logits = self.policy(torch.cat([p_feat, g], dim=-1))
        value = self.value(torch.cat([v_feat, g], dim=-1)).squeeze(-1)
        return logits, value

    def forward_embed(self, board: torch.Tensor, glob: torch.Tensor):
        """推理专用快速前向：跳过 [B,128]->[B,20879] 稠密投影，只返回 (p_embed [B,128], value [B])。"""
        B = board.shape[0]
        x = board.reshape(B, N_PLANES, -1)
        g = self.g_mlp(glob)
        x = F.relu(self.stem_norm(self.stem(x, self.gather)))
        for blk in self.blocks:
            x = blk(x, g, self.gather)
        p_feat = F.relu(self.p_norm(self.p_conv(x))).reshape(B, -1)
        v_feat = F.relu(self.v_norm(self.v_conv(x))).reshape(B, -1)
        p_emb = self.policy[2](self.policy[1](self.policy[0](torch.cat([p_feat, g], dim=-1))))
        value = self.value(torch.cat([v_feat, g], dim=-1)).squeeze(-1)
        return p_emb, value

    @torch.inference_mode()
    def infer(self, obs: np.ndarray, legal_ids: list[int]):
        """单状态推理：obs 为扁平观测向量；返回 (合法动作概率 dict, 视角价值)。"""
        t = torch.from_numpy(np.asarray(obs, np.float32)).unsqueeze(0)
        board = t[:, :N_BOARD].reshape(1, *BOARD_SHAPE)
        glob = t[:, N_BOARD:]
        logits, v = self.forward(board, glob)
        ids = torch.tensor(legal_ids, dtype=torch.long)
        probs = F.softmax(logits[0, ids], dim=0).numpy()
        return {int(a): float(p) for a, p in zip(legal_ids, probs)}, float(v[0])


def split_obs(obs_flat: np.ndarray):
    """扁平观测 → (board[30,6,9], global[92])，训练批量用。"""
    obs_flat = np.asarray(obs_flat, np.float32)
    return (obs_flat[:N_BOARD].reshape(BOARD_SHAPE), obs_flat[N_BOARD:])


def obs_batch_to_tensors(obs_list: list[np.ndarray]):
    arr = np.stack([np.asarray(o, np.float32) for o in obs_list])
    board = torch.from_numpy(arr[:, :N_BOARD].reshape(-1, *BOARD_SHAPE))
    glob = torch.from_numpy(arr[:, N_BOARD:])
    return board, glob


def count_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())