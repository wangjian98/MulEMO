"""
UniAnchorRectifiedFlow 修复版

设计:
  - 把 z_anchor 投影到 z_other 维度
  - 学习 z_other -> projected(z_anchor) 的残差流
  - 解决了 dim 不匹配的问题
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UniAnchorRectifiedFlow(nn.Module):
    def __init__(self, anchor_dim, other_dim, hidden_dim=512, n_steps=20, dropout=0.1):
        super(UniAnchorRectifiedFlow, self).__init__()
        self.anchor_dim = anchor_dim
        self.other_dim = other_dim
        self.hidden_dim = hidden_dim
        self.n_steps = n_steps

        # 把 anchor 投影到 other_dim
        self.anchor_proj = nn.Sequential(
            nn.Linear(anchor_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, other_dim),
        )

        # 流场网络: 输入 (proj_anchor + z_other + t) -> 输出 (z_other 的修正量)
        self.flow_net = nn.Sequential(
            nn.Linear(other_dim + other_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, other_dim),
        )

        # 初始化流场为零 (让初始预测接近恒等映射)
        nn.init.zeros_(self.flow_net[-1].weight)
        nn.init.zeros_(self.flow_net[-1].bias)

    def forward(self, z_anchor, z_other):
        """
        Args:
            z_anchor: (B, anchor_dim) 锚定模态特征
            z_other: (B, other_dim) 其他模态特征
        Returns:
            z_other_corrected: (B, other_dim) 整流后的特征
            flow_loss: 标量 (整流流的 self-consistency loss)
        """
        B = z_anchor.size(0)

        # 投影锚定到 z_other 维度
        z_anchor_proj = self.anchor_proj(z_anchor)  # (B, other_dim)
        # 残差 (目标流场): proj_anchor - z_other
        residual = z_anchor_proj - z_other  # (B, other_dim)

        # === 1. Euler 积分 (N 步) ===
        z = z_other
        dt = 1.0 / self.n_steps
        for i in range(self.n_steps):
            t = torch.full((B, 1), i * dt, device=z.device, dtype=z.dtype)
            # 流场输入: proj_anchor + z + t
            inp = torch.cat([z_anchor_proj, z, t], dim=-1)
            v = self.flow_net(inp)  # (B, other_dim)
            z = z + v * dt

        z_other_corrected = z

        # === 2. Self-consistency loss ===
        # 随机采样 t，对应真值流场应为 (proj_anchor - z_other) 沿线性插值
        with torch.no_grad():
            t_sample = torch.rand(B, 1, device=z_anchor.device)
            # z 在 t 时刻的"理想位置" = z_other + t * (proj_anchor - z_other)
            z_t = z_other + t_sample * residual
            v_true = residual  # 真值流场 (恒定)

        # 训练流场
        inp_pred = torch.cat([z_anchor_proj, z_t, t_sample], dim=-1)
        v_pred = self.flow_net(inp_pred)
        flow_loss = F.mse_loss(v_pred, v_true.detach())

        return z_other_corrected, flow_loss