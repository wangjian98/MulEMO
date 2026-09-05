"""
FlowMamba-O: 单模态锚定整流流 + Mamba时序融合 + 序数校准 的多模态情绪识别模型

实现要点（基于 CH-SIMS v2 + mulEMO 现有数据）:
1. 单模态编码: text (BERT 768) + audio (25, 已池化) + video (177, 已池化)
2. 单模态锚定整流流: 选 text 为锚定，audio/video 学习"→text"的残差流 (流步长 N=20)
3. 时序融合: 优先用 Mamba (mamba_ssm)，失败 fallback 到 GRU
4. 序数校准: 5 级分类 (-2/-1/0/+1/+2) + 回归一致性

MulEMO Project Contributors (anonymous), based on ch-sims-v2 official architecture + FlowMamba-O design v1.0
"""

from __future__ import print_function
import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import math

from models.subNets.BertTextEncoder import BertTextEncoder


# === Mamba fallback 检测 ===
# 优先级: mamba_ssm (CUDA 编译版, 快) > mamba_pure_pytorch (纯 PyTorch, 慢但无编译) > LSTM
try:
    from mamba_ssm import Mamba
    _HAS_MAMBA = True
    _MAMBA_BACKEND = "mamba_ssm"
except ImportError:
    import sys as _sys, os as _os
    _ref_dir = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "_mamba_ref")
    if _ref_dir not in _sys.path:
        _sys.path.insert(0, _ref_dir)
    try:
        from mamba_pure_pytorch import Mamba
        _HAS_MAMBA = True
        _MAMBA_BACKEND = "pure_pytorch"
    except ImportError:
        _HAS_MAMBA = False
        _MAMBA_BACKEND = None


__all__ = ['FlowMambaO']


class MambaEncoder(nn.Module):
    """方式 A: 用 Mamba 处理 raw sequence (替代 SubNet 处理池化单向量)
    输入 (B, in_size) 或 (B, T, in_size), 输出 (B, hidden)
    - pooled (B, in_size): 内部 unsqueeze (B, 1, in_size) → Mamba → mean pool → (B, hidden)
    - raw (B, T, in_size): Mamba 处理时序 → mean pool → (B, hidden)
    """
    def __init__(self, in_size, hidden_size, mamba_layers=2, mamba_d_state=64, dropout=0.1):
        super().__init__()
        self.in_size = in_size
        self.hidden_size = hidden_size
        # 引入 Mamba (CUDA 失败时 fallback 到 pure_pytorch)
        try:
            from mamba_ssm import Mamba as _Mamba
            self.mamba_cls = 'mamba_ssm'
        except ImportError:
            import os as _os
            _ref_dir = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '_mamba_ref')
            if _ref_dir not in sys.path:
                sys.path.insert(0, _ref_dir)
            from mamba_pure_pytorch import Mamba as _Mamba
            self.mamba_cls = 'mamba_pure_pytorch'
        self._Mamba = _Mamba

        self.norm = nn.LayerNorm(in_size)
        self.dropout = nn.Dropout(p=dropout)
        self.linear_in = nn.Linear(in_size, hidden_size)
        # 双向 Mamba: 2 个方向各一个, 拼接 (MambaFusion 也用同样模式)
        self.fwd_mamba = self._Mamba(d_model=hidden_size, d_state=mamba_d_state, n_layers=mamba_layers)
        self.bwd_mamba = self._Mamba(d_model=hidden_size, d_state=mamba_d_state, n_layers=mamba_layers)
        self.linear_out = nn.Linear(hidden_size * 2, hidden_size)
        self.layer_norm_out = nn.LayerNorm(hidden_size)

    def forward(self, x):
        """
        x: (B, in_size) 或 (B, T, in_size)
        Returns: (B, hidden_size)
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, 1, in_size)
        # norm + linear_in
        h = self.norm(x)
        h = self.dropout(h)
        h = F.relu(self.linear_in(h))  # (B, T, hidden)
        # 双向 Mamba
        fwd_out = self.fwd_mamba(h)  # (B, T, hidden)
        bwd_x = torch.flip(h, dims=[1])
        bwd_out = torch.flip(self.bwd_mamba(bwd_x), dims=[1])  # (B, T, hidden)
        merged = torch.cat([fwd_out, bwd_out], dim=-1)  # (B, T, hidden*2)
        h = F.relu(self.linear_out(merged))  # (B, T, hidden)
        h = self.layer_norm_out(h)
        # mean pool (T 可能 1 或更大)
        out = h.mean(dim=1)  # (B, hidden)
        return out


class SubNet(nn.Module):
    """通用 SubNet: 支持 (B, in_size) 或 (B, T, in_size) 输入
    - 原 V1 用 BatchNorm1d (仅支持 B, in_size)
    - 方式 A 改用 LayerNorm (per-feature, 支持任意 T 维度)"""
    def __init__(self, in_size, hidden_size, dropout):
        super(SubNet, self).__init__()
        self.norm = nn.LayerNorm(in_size)  # 方式 A 改动: BatchNorm1d → LayerNorm
        self.drop = nn.Dropout(p=dropout)
        self.linear_1 = nn.Linear(in_size, hidden_size)
        self.linear_2 = nn.Linear(hidden_size, hidden_size)
        self.linear_3 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        # x: (B, in_size) 或 (B, T, in_size)
        normed = self.norm(x)
        dropped = self.drop(normed)
        y_1 = F.relu(self.linear_1(dropped))
        y_2 = F.relu(self.linear_2(y_1))
        y_3 = F.relu(self.linear_3(y_2))
        return y_3  # 保持原始 shape: (B, hidden) 或 (B, T, hidden)


from models.multiTask.UniAnchorRectifiedFlow import UniAnchorRectifiedFlow

class MambaFusion(nn.Module):
    """
    Mamba 时序融合模块 (with GRU/LSTM fallback)

    优先用 mamba_ssm.Mamba，失败 fallback 到 nn.GRU（保证代码可跑）
    """
    def __init__(self, in_dim, out_dim, n_layers=2, d_state=64, dropout=0.1, bidirectional=True):
        super(MambaFusion, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.bidirectional = bidirectional

        if _HAS_MAMBA:
            print(f"[FlowMambaO] 使用 Mamba (backend={_MAMBA_BACKEND})")
            # 单向 Mamba + 双向时，用 2 个方向
            self.fwd_mamba = Mamba(d_model=in_dim, d_state=d_state, n_layers=n_layers)
            if bidirectional:
                self.bwd_mamba = Mamba(d_model=in_dim, d_state=d_state, n_layers=n_layers)
                self.proj = nn.Linear(in_dim * 2, out_dim)
            else:
                self.bwd_mamba = None
                self.proj = nn.Linear(in_dim, out_dim)
            self.backbone_type = 'mamba'
        else:
            print(f"[FlowMambaO] mamba_ssm 不可用, fallback 到 BiLSTM (n_layers={n_layers})")
            self.lstm = nn.LSTM(
                in_dim, in_dim // 2 if bidirectional else in_dim,
                num_layers=n_layers, batch_first=True,
                bidirectional=bidirectional, dropout=dropout if n_layers > 1 else 0
            )
            self.proj = nn.Linear(in_dim, out_dim)
            self.backbone_type = 'lstm'

        self.layer_norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: (B, in_dim) 单向量 (mulEMO 池化数据), 或者 (B, T, in_dim) 序列
        Returns:
            out: (B, out_dim)
        """
        # mulEMO 池化数据是 (B, in_dim)，需要 unsqueeze 加时间维度
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, 1, in_dim)
            single_step = True
        else:
            single_step = False

        if self.backbone_type == 'mamba':
            fwd_out = self.fwd_mamba(x)
            if self.bidirectional:
                # 反向序列
                bwd_x = torch.flip(x, dims=[1])
                bwd_out = torch.flip(self.bwd_mamba(bwd_x), dims=[1])
                merged = torch.cat([fwd_out, bwd_out], dim=-1)
            else:
                merged = fwd_out
            # 取最后一时间步
            if single_step:
                out = merged.squeeze(1)
            else:
                out = merged[:, -1, :]
        else:  # LSTM
            lstm_out, (h_n, _) = self.lstm(x)
            # 取最后一时间步
            if single_step:
                out = lstm_out.squeeze(1)
            else:
                if self.bidirectional:
                    out = torch.cat([h_n[-2], h_n[-1]], dim=-1)
                else:
                    out = h_n[-1]

        out = self.proj(out)
        out = self.layer_norm(out)
        out = self.dropout(out)
        return out


class OrdinalCalibration(nn.Module):
    """
    序数校准模块 (Ordinal Calibration)

    设计理念:
      - 输出 5 级序数分类 (logits): 对应情感 -2/-1/0/+1/+2
      - 同时输出回归值 (scaled to [-2, 2])
      - 训练信号: CE(分类) + L1(回归) + 序数一致性约束

    实现:
      - 主干: 2 层 MLP (out_dim → hidden → 5)
      - 序数约束: 预测类别的索引应该与回归值单调一致
    """
    def __init__(self, in_dim, hidden_dim=256, num_classes=5, dropout=0.3):
        super(OrdinalCalibration, self).__init__()
        self.num_classes = num_classes

        # 5 分类头
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

        # 回归头 (直接回归连续值)
        self.regressor = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # 序数一致性: 把 5 个 logits 转换为期望回归值
        # E[y] = Σ p_i * (i - 2)  其中 i ∈ {0,1,2,3,4}, 映射到 {-2,-1,0,+1,+2}
        self.register_buffer('class_to_reg', torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]))

    def forward(self, x):
        """
        Args:
            x: (B, in_dim)
        Returns:
            logits: (B, num_classes)
            reg_pred: (B, 1) 回归预测值 ∈ [-2, 2]
            ordinal_reg: (B, 1) 由 logits 派生的回归值（用于一致性约束）
        """
        logits = self.classifier(x)  # (B, 5)
        reg_pred = torch.tanh(self.regressor(x)) * 2.0  # (B, 1), scale to [-2, 2]

        # 序数派生: E[y] = Σ softmax(logits)_i * (i-2)
        probs = F.softmax(logits, dim=-1)  # (B, 5)
        ordinal_reg = (probs * self.class_to_reg).sum(dim=-1, keepdim=True)  # (B, 1)

        return logits, reg_pred, ordinal_reg



def info_nce_loss(z_a, z_b, proj_a=None, proj_b=None, temperature=0.1):
    """对称 InfoNCE 损失 (SimCLR-style)
    Args:
        z_a: (B, D_a) anchor features
        z_b: (B, D_b) positive features
        proj_a: optional nn.Linear(D_a → D_target)
        proj_b: optional nn.Linear(D_b → D_target)
        temperature: softmax 温度
    Returns:
        scalar loss
    """
    if proj_a is not None:
        z_a = proj_a(z_a)
    if proj_b is not None:
        z_b = proj_b(z_b)
    z_a = F.normalize(z_a, dim=-1)
    z_b = F.normalize(z_b, dim=-1)
    B = z_a.size(0)
    sim = torch.matmul(z_a, z_b.T) / temperature  # (B, B)
    labels = torch.arange(B, device=z_a.device)
    loss_a2b = F.cross_entropy(sim, labels)
    loss_b2a = F.cross_entropy(sim.T, labels)
    return (loss_a2b + loss_b2a) / 2.0


class FlowMambaO(nn.Module):
    """
    FlowMamba-O 主模型

    架构:
      1. 单模态编码 (text: BERT, audio/video: SubNet)
      2. 单模态锚定整流流 (text 锚定, audio/video → text)
      3. Mamba 时序融合 (BiLSTM fallback)
      4. 序数校准 (5 分类 + 回归 + 一致性)
    """
    def __init__(self, args):
        super(FlowMambaO, self).__init__()
        self.args = args  # InfoNCE 早退条件需要

        # ====== 输入维度 ======
        # text=768, audio=25, video=177 (来自 mulEMO 数据)
        self.text_in, self.audio_in, self.video_in = args.feature_dims
        # 隐藏维度 (来自 config)
        self.text_hidden, self.audio_hidden, self.video_hidden = args.hidden_dims

        # ====== 1. 单模态编码器 ======
        self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_bert_finetune)
        # === InfoNCE 投影层 (text→audio/video 共同 dim) ===
        # 文本 text_hidden → audio/video hidden dim (典型 32)
        av_dim = max(args.hidden_dims[1], args.hidden_dims[2])
        self.align_proj_av = nn.Linear(self.text_hidden, av_dim)
        self.audio_prob, self.video_prob, self.text_prob = args.dropouts
        # 方式 A: 默认用 MambaEncoder 处理 raw/pooled 序列
        # (即使 use_raw_sequence=False, MambaEncoder 也能处理 pooled (B, in_size) 因为内部 unsqueeze)
        self.audio_model = MambaEncoder(self.audio_in, self.audio_hidden,
                                         mamba_layers=getattr(args, 'mamba_layers', 2),
                                         mamba_d_state=getattr(args, 'mamba_d_state', 64),
                                         dropout=self.audio_prob)
        self.video_model = MambaEncoder(self.video_in, self.video_hidden,
                                         mamba_layers=getattr(args, 'mamba_layers', 2),
                                         mamba_d_state=getattr(args, 'mamba_d_state', 64),
                                         dropout=self.video_prob)
        # text 投影
        self.tliner = nn.Linear(self.text_in, self.text_hidden)
        self.text_dropout = nn.Dropout(p=self.text_prob)

        # ====== 2. 单模态锚定整流流 ======
        # 选 text 为锚定
        flow_hidden = getattr(args, 'flow_hidden', 512)
        flow_n_steps = getattr(args, 'flow_n_steps', 20)
        flow_dropout = getattr(args, 'flow_dropout', 0.1)

        self.audio_flow = UniAnchorRectifiedFlow(
            anchor_dim=self.text_hidden, other_dim=self.audio_hidden,
            hidden_dim=flow_hidden, n_steps=flow_n_steps, dropout=flow_dropout
        )
        self.video_flow = UniAnchorRectifiedFlow(
            anchor_dim=self.text_hidden, other_dim=self.video_hidden,
            hidden_dim=flow_hidden, n_steps=flow_n_steps, dropout=flow_dropout
        )

        # ====== 3. Mamba 时序融合 ======
        fusion_in_dim = self.text_hidden + self.audio_hidden + self.video_hidden
        fusion_out_dim = getattr(args, 'fusion_dim', 512)
        mamba_layers = getattr(args, 'mamba_layers', 2)
        mamba_d_state = getattr(args, 'mamba_d_state', 64)
        fusion_dropout = getattr(args, 'fusion_dropout', 0.3)
        self.fusion = MambaFusion(
            in_dim=fusion_in_dim, out_dim=fusion_out_dim,
            n_layers=mamba_layers, d_state=mamba_d_state,
            dropout=fusion_dropout, bidirectional=True
        )

        # ====== 4. 序数校准 ======
        ordinal_hidden = getattr(args, 'ordinal_hidden', 256)
        ordinal_dropout = getattr(args, 'ordinal_dropout', 0.3)
        num_classes = 5  # 序数分类：-2, -1, 0, +1, +2
        self.ordinal = OrdinalCalibration(
            in_dim=fusion_out_dim, hidden_dim=ordinal_hidden,
            num_classes=num_classes, dropout=ordinal_dropout
        )

        # ====== 损失权重（来自 config）======
        self.weight_ce = getattr(args, 'weight_ce', 1.0)
        self.weight_reg = getattr(args, 'weight_reg', 1.0)
        self.weight_ord = getattr(args, 'weight_ord', 0.5)
        self.weight_flow = getattr(args, 'weight_flow', 0.1)

        # 记录 backbone 类型（用于日志）
        self.flow_n_steps = flow_n_steps
        self.fusion_type = self.fusion.backbone_type

    def forward(self, text_x, audio_x, video_x):
        """
        Args:
            text_x: (B, 3, seq_len) 三通道 [input_ids, input_mask, segment_ids]
            audio_x: (B, 25) 池化音频特征
            video_x: (B, 177) 池化视频特征
        Returns:
            dict: 与 V1 兼容的输出格式
        """
        # ====== 1. 单模态编码 ======
        # text: BertTextEncoder 内部拆分三通道 → CLS token 投影
        text_emb = self.text_model(text_x)[:, 0, :]  # (B, 768)
        text_h = self.tliner(self.text_dropout(text_emb))  # (B, text_hidden)

        # audio/video: SubNet
        # 方式 A: use_raw_sequence 时 audio_x/video_x 是 (B, T, in_size)
        #        SubNet 输出 (B, T, hidden), mean pool → (B, hidden)
        # 默认: 池化数据 (B, in_size), SubNet 输出 (B, hidden)
        use_raw = getattr(self.args, 'use_raw_sequence', False)
        if use_raw and audio_x.dim() == 3 and video_x.dim() == 3:
            # raw sequence 路径 (T_a, T_v 可能不同)
            # 注意: MambaEncoder 内部已经 mean pool 输出 (B, hidden), 不要在外面再 mean
            audio_h = self.audio_model(audio_x)  # (B, audio_hidden)
            video_h = self.video_model(video_x)  # (B, video_hidden)
        else:
            audio_h = self.audio_model(audio_x.squeeze(1) if audio_x.dim() > 2 else audio_x)  # (B, audio_hidden)
            video_h = self.video_model(video_x.squeeze(1) if video_x.dim() > 2 else video_x)  # (B, video_hidden)

        # ====== 2. 单模态锚定整流流 ======
        audio_corrected, flow_loss_audio = self.audio_flow(text_h, audio_h)
        video_corrected, flow_loss_video = self.video_flow(text_h, video_h)
        flow_loss = (flow_loss_audio + flow_loss_video) / 2.0

        # === InfoNCE 自监督对比损失 (锚定 text vs 修正后 audio/video) ===
        _w_info_nce = getattr(self.args, 'weight_info_nce', 0.0)
        if not isinstance(_w_info_nce, (int, float)):
            _w_info_nce = 0.0
        if _w_info_nce > 0:
            # 文本投影到 audio/video dim
            text_av = self.align_proj_av(text_h)  # (B, av_dim)
            _temp_nce = getattr(self.args, 'temperature_info_nce', 0.1)
            info_nce_audio = info_nce_loss(text_av, audio_corrected, temperature=_temp_nce)
            info_nce_video = info_nce_loss(text_av, video_corrected, temperature=_temp_nce)
            info_nce_total = (info_nce_audio + info_nce_video) / 2.0
        else:
            info_nce_total = torch.tensor(0.0, device=text_h.device)

        # ====== 3. Mamba 时序融合 ======
        # 拼接三模态 (修正后)
        fusion_input = torch.cat([text_h, audio_corrected, video_corrected], dim=-1)  # (B, fusion_in_dim)
        fusion_feat = self.fusion(fusion_input)  # (B, fusion_out_dim)

        # ====== 4. 序数校准 ======
        logits, reg_pred, ordinal_reg = self.ordinal(fusion_feat)

        # ====== 5. 输出 (与 V1 兼容) ======
        # 把回归值 clip 到 [-2, 2]
        reg_clipped = torch.clamp(reg_pred, min=-2.0, max=2.0)

        # 5 分类 logits → 1 维回归值 (用于兼容原 V1 接口: outputs['M'] = [-1, 1])
        # CH-SIMS v2 用 [-1, 1] 标注，回归预测缩放到 [-1, 1]
        m_output = reg_clipped / 2.0  # [-1, 1]
        # 单模态输出 (用于辅助任务; 沿用 V1 风格)
        # 简化: 用融合特征做单模态分类
        single_modality_pred = reg_clipped / 2.0  # (B, 1)

        return {
            'Feature_t': text_h,
            'Feature_a': audio_h,
            'Feature_v': video_h,
            'Feature_f': fusion_feat,
            'M': m_output,  # 主输出 (回归, [-1, 1])
            'T': single_modality_pred,
            'A': single_modality_pred,
            'V': single_modality_pred,
            # === FlowMamba-O 专属输出 ===
            'logits': logits,  # (B, 5) 序数 logits
            'reg_pred': reg_pred,  # (B, 1)
            'ordinal_reg': ordinal_reg,  # (B, 1)
            'flow_loss': flow_loss,  # scalar
            'info_nce_loss': info_nce_total,  # InfoNCE 自监督对比损失
        }


def count_parameters(model):
    """统计可训练参数"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)