"""
FlowMamba-O 配置 (T4 适配版) — 按 Plan v2 §1.4-1.7

硬件: Tesla T4 15.36 GB
- 物理 batch: 8 (Plan §1.5 T4 限制)
- 梯度累积: 4 (等效 batch = 32)
- AMP FP16: 启用
- Gradient checkpointing: 启用 (Plan §1.4 风险表)
- mamba_ssm: 缺失则 fallback (Plan §九)

实验启动: 修改本文件后运行 python run.py
"""

import os
from dataclasses import dataclass, field
from typing import Tuple, List

# ============== 路径 ==============
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = '/home/ubuntu/mulEMO/data'
PRETRAINED_ROOT = os.path.join(PROJECT_ROOT, 'pretrained_models')
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')
RESULT_DIR = os.path.join(PROJECT_ROOT, 'results')
LOG_DIR = os.path.join(PROJECT_ROOT, 'logs')

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


@dataclass
class DataConfig:
    """数据集配置 — Plan §1.1"""
    # CH-SIMS v2 数据
    pkl_path: str = os.path.join(DATA_ROOT, 'CHSims_unaligned_s.pkl')  # 实际数据文件
    # 原始 pkl 中字段 (来自 data/CHSims_unaligned_s.pkl):
    # - vision: (N, T_v, 177)  ResNet-50 特征
    # - audio:  (N, T_a, 25)   wav2vec 2.0 特征
    # - text:   (N, T_t, 768)  BERT-base-chinese
    # - label:  (N,) float [-1, 1] (CH-SIMS v2 单模态独立标注)
    # - train/valid/test: 标准划分 (1720/442/467)
    
    seq_lens: Tuple[int, int, int] = (50, 925, 232)   # (text_T, audio_T, video_T) Plan §1.7
    feature_dims: Tuple[int, int, int] = (768, 25, 177) # (text, audio, video)
    num_classes: int = 5  # Plan §1.1: 5 级序数标注 -2 ~ +2
    
    # T4 显存节省: 用 pooled 特征 (避免 (B, T, C) BatchNorm 错配)
    use_pooled: bool = True
    
    # 少样本实验比例 — Plan §5.2
    few_shot_ratios: List[float] = field(default_factory=lambda: [1.0, 0.5, 0.2, 0.1, 0.05])


@dataclass
class ModelConfig:
    """模型架构 — Plan §1.6"""
    # 单模态编码器
    text_dim: int = 768       # BERT-base hidden
    audio_dim: int = 25       # wav2vec 2.0 pooled
    video_dim: int = 177      # ResNet-50 pooled
    
    # 锚定维度 (统一到 text_dim)
    anchor_dim: int = 768     # text 为锚定模态
    
    # 整流流 (Rectified Flow) — Plan §1.6
    flow_hidden: int = 512    # 流模型隐维度
    flow_n_steps: int = 20    # 流步长 (Plan §4.1 甜点)
    flow_dropout: float = 0.1
    
    # Mamba 时序融合
    fusion_dim: int = 512
    mamba_layers: int = 2     # Plan §1.6
    mamba_d_state: int = 64   # Plan §1.6
    mamba_dropout: float = 0.2
    
    # 序数校准
    ordinal_hidden: int = 256
    ordinal_dropout: float = 0.2


@dataclass
class TrainConfig:
    """训练超参数 — Plan §1.5 (T4 适配)"""
    # 物理 batch (Plan §1.5: T4 = 8)
    batch_size: int = 8
    accum_steps: int = 4      # 等效 batch = 32
    effective_batch: int = 32
    
    # 学习率 (Plan §1.5: 2e-4) — 分组
    lr_bert: float = 1e-4     # BERT 微调慢一点
    lr_audio: float = 2e-4
    lr_video: float = 2e-4
    lr_other: float = 2e-4
    
    # 正则化 (Plan §1.5)
    weight_decay: float = 1e-4
    dropout: float = 0.2
    grad_clip: float = 1.0
    
    # 训练控制
    num_epochs: int = 100     # Plan §1.5
    early_stop_patience: int = 15
    warmup_steps: int = 500
    
    # AMP FP16 — Plan §1.4 启用
    use_amp: bool = True
    amp_dtype: str = 'float16'  # T4 不支持 BF16
    
    # Gradient checkpointing — Plan §1.4 风险表
    use_grad_checkpoint: bool = True
    
    # 随机种子 — Plan §1.5
    seeds: List[int] = field(default_factory=lambda: [42, 123, 777, 2024, 8888])


@dataclass
class LossConfig:
    """损失权重 — Plan §3 / 实验手册"""
    weight_ce: float = 1.0       # 5 分类 CE
    weight_reg: float = 1.0      # 回归 L1 ([-2, 2] 范围)
    weight_ord: float = 0.5      # 序数一致性
    weight_flow: float = 0.1     # 整流流 self-consistency
    weight_info_nce: float = 0.1 # 自监督对比 (Plan §3.2)
    weight_modality_aux: float = 0.2  # 单模态辅助任务 (TAV)


@dataclass
class FlowMambaOConfig:
    """总配置"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    
    # 设备
    device: str = 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES', '0') != '' else 'cpu'
    gpu_id: int = 0
    
    def __post_init__(self):
        # Plan §1.5: 等效 batch 验证
        assert self.train.batch_size * self.train.accum_steps == self.train.effective_batch,             f"等效 batch 必须等于 batch_size * accum_steps"
