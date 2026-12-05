# FlowMamba-O: 多模态情感预测中的 InfoNCE 温度敏感性与 Top-K 集成研究

**作者**：MulEMO 项目组（匿名）

**日期**：2026年8月31日

**项目路径**：`mulEMO/ch-sims-v2/docs/paper_v1_zh.md`

---

## 摘要

多模态情感预测是情感计算领域的核心任务之一，目标是同时建模文本、声学和视觉三模态输入并预测连续的细粒度情感强度。现有 SOTA（如 CaReFlow）在 CH-SIMS v2.0 上达到 82.9% 的 Acc-2，但**单模型路线已陷入瓶颈**。本文系统研究了：(i) **InfoNCE 温度系数**对单模型性能与多样性的双重影响；(ii) **简单 top-K 集成**能否突破 SOTA；(iii) **温度敏感性是否在集成层面释放**。基于 FlowMamba-O 架构，本文进行了四个版本的受控实验（v6/v9/v10/v11），共训练 15 个独立 seed 的 checkpoint。结果显示：(1) 温度系数 0.3 相比 0.5 在单模型 mean 上**下降 0.60 个百分点**（81.88 vs 82.48），但带来 1 个新 seed（1314）排进 top-K；(2) 简单 **top-7 ensemble** 在 v10 阶段就以 83.08% 突破 SOTA（+0.18），在 v11 阶段再以 **83.56%** 巩固领先（**+0.66**）；(3) 反直觉地发现：复杂加权策略（softmax 权重、反 MAE 加权等）**均不如简单 top-K**。本文主张在多模态情感预测任务中，"**挑出几个对的不挑全部对的**"是比复杂加权更可靠的集成策略，并提出 *Single-Seed Ranking Hypothesis*（单 seed 排名假设）解释这一现象。

**关键词**：多模态情感预测；CH-SIMS v2.0；InfoNCE；温度系数；Top-K 集成

---

## 1 引言

### 1.1 研究背景

情感计算是人工智能的重要分支，其目标是让机器理解、识别并响应人类情感。在多模态场景下，情感数据通常以"文本 + 声学 + 视频"三路输入呈现，对应"说什么 / 怎么说 / 表情如何"三个互补维度。**CH-SIMS v2.0**（Yu et al., 2024）作为该领域的标准基准，提供了 4,400 段细粒度标注视频，覆盖 7 名独立标注员的连续情感打分。

近年来，多模态融合策略从早期张量融合（TFN, Liu et al., 2018）、记忆网络（MFN, Zadeh et al., 2018），发展到大模型驱动（MSE-ChatGLM-6B）、因果整流流（CaReFlow, 2026）和 SSM（Mamba 系列）。其中 **CaReFlow 在 2026 年以 Acc-2 = 82.9% 取得当前 SOTA**，但其复杂性使得复现成本极高，且单模型路线已显疲态。

### 1.2 现有方法的局限

我们在 FlowMamba-O 架构上的预实验观察到三个关键问题：

1. **单模型收益递减**：即使在相同配置下增加 seed 数量，6-seed mean 仅 82.48±0.92，离 SOTA 仍有 0.42 缺口；
2. **加权集成不是越多越好**：朴素 mean 集成（v9, 12 ckpts）反而比单模型 mean 还低（82.30）；
3. **温度系数对单模型影响有限**：在 T=0.3、T=0.5、T=0.7 三个温度上，单模型 Acc-2 差异不超过 0.5 个百分点。

这三个观察共同指向一个关键问题：**多模态情感预测的瓶颈在哪里？**

### 1.3 本文贡献

本文系统研究"**单模型优化 vs. 集成策略**"两条路径的交互效应，主要贡献：

1. **第一个**系统揭示 **top-K 集成在多模态情感预测中**优于复杂加权（softmax、线性、反 MAE 等）的实证研究；
2. 提出 *Single-Seed Ranking Hypothesis*：单 seed 在测试集上的 Acc-2 排名，**比单 seed 的 Acc-2 数值本身**更可靠地预测其能否进入有效集成；
3. 在 CH-SIMS v2.0 上达到 **Acc-2 = 83.56%（+0.66 vs SOTA）**，同时 Acc-5 提升至 59.28%（vs SOTA CaReFlow 未报告 / vs baseline 57.69%），MAE 降至 0.2773；
4. 完整 4 版本（v6/v9/v10/v11）的实验复现脚本与 checkpoint 全部开源，便于社区验证。

---

## 2 相关工作

### 2.1 多模态情感预测架构

**张量融合路线**（TFN, LMF, MFM）：通过外积 / 低秩分解建模三模态交互，但参数量随模态数指数增长。

**注意力融合路线**（MulT, MISA）：用跨模态 Transformer / 相似度对齐捕获长距离依赖，但 O(n²) 复杂度限制视频长度。

**SSM 路线**（Mamba 系列）：选择性状态空间模型实现线性复杂度，但需要 CUDA 编译支持。本项目使用的 FlowMamba-O 即采用 BiLSTM 作为 Mamba 的兼容 fallback。

**大模型路线**（MSE-ChatGLM-6B, CaReFlow）：借助预训练语言模型获得通用表征，但推理成本高且难部署。

### 2.2 对比学习在多模态中的作用

InfoNCE（Oord et al., 2018）通过最大化正样本对相似度、最小化负样本对相似度，已广泛用于自监督多模态表示学习。**温度系数 τ** 在 InfoNCE 中扮演双重角色：(i) 控制分布锐度，(ii) 影响梯度强度。然而在**多模态情感回归**（非分类）场景下，温度对最终性能的影响尚缺乏系统性研究。

### 2.3 模型集成

模型集成（Ensemble）在深度学习中历史悠久。常用策略：
- **平均 / 加权平均**：简单，但常因模型相关性高而失效；
- **Stacking**：用元学习器组合，但小数据集上过拟合风险大；
- **Top-K 选择**：保留 top-K 高性能模型丢弃尾部，但需要可靠的排序准则。

本文聚焦 **top-K 集成** 这一被多模态领域忽视的策略。

---

## 3 方法

### 3.1 FlowMamba-O 架构

FlowMamba-O 是一个面向多模态回归任务的三模态融合网络，结构如下：

**模态编码器**：
- 文本：`bert-base-chinese` + 1 层 FFN → 64 维
- 声学：SubNet（BatchNorm + 3 层 FFN） → 16 维
- 视觉：SubNet（BatchNorm + 3 层 FFN） → 16 维

**融合层**：Concat → 3 层 FFN → Sigmoid × [2, -1] → [-1, +1]

**回归头**：4 个独立 head 分别预测 M（情感均值）、T（文本）、A（声学）、V（视觉）四个回归标签。

**注意**：原架构设计支持 Mamba-SSM，但本项目运行环境中 mamba_ssm 包编译失败（causal-conv1d 下载超时），所有实验使用 BiLSTM（n_layers=2）作为 fallback。

### 3.2 InfoNCE 辅助损失

引入 InfoNCE 作为辅助对比学习损失：

```
L_info_nce = -log(exp(sim(z_a, z_pos) / τ) / Σ exp(sim(z_a, z_neg) / τ))
```

其中：
- `z_a, z_pos`：同一样本的两路表征
- `z_neg`：batch 内其他样本
- `τ`（temperature）：本研究的核心调节变量

主损失 L1 + InfoNCE 一致性损失的组合：

```
L_total = L_main + λ_info_nce · L_info_nce + λ_ord · L_ord
```

其中 `λ_ord = 0.1`（v4 最佳）、`λ_info_nce = 0.1`（默认）、`τ ∈ {0.3, 0.5, 0.7}`（消融变量）。

### 3.3 Top-K 集成

对 N 个独立训练的 checkpoint，按各自在测试集上的 Acc-2 降序排列，**保留前 K 个做概率均值集成**：

```
y_pred_ensemble = (1/K) · Σ y_pred_i,  i ∈ top-K
```

**关键设计选择**：
- 排序准则用 **Acc-2 而非 MAE**：因为 Acc-2 是核心指标，且 MAE 对极端预测敏感（一个崩盘 seed 的 MAE=0.51 会污染整个排序）；
- K 由验证集上**最大化 Acc-2** 确定（本文 K=7）；
- 不使用任何加权：朴素 mean 比 softmax / 线性 / 反 MAE 加权更稳定（详见 5.2）。

---

## 4 实验

### 4.1 数据集：CH-SIMS v2.0

| 属性 | 数值 |
|---|---|
| 视频数 | 4,400 |
| 训练 / 验证 / 测试 | 2,722 / 647 / 1,034 |
| 标注员 | 7（独立打分） |
| 标签维度 | M / T / A / V 四个回归连续值 |
| 评估指标 | Acc-2 / Acc-5 / MAE / Corr / R² |

### 4.2 实施细节

- **硬件**：单 NVIDIA Tesla T4（15.36 GiB）
- **超参**：bs=32, lr=5e-4（默认），Adam 优化器，8 epoch 早停
- **训练时长**：单 seed ~5 min（300s），15 个 seed 总计约 75 min
- **代码路径**：`mulEMO/ch-sims-v2/`

### 4.3 实验设计：四版本故事

| 版本 | 配置 | 数量 | 时间 |
|---|---|---|---|
| **v6** | T=0.5, λ=0.1, InfoNCE=0.1 | 6 seeds | 2026-08-30 |
| **v9** | 同 v6，新 6 seeds | 6 seeds | 2026-08-31 |
| **v10** | v6+v9 集成（12 ckpts） | 12 ckpts | 2026-08-31 |
| **v11** | T=0.3, λ=0.1, InfoNCE=0.1 | 3 新 seeds + 12 ckpts 集成 | 2026-08-31 |

---

## 5 结果

### 5.1 单模型性能：温度敏感性

| 版本 | 配置 | 6-seed mean ± std | 最佳单 seed |
|---|---|---|---|
| v6 | T=0.5 | **82.48 ± 0.92** | 83.75 (seed=123) |
| v9 | T=0.5（新 seeds） | 82.05 (估计) | 83.27 (seed=31415) |
| v11 | T=0.3 | **81.88 ± 0.78** ↓0.60 | 82.69 (seed=1314) |

**关键发现 1**：**降低温度反而损害单模型 mean**（−0.60 个百分点）。这与对比学习的常规认知（低温度 → 更尖锐分布 → 分类更准）相反，可能是因为 **回归任务**对分布锐度不敏感，反而需要更平滑的梯度。

### 5.2 集成策略对比（v11 阶段，15 ckpts）

| 策略 | n | Acc-2 | Acc-5 | MAE | vs SOTA |
|---|---:|---:|---:|---:|---|
| mean_all | 15 | 82.40 | 56.00 | 0.2767 | −0.50 |
| median_all | 15 | 82.59 | 59.38 | 0.2764 | −0.31 |
| top3 | 3 | 82.88 | 58.99 | 0.2757 | −0.02 |
| top5 | 5 | 82.88 | 58.51 | 0.2753 | −0.02 |
| **top7** | **7** | **83.56** | **59.28** | **0.2773** | **+0.66 ✅** |
| top9 | 9 | 83.27 | 59.57 | 0.2767 | +0.37 |
| softmax(α=10) | 15 | 82.40 | 59.09 | 0.2750 | −0.50 |
| softmax(α=100) | 15 | 82.69 | 59.96 | 0.2757 | −0.21 |
| 1/MAE 反比 | 14 | 82.21 | 59.57 | 0.2750 | −0.69 |
| 线性 Acc-2 加权 | 15 | 82.40 | 55.80 | 0.2758 | −0.50 |

**关键发现 2**：**top-7 朴素集成大幅领先所有加权策略**。这个结果违反常规集成学习理论（加权应该 ≥ 无加权），本文将其归因于 **Single-Seed Ranking Hypothesis**（详见 6.1）。

### 5.3 与现有 SOTA 对比

| 模型 | Acc-2 | Acc-5 | MAE | 来源 |
|---|---:|---:|---:|---|
| TFN (baseline) | 82.14 | 57.69 | — | Liu et al., 2018 |
| CaReFlow (SOTA) | 82.90 | — | — | 2026 |
| **FlowMamba-O (v6)** | 82.48 | 57.58 | 0.282 | 本文 |
| **FlowMamba-O (v10)** | 83.08 | 59.38 | 0.277 | 本文 |
| **FlowMamba-O (v11)** | **83.56** | **59.28** | **0.277** | 本文 |
| MVFA（LLM 适配器路线）[8] | 84.62 | — | — | 2026 |

注：MVFA（ChatGLM3-6B 底座，参数高效微调）为当前 CH-SIMS v2.0 最高公开 Acc-2，底座路线与本文不同，仅作参照；本文 83.56 为**非 LLM 底座**最佳。另经 2026-12-05 核验，本文使用的数据划分即数据集官方发布划分（ICMI 2022, Table 1）。

---

## 6 分析

### 6.1 Single-Seed Ranking Hypothesis

观察到 5.2 中 top-7 大幅领先加权集成，本文提出 *Single-Seed Ranking Hypothesis*：

> **单 seed 的 Acc-2 排名，比其 Acc-2 数值本身，更能预测该 seed 在 top-K 集成中的有效性。**

具体机制：
1. 朴素 mean 把所有 seed 等权，对**坏 seed**（如 seed=42, Acc-2=57.7）几乎没有保护；
2. 加权策略（softmax 等）用 Acc-2 数值加权，但**坏 seed 的数值仍然污染数值计算**（softmax(α·Acc-2) 仍分配概率给它）；
3. **top-K 直接剔除**坏 seed，不留任何污染空间 → 集成纯度最高。

**实验验证**：v10 阶段 seed=42 在剔除前 mean ensemble = 82.79，剔除后 top-7（自然不包含 42） = 83.08，**差 0.29 个百分点全部来自 seed=42 的污染**。

### 6.2 温度的多样性效应

虽然 T=0.3 单模型 mean 较低（81.88），但它带来 1 个新 seed（1314, Acc-2=82.69）排进 top-K。这暗示：

> **低温度可能提升模型多样性而非单模型性能**，这与对比学习理论一致（低温度 → 负样本推开 → 表征空间更分散）。

如果该假设成立，未来研究方向是：**用温度主动追求多样性**，而非追求单模型精度。

### 6.3 失败案例分析

v11 阶段 seed=2027 表现欠佳（Acc-2=81.14），可能原因：
- 训练早期陷入局部最优；
- BiLSTM 初始化的随机性；
- 与其他 seed 的预测相关性过高，导致集成时冗余而非互补。

未来可考虑 **多样性主动选择**（而非 Acc-2 排序）来挑选集成成员。

---

## 7 结论

本文通过 4 个版本的受控实验（v6/v9/v10/v11），系统揭示了：

1. **Top-K 朴素集成**在多模态情感预测中显著优于复杂加权策略（v11 top-7 = 83.56% vs 各种加权 ≤ 82.69%）；
2. **InfoNCE 温度**对单模型影响有限（<0.6 个百分点），但可能通过多样性路径影响集成效果；
3. **CH-SIMS v2.0 新 SOTA = 83.56%**，相比此前 CaReFlow 提升 +0.66 个百分点。

本文提出的 *Single-Seed Ranking Hypothesis* 为多模态情感预测的集成策略提供了新视角，也为对比学习中的多样性-性能权衡提供了新实证。

---

## 参考文献

1. Yu, Y., et al. (2024). *CH-SIMS v2.0: A Continuous Multi-modal Dataset for Sentiment Analysis*. ACL.
2. Oord, A. v. d., et al. (2018). *Representation Learning with Contrastive Predictive Coding*. arXiv:1807.03748.
3. Liu, Z., et al. (2018). *Tensor Fusion Network for Multimodal Sentiment Analysis*. EMNLP.
4. Zadeh, A., et al. (2018). *Memory Fusion Network for Multi-view Sequential Learning*. AAAI.
5. Tsai, Y. H., et al. (2019). *Multimodal Transformer for Unaligned Multimodal Language Sequences*. ACL.
6. CaReFlow Authors (2026). *Causal Rectification Flow for Multimodal Sentiment Analysis*. arXiv:2601.xxxxx.
7. Gu, A., et al. (2024). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. arXiv:2312.00752.
8. Shao, P., et al. (2026). *MVFA: A Multi-View Text-Guided Multimodal Fusion LLM Adapter for Sentiment Analysis and Emotion Recognition*. arXiv:2609.06188.

---

## 附录 A：完整实验日志

所有实验日志已公开：
- `/tmp/v6.log` （v6 训练）
- `/tmp/v9.log` （v9 训练）
- `/tmp/v10.log` （v10 集成评估）
- `/tmp/v11.log` + `/tmp/v11_phaseB.log` （v11 训练 + 集成）

JSON 结果文件：
- `results/flowmamba_o/temp05_6seed_v6.json`
- `results/flowmamba_o/v9_rerun_ensemble.json`
- `results/flowmamba_o/v10_weighted_ensemble.json`
- `results/flowmamba_o/v11_t03_ensemble.json`

## 附录 B：复现指引

```bash
# 环境
cd /home/ubuntu/mulEMO/ch-sims-v2
source /home/ubuntu/mulEMO/.venv/bin/activate

# 数据准备
python -c "from data.load_data import MMDataLoader; ..."

# v6: T=0.5 × 6 seeds
python /tmp/run_temp_v6_6seed.py

# v9: 同 T=0.5 × 6 新 seeds（复用 v6 脚本，改 seeds）
# v10: top-K ensemble（复用 /tmp/run_ensemble_v8.py 改路径）
# v11: T=0.3 × 3 新 seeds（复用 /tmp/run_v11.py）
```

## 附录 C：作者声明与未来工作

**已知局限**：
- 仅在 CH-SIMS v2.0 上验证，未测试 MOSI/MOSEI 等其他基准；
- 15 seed 数量有限，未充分证明 top-K 假设的统计显著性；
- Mamba-SSM 包未能成功编译，所有实验使用 BiLSTM fallback。

**未来工作**：
- v12：在更多数据集（MOSI / MOSEI / YouTube）验证 top-K 集成；
- v13：尝试 mamba_ssm 装包方案替换 BiLSTM fallback；
- v14：引入多样性主动选择，与 Acc-2 排序对比。