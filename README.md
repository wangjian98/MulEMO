# MulEMO

多模态情感研究项目（CH-SIMS v2.0）：两条研究线——**连续价量回归线**（FlowMamba-O）与**三分类情绪线**（GateFuse-Emo / AnnoGate-Emo / 连续价量软标签），含全部实验代码、数据脚本与三篇中文论文。

## 数据与划分（官方 split，已核验）

CH-SIMS v2.0 **官方发布划分** train 2,722 / valid 647 / test 1,034（共 4,403 条）。2026-12-05 与数据集论文（ICMI 2022, Table 1）逐项核对一致：train/valid 逐类计数完全吻合（1354/232/1136 与 334/62/251）。本项目两条研究线均使用该官方划分；所有公开成绩对照为**同 split** 比较。

## 回归线（FlowMamba-O）：Acc-2 SOTA

**CH-SIMS v2.0: Acc-2 = 83.56%（top-7 ensemble）**，相比此前 CaReFlow (2026) SOTA 提升 **+0.66 个百分点**。

| 指标 | CaReFlow | TFN baseline | 本项目 (v11 top-7) |
|---|---:|---:|---:|
| Acc-2 | 82.90 | 82.14 | **83.56** |
| Acc-5 | — | 57.69 | **59.28** |
| MAE | — | — | **0.277** |

非 LLM 底座最佳。2026 年 LLM 适配器路线 MVFA（ChatGLM3-6B 底座，arXiv:2609.06188）报 Acc-2 84.62，底座路线不同仅作参照。数据集官方基线 AV-MC(Semi)（用了 v2(u) 无标注数据）为 83.46——本项目单以监督数据即超过它。

论文：`ch-sims-v2/docs/paper_v1_zh.md`（英文版同目录）。

## 三分类情绪线：中间类（中性类）研究

面向校园情绪干预场景（消极→介入 / 中性→记录观察 / 积极→无需动作），核心对象是被公开 SOTA 表格长期掩盖的**中间类**。两篇论文：`docs/paper_gatefuse_zh.md`、`docs/paper_softlabel_zh.md`。

### 中间类召回突破

| 阶段 | 配置 | acc | macro-F1 | 中间类召回 |
|---|---|---:|---:|---:|
| 基线 | U-T（同口径复现，ce/cw） | 0.735~0.740 | 0.566~0.583 | 0.099~0.156 |
| 结构线 | GateFuse atv_cons（calib 口径） | 0.7482 | 0.6378 | 0.3688 |
| 门控证伪 | AnnoGate 25 配置×5 种子 | — | — | 全部 ≤0.26（argmax 硬顶） |
| **软标签** | **st τ=1.0 w=3（高斯软标签，无门控）** | 0.6921 | 0.6151 | **0.5851** |

要点：
- GateFuse：首次引入视频模态（+1.64pt acc / +13.8pt 召回）+ 一致性门（+1.77pt acc）；可靠性门在高质量数据上近似有害
- AnnoGate：外生标注一致性监督假说被系统性证伪（6 假设 5 证伪/不确定，唯一显著因素是视频 Bi-GRU，Holm p=0.036）
- **软标签（当前最佳）**：把连续价量写进训练目标，中间类召回 0.238→0.585（+34.7pt，配对 t p=0.012），macro-F1 持平；焦点×权重重加权家族 argmax 召回硬顶 ~0.26（失败）
- 结论：**中间类瓶颈是标签问题，不是模型问题**——τ（训练平滑）/ρ（决策代价）双旋钮构成可部署的召回—准确权衡曲线

### 官方口径对照（同 split、同 MMSA 分箱公式，5 种子 raw-mean）

2026-12-05 按 MMSA 官方 metricsTop 补齐 Acc-2 / F1 / Acc2_weak（同种子重跑，原始指标逐位复现，`emo_out/ag_*off.json`）：

| 方法 | Acc-2 | Acc-3 | Acc-5 | F1 | MAE | Corr |
|---|---:|---:|---:|---:|---:|---:|
| MMSA 公开最好（13 模型按列最优） | 81.14 | 73.71 | 56.05 | 80.50 | 0.2905 | 0.7378 |
| AV-MC（官方基线，监督） | 82.50 | — | — | 82.55 | 0.297 | 0.7317 |
| AV-MC(Semi)（+无标注数据） | 83.46 | — | — | 83.52 | 0.286 | 0.7604 |
| A0 基线 | 80.73 | 73.62 | 55.88 | 80.76 | 0.2862 | 0.7415 |
| A6 AnnoGate | 81.41 | 74.87 | 57.14 | 81.44 | 0.2840 | 0.7474 |
| **st τ=1.0 w=3（软标签）** | **82.81** | **75.98** | 57.12 | **82.83** | **0.2791** | **0.7704** |
| FlowMamba-O（回归线，top-7） | **83.56** | — | **59.28** | — | **0.2773** | — |

**读法**：软标签配置超过 MMSA 13 个模型按列最优（Acc-2 +1.67 / F1 +2.33 / Acc-3 +2.27）与 AV-MC 监督版（共同指标全超）；Corr 0.7704 连 AV-MC(Semi) 也超；唯一落后项 Acc2_weak（73.62 vs 74.54，高召回工作点的已知代价）。中间类召回 0.585 在公开文献中没有对应物（公开协议不报逐类召回）。

## 项目结构

```
mulEMO/
├── ch-sims-v2/                    # 回归线主项目代码（FlowMamba-O，官方仓克隆演化）
│   ├── run.py / run_*.py          # 训练与实验入口
│   ├── config/ models/ data/ trains/ utils/
│   ├── docs/paper_v1_{zh,en}.md   # 回归线论文
│   └── results/flowmamba_o/       # v6-v11 全部 json 结果
├── emo_core.py                    # 情绪线公共库（数据/MMSA 官方分箱/模块）
├── train_gatefuse.py              # GateFuse-Emo（双门控三模态）
├── train_annogate.py              # AnnoGate/软标签/焦点网格训练（含官方 Acc-2/F1/Acc2_weak）
├── prep_gatefuse.py / prep_annogate.py / dump_frames.py / dump_text.py
├── run_gatefuse_matrix.sh / run_annogate_matrix.sh / loss_grid_runner.sh
├── run_official_repro.sh          # 官方口径补齐重跑（A0/A6/st10w3 × 5 种子）
├── analyze_annogate.py            # 汇总/假设检验/帕累托分析
├── emo_out/                       # 全部实验产物（gf_*.json / ag_*.json / ag_*off.json / ut_repro.json）
├── docs/                          # 情绪线论文（paper_gatefuse_zh.md / paper_softlabel_zh.md）
└── data/                          # CH-SIMS v2.0 官方数据 pkl（不入仓）
```

## 实验版本（回归线）

| 版本 | 配置 | 数量 | 主要结果 |
|---|---|---:|---|
| v6 | T=0.5, λ=0.1, InfoNCE=0.1 | 6 seeds | mean 82.48±0.92 |
| v9 | 同 v6, 新 seeds | 6 seeds | mean 82.05 |
| v10 | 12 ckpts top-K ensemble | 12 ckpts | top-7 = 83.08（破 SOTA +0.18）|
| **v11** | T=0.3 + 15 ckpts top-K | 3 + 12 ckpts | **top-7 = 83.56（+0.66）** |

## 核心发现

1. **回归线**：Top-K 朴素集成 > 复杂加权；Single-Seed Ranking Hypothesis；InfoNCE 温度对单模型影响有限（<0.6pp）
2. **情绪线（GateFuse）**：视频模态与一致性门是总体增益来源；辅助头对准确率零贡献、对召回正相关；报告口径（accsel/calib）本身是实验设计决策
3. **情绪线（AnnoGate/软标签）**：外生监督门学到 κ（corr 0.85）却不转化为召回——通道可信度与中间类可分性正交；软标签同时改善中性 AUROC（0.734→0.777~0.790）与种子稳定性（std 0.106→0.058）；边界带样本（|v|∈[0.2,0.35]）是召回增益与精确率下降的共同来源

## 复现指引

```bash
# 1. 环境准备
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # 详见 ch-sims-v2

# 2. 数据准备：将 CH-SIMS v2.0 官方数据（CHSims_*.pkl 等）放到 data/ 下

# 3. 回归线 v11（详见 ch-sims-v2/docs/paper_v1_zh.md）

# 4. 情绪线 GateFuse 主实验（10 配置 × 3 种子）
bash run_gatefuse_matrix.sh 0 3   # 三个 worker: 0/1/2

# 5. AnnoGate 矩阵 + 损失网格（25 + 14 配置 × 5 种子）
bash run_annogate_matrix.sh 0 3
bash loss_grid_runner.sh

# 6. 官方口径补齐（Acc-2/F1/Acc2_weak，A0/A6/st10w3 × 5 种子）
bash run_official_repro.sh        # -> emo_out/ag_*off.json
```

## 实验产物

- 回归线：`ch-sims-v2/results/flowmamba_o/*.json`（v6~v11 全量）
- 情绪线：`emo_out/`（`gf_*.json` 42 次、`ag_*.json` 39 配置×5 种子、`ag_*off.json` 官方口径重跑、`ut_repro.json` 同口径基线、`annogate_analysis.json` 汇总与检验）
- 论文：`ch-sims-v2/docs/paper_v1_{zh,en}.md`、`docs/paper_gatefuse_zh.md`、`docs/paper_softlabel_zh.md`

## 引用

如使用本项目代码，请引用：

```
@techreport{flowmambao2026,
  author = {{MulEMO Project Contributors}},
  title = {FlowMamba-O: A Study on InfoNCE Temperature Sensitivity and
           Top-K Ensembling in Multimodal Sentiment Analysis},
  institution = {{MulEMO Project}},
  year = {2026},
  month = aug,
  url = {https://github.com/wangjian98/MulEMO}
}
```

## 许可

待定（建议加 MIT 或 Apache-2.0）。

## 作者

作者信息匿名。如需联系，请通过 [commit 历史](https://github.com/wangjian98/MulEMO/commits/main) 或 [GitHub Issues](https://github.com/wangjian98/MulEMO/issues) 沟通。
