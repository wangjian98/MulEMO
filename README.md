# MulEMO

多模态情感研究项目（CH-SIMS v2.0）：两条研究线——**连续价量回归线**（FlowMamba-O）与**三分类情绪线**（GateFuse-Emo / 软标签 / **BADH**）。情绪线已形成三篇递进论文：GateFuse（结构）→ 全局软标签（标签口径）→ BADH（双头解耦 + 边界带自适应软标签，SCI 投稿中）。含全部实验代码、数据脚本与论文。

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

面向校园情绪干预场景（消极→介入 / 中性→记录观察 / 积极→无需动作），核心对象是被公开 SOTA 表格长期掩盖的**中间类**。三篇论文：`docs/paper_gatefuse_zh.md`、`docs/paper_softlabel_zh.md`、`docs/paper_badh_sci_zh.md`（SCI 主投）。

### 中间类召回：三阶段递进

| 阶段 | 配置 | acc | macro-F1 | 中间类召回 |
|---|---|---:|---:|---:|
| 基线 | U-T（同口径复现，ce/cw） | 0.735~0.740 | 0.566~0.583 | 0.099~0.156 |
| 结构线 | GateFuse atv_cons（calib 口径） | 0.7482 | 0.6378 | 0.3688 |
| 门控证伪 | AnnoGate 25 配置×5 种子 | — | — | 全部 ≤0.26（argmax 硬顶） |
| 全局软标签 | st τ=1.0 w=3（高斯软标签，无门控） | 0.6921 | 0.6151 | 0.5851 |
| **BADH**（阶段三） | **双头解耦 + 边界带自适应软标签（10 种子）** | 0.7452~0.7584 | **0.6501~0.6507** | 0.366（θ_n 部署） / 0.457（argmax） |

**阶段三 BADH（Boundary-Adaptive Dual-Head，2026-12-08 起）**：修复全局软标签的精确率代价——

- **三个轻量组件**：① 双头解耦（中性检测头 + 极性判断头共享编码器、联合训练，推理时概率重组为合法三分类分布，新增参数 <2K）；② 边界带自适应软标签 BAS（软化权重 α(v)=exp(−(|v|−v₀)²/2σ_α²) 由连续价量决定、仅边界带生效，纯中性与高置信两极样本保持硬标签）；③ 验证集约束阈值 θ_n（max macro-F1 s.t. 消极召回 ≥ 0.80，工作点选择与测试集解耦）
- **10 种子配对实验（92 次训练）**：相对全局软标签，中性精确率 **+12.0pt**（p<0.001）、整体准确率 **+5.8pt**（p=0.002）、macro-F1 **+3.8pt**（p<0.001），同时保持 56.8% 中间类召回工作点；相对 A0 硬标签基线，macro-F1 +3.1pt（Wilcoxon p=0.002）、中间类召回 +15.6pt（p=0.004）、准确率持平
- **方法论发现**：checkpoint 选择规则（accsel vs macro-F1）可致同一模型中间类召回相差 **2.6 倍**——是既有文献"中间类召回硬顶"假象的重要成因；双头解耦增益仅在 10 种子下显著（5 种子检验力不足的实证）

### 官方口径对照（同 split、同 MMSA 分箱公式，5/10 种子 raw-mean）

2026-12-05 按 MMSA 官方 metricsTop 补齐 Acc-2 / F1 / Acc2_weak（同种子重跑，原始指标逐位复现，`emo_out/ag_*off.json`）；BADH 线为 10 种子（`emo_out/badh_*.json`）：

| 方法 | Acc-2 | Acc-3 | Acc-5 | F1 | MAE | Corr |
|---|---:|---:|---:|---:|---:|---:|
| MMSA 公开最好（13 模型按列最优） | 81.14 | 73.71 | 56.05 | 80.50 | 0.2905 | 0.7378 |
| AV-MC（官方基线，监督） | 82.50 | — | — | 82.55 | 0.297 | 0.7317 |
| AV-MC(Semi)（+无标注数据） | 83.46 | — | — | 83.52 | 0.286 | 0.7604 |
| A0 基线 | 80.73 | 73.62 | 55.88 | 80.76 | 0.2862 | 0.7415 |
| A6 AnnoGate | 81.41 | 74.87 | 57.14 | 81.44 | 0.2840 | 0.7474 |
| st τ=1.0 w=3（软标签） | 82.81 | 75.98 | 57.12 | 82.83 | 0.2791 | 0.7704 |
| **BADH doc** | 82.64 | **76.00** | **59.66** | 82.72 | 0.2661 | **0.7711** |
| **BADH rp3o** | **82.83** | 75.66 | 58.58 | **82.90** | 0.2681 | 0.7707 |
| **BADH rp6o** | 82.01 | 75.65 | 59.23 | 82.10 | **0.2648** | 0.7707 |
| FlowMamba-O（回归线，top-7） | **83.56** | — | 59.28 | — | 0.2773 | — |

**读法**：BADH 三配置与软标签共同对 MMSA 13 模型按列最优构成**全列覆盖**——Acc-3 76.00（+2.29）、Acc-5 59.66（+3.61）、Corr 0.7711、Acc-2 82.83（+1.69，且超同监督条件 AV-MC 82.50）、**MAE 0.2648 为同数据集非 LLM 路线最佳**（优于回归线 FlowMamba-O 0.2773）。同监督条件下 Acc-2 领先；使用额外无标注数据的 AV-MC(Semi) 与 6B 底座 MVFA 仅作参照。中间类逐类召回在公开协议中没有对应物（官方协议不报逐类召回）。

## 论文状态（2026-12-18）

| 论文 | 位置 | 状态 |
|---|---|---|
| FlowMamba-O（回归线） | `ch-sims-v2/docs/paper_v1_{zh,en}.md` | 完成 |
| GateFuse-Emo | `docs/paper_gatefuse_zh.md` | 完成 |
| 软标签（SoftLabel） | `docs/paper_softlabel_zh.md` | 完成（官方口径已补齐，commit e1af720） |
| **BADH（SCI 主投）** | `docs/paper_badh_sci_zh.md`（255 行） | **投稿中**：Major Revision v4（46 项修改 + 48 次补训练）→ v5（22 项 + 表 9 双口径）→ v6 Minor Revision（14 项，2026-12-14），回复信 `docs/response_to_reviewers_v6_20261214.md` |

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
├── train_badh.py                  # BADH 双头解耦训练（BAS 软标签 + θ_n 约束阈值）
├── train_mid.py / train_ut.py     # 中间类探针 / U-T 基线
├── prep_gatefuse.py / prep_annogate.py / dump_frames.py / dump_text.py
├── run_gatefuse_matrix.sh / run_annogate_matrix.sh / loss_grid_runner.sh
├── run_badh.sh / run_badh_10s.sh / run_badh_rp.sh   # BADH 主实验 / 10 种子 / 约束工作点网格
├── run_official_repro.sh          # 官方口径补齐重跑（A0/A6/st10w3 × 5 种子）
├── analyze_annogate.py / d1_*.py / d3_*.py / v4_analysis.py
├── emo_out/                       # 全部实验产物（gf_*/ag_*/ag_*off/badh_*.json）
├── docs/                          # 情绪线论文 + 审稿回复信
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
3. **情绪线（AnnoGate/软标签）**：外生监督门学到 κ（corr 0.85）却不转化为召回——通道可信度与中间类可分性正交；全局软标签把中间类召回 0.238→0.585（+34.7pt，p=0.012）但精确率腰斩；焦点×权重重加权家族 argmax 召回硬顶 ~0.26（失败）
4. **情绪线（BADH）**：中间类瓶颈的完整答案 = **标签口径 × 决策结构 × checkpoint 规则**——边界带局部软化（而非全局软化）+ 双头解耦把精确率挣回来，θ_n 约束阈值把部署工作点交给验证集；checkpoint 规则可致召回相差 2.6 倍（"硬顶"假象成因）；结论：把标注员连续评分中本来就存在的信息写进训练目标，是最便宜也最平衡的干预
5. **口径纪律**：所有公开对照锚定官方 split + MMSA 官方分箱公式；所有"历史最佳"均过支配性检验；论文均值一律 raw-mean 口径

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

# 7. BADH 10 种子配对实验（92 次训练）
bash run_badh_10s.sh              # -> emo_out/badh10_*.json
bash run_badh_rp.sh               # 约束工作点（θ_n）网格 -> emo_out/badh_rp_*.json
```

## 实验产物

- 回归线：`ch-sims-v2/results/flowmamba_o/*.json`（v6~v11 全量）
- 情绪线：`emo_out/`（`gf_*.json` 42 次、`ag_*.json` 39 配置×5 种子 + 损失网格 14×5、`ag_*off.json` 官方口径重跑、`ut_repro.json` 同口径基线、`annogate_analysis.json` 汇总与检验）
- BADH 线：`emo_out/badh_*.json`（92 次训练逐种子结果：badh10_* 主对比 / badh_rp_* 约束工作点 / badh_hs_* 超参网格）+ `emo_out/badh_dump/`
- 论文：`ch-sims-v2/docs/paper_v1_{zh,en}.md`、`docs/paper_gatefuse_zh.md`、`docs/paper_softlabel_zh.md`、`docs/paper_badh_sci_zh.md`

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
