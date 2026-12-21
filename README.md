# MulEMO

**BADH（Boundary-Adaptive Dual-Head）多模态情绪三分类模型**项目。数据：CH-SIMS v2.0 官方 split（train 2,722 / valid 647 / test 1,034，与 ICMI 2022 Table 1 逐项核验一致，同 split 严格比较）。

> **2026-12-19 精简**：聚焦 BADH 线。已移除回归线（FlowMamba-O，`ch-sims-v2/`）、GateFuse 模型线、u1/U-T/mid/ensemble 探索线与 CASIA 数据集。入库内容全部可由 git 历史回溯，CASIA 已归档 COS，详见 `ARCHIVE_20261219.md`。同日二次精简：删除全部过程类文件（修订/检查/探测脚本、运行日志、中间转储），只保留核心运行文件与结果文件。

> **v1.1 分支**：发布用——仅含代码、论文与实验结果。数据集派生文件（`data/u1_dataset.jsonl`、`emo_out/asr_*.json`、`emo_out/*_uid.json`，含 2026-12-21 新增的 `bgebcat_*_uid.json`）与公开预训练模型（`models/`，SenseVoice/BGE）不入此分支，运行所需数据见「数据与不可再生资产」一节自备。

> **2026-12-21 二次核查精简**：清除 U1 文本编码器探索线残留（`bges`/`erl`/`probe`，共 8 个 json + 本地 npy）；AnnoGate 矩阵、fg/st 网格与 A0 超参变体结果经逐行引用核查**保留**——主线论文一 §6（诊断/假说检验/表6/表7）与 BADH 论文基线的证据链。判定标准与回滚方法见 `ARCHIVE_20261221.md`。

## BADH 是什么

双头解耦 + 边界带自适应软标签（BAS）+ 验证集约束阈值 θ_n，修复全局软标签的精确率代价：

1. **双头解耦**：中性检测头 + 极性判断头共享编码器、联合训练，推理时概率重组为合法三分类分布（新增参数 <2K）
2. **BAS 边界带自适应软标签**：软化权重 α(v)=exp(−(|v|−v₀)²/2σ_α²) 由连续价量决定、仅边界带生效，纯中性与高置信两极样本保持硬标签
3. **θ_n 验证集约束阈值**：max macro-F1 s.t. 消极召回 ≥ 0.80，工作点选择与测试集解耦

**10 种子配对实验（92 次训练）**：相对全局软标签——中性精确率 **+12.0pt**（p<0.001）、整体准确率 **+5.8pt**（p=0.002）、macro-F1 **+3.8pt**（p<0.001），同时保持 56.8% 中间类召回工作点；相对 A0 硬标签基线——macro-F1 +3.1pt（Wilcoxon p=0.002）、中间类召回 +15.6pt（p=0.004）、准确率持平。

**方法论发现**：checkpoint 选择规则（accsel vs macro-F1）可致同一模型中间类召回相差 2.6 倍（既有文献"中间类召回硬顶"假象的重要成因）；双头解耦增益仅在 10 种子下显著（5 种子检验力不足的实证）。

## 官方口径对照（同 split、同 MMSA 分箱公式，5/10 种子 raw-mean）

| 方法 | Acc-2 | Acc-3 | Acc-5 | F1 | MAE | Corr |
|---|---:|---:|---:|---:|---:|---:|
| MMSA 公开最好（13 模型按列最优） | 81.14 | 73.71 | 56.05 | 80.50 | 0.2905 | 0.7378 |
| AV-MC（官方基线，监督） | 82.50 | — | — | 82.55 | 0.297 | 0.7317 |
| A0 基线 | 80.73 | 73.62 | 55.88 | 80.76 | 0.2862 | 0.7415 |
| st τ=1.0 w=3（全局软标签，BADH 直接前驱） | 82.81 | 75.98 | 57.12 | 82.83 | 0.2791 | 0.7704 |
| **BADH doc** | 82.64 | **76.00** | **59.66** | 82.72 | 0.2661 | **0.7711** |
| **BADH rp3o** | **82.83** | 75.66 | 58.58 | **82.90** | 0.2681 | 0.7707 |
| **BADH rp6o** | 82.01 | 75.65 | 59.23 | 82.10 | **0.2648** | 0.7707 |

**MAE 0.2648 为同数据集非 LLM 路线最佳**；同监督条件下 Acc-2 领先 AV-MC。参照（条件不同仅作对照）：AV-MC(Semi)（+无标注数据）Acc-2 83.46；LLM 底座 MVFA（ChatGLM3-6B，arXiv:2609.06188）84.62。

## 复现入口

运行环境：`/home/ubuntu/campus-multimodal/.venv/bin/python3`（T4 单卡）。

| 用途 | 入口 |
|---|---|
| BADH 主实验 + 6 消融（7 配置×5 种子） | `bash run_badh.sh` |
| BADH 超参粗搜（v₀×σα×τ，18 组） | `bash run_badh_rp.sh` |
| 10 种子显著性加固 + 合并 | `bash run_badh_10s.sh` → `python3 merge_10seeds.py` |
| 官方口径重跑（A0/软标签基线，Acc-2/F1/Acc2_weak） | `bash run_official_repro.sh`（`emo_out/ag_*off.json`；AnnoGate 矩阵历史结果 `emo_out/ag_*.json`） |
| 语义/语音概率/ASR 文本消融（7 配置×5 种子，2026-12-21） | `bash run_text_asr.sh` → `python3 analyze_text_asr.py`（`emo_out/badh_ta_*.json`） |
| 分析出表 | `python3 analyze_badh.py` / `analyze_annogate.py` |

依赖链：`train_badh.py` → `train_annogate.py`（AGSplit/collate/_prf）→ `emo_core.py`。
AGSplit 读取：`emo_out/frames_*.npz`（音频特征帧）+ `emo_out/bgeb_*.npy`（文本向量）+ `data/gatefuse/*.npz`（视频池化/回归量）+ `data/annogate/*_vis.npz`（原始视频帧）。

## 数据与不可再生资产

- `data/CHSims_unaligned_s.pkl`（3.4G 官方数据；`CHSims_aligned2.pkl`、`SimsLargeV6.pkl` 为其符号链接 = 官方 config 引用名）
- `emo_out/frames_{train,valid,test}.npz`（1.05G，SenseVoice L12–L48 hidden states + CTC 后验；**原始 wav 已删，本地唯一来源**，COS 有归档）
- `emo_out/bgeb_*.npy` / `bgeb_asr_*` / `bgebcat_*`（BGE 文本向量：gold 转写 / ASR 转写 / 两者拼接，来源 `dump_text.py`；`asr_*.json` 由 `decode_ppg.py` 从 CTC 后验解码）
- `data/gatefuse/`（`prep_gatefuse.py` 可重建）、`data/annogate/`（`prep_annogate.py` 可重建）
- `models/`（SenseVoiceSmall + bge-base-zh-v1.5）、`data/u1_dataset.jsonl`（`dump_text.py` 文本源）
- COS 归档与回补方法：`ARCHIVE_20261129.md`（`venv_u1/bin/coscmd`）

## 论文（BADH 线）

| 文档 | 位置 | 状态 |
|---|---|---|
| 软标签→BADH 主论文 | `docs/paper_softlabel_zh.md` | **v6 Minor Revision**（v4 46 项 → v5 22 项 → v6 14 项，2026-12-14）；回复信 `docs/response_to_reviewers_v4/v5/v6_*.md` |
| BADH 独立 SCI 论文 | `docs/paper_badh_sci_zh.md` | 255 行 |
| BADH 设计文档 | `docs/SoftLabel-Emo_改进模型_BADH_20261208.md` | |
| 实验报告 / 显著性 | `docs/badh_report.md`、`docs/badh_sigtest10.md` | |
| 图 | `docs/figs/` | |

## 结构

```
mulEMO/
├── train_badh.py / run_badh*.sh / analyze_badh.py / merge_10seeds.py     # BADH 主线
├── run_text_asr.sh / analyze_text_asr.py                                # 文本/ASR/语音概率消融（2026-12-21）
├── train_annogate.py / run_official_repro.sh / analyze_annogate.py     # 基线框架（AnnoGate/软标签）
├── emo_core.py                                                          # 公共库（Split/MMSA 官方分箱）
├── dump_frames.py / dump_text.py / decode_ppg.py / prep_*.py / fetch_raw_from_cos.py  # 特征与数据管线
├── data/ emo_out/ models/                                               # 数据 / 结果 / 预训练
├── docs/                                                                # 论文 + 回复信 + 图
└── ARCHIVE_20261129.md / ARCHIVE_20261219.md / ARCHIVE_20261221.md      # 归档与精简记录
```
