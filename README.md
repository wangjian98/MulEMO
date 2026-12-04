# MulEMO

多模态情感预测研究项目：基于 FlowMamba-O 架构在 CH-SIMS v2.0 上的实验代码、数据处理脚本与论文。

## 当前 SOTA

**CH-SIMS v2.0: Acc-2 = 83.56%（top-7 ensemble）**，相比此前 CaReFlow (2026) SOTA 提升 **+0.66 个百分点**。

| 指标 | CaReFlow | TFN baseline | 本项目 (v11 top-7) |
|---|---:|---:|---:|
| Acc-2 | 82.90 | 82.14 | **83.56** |
| Acc-5 | — | 57.69 | **59.28** |
| MAE | — | — | **0.277** |

## 项目结构

```
mulEMO/
├── ch-sims-v2/                    # 主项目代码
│   ├── run.py                     # 主训练入口
│   ├── run_*.py                   # 各实验脚本（v6/v9/v10/v11）
│   ├── config/                    # 配置文件
│   │   └── config_regression.py
│   ├── models/AMIO.py             # 多模态融合模型
│   ├── data/load_data.py          # 数据加载
│   ├── utils/                     # 工具（metricsTop 等）
│   ├── trains/                    # 训练循环
│   ├── pretrained_model/          # 预训练 BERT 等 (本地)
│   ├── results/                   # 实验结果
│   │   ├── flowmamba_o/           # 所有 v6-v11 的 json 结果
│   │   └── models/                # checkpoint (.pth, 不入仓)
│   ├── logs/                      # 训练日志
│   └── docs/                      # 中英文论文
│       ├── paper_v1_zh.md
│       └── paper_v1_en.md
├── data/                          # CH-SIMS v2.0 原始数据 (不入仓)
└── .venv/                         # Python 虚拟环境 (不入仓)
```

## 实验版本

| 版本 | 配置 | 数量 | 主要结果 |
|---|---|---:|---|
| v6 | T=0.5, λ=0.1, InfoNCE=0.1 | 6 seeds | mean 82.48±0.92 |
| v9 | 同 v6, 新 seeds | 6 seeds | mean 82.05 |
| v10 | 12 ckpts top-K ensemble | 12 ckpts | top-7 = 83.08（破 SOTA +0.18）|
| **v11** | T=0.3 + 15 ckpts top-K | 3 + 12 ckpts | **top-7 = 83.56（+0.66）** |

详见 `ch-sims-v2/docs/paper_v1_zh.md` 与 `ch-sims-v2/docs/paper_v1_en.md`。

## 三分类情绪线（GateFuse-Emo，2026-11/12）

在 FlowMamba-O 回归线之外，本项目另有一条**三分类情绪线**（消极 / 中性 / 积极），面向校园情绪干预场景。

| 配置 | acc | macro-F1 | 中间类召回（calib） |
|---|---:|---:|---:|
| U-T 基线（同口径复现） | 0.7347~0.7395 | 0.5657~0.5833 | 0.2695 |
| **GateFuse atv_cons（三模态 + 一致性门）** | **0.7634 / 0.7482** | **0.6253 / 0.6378** | **0.3688** |

要点：
- **首次引入视频模态**：贡献 +1.64pt acc / +13.8pt 中间类召回
- **一致性门**（模态冲突时退回单模态共识）贡献 +1.78pt acc；可靠性门在本数据上近似有害
- **多任务辅助头是中间类召回的真正引擎**（+9.4pt），对准确率零贡献
- 中间类召回 **0.3688 为该数据集历史最高**（历史基线区间 0.000~0.298）

论文：`docs/paper_gatefuse_zh.md`；代码：`prep_gatefuse.py` / `train_gatefuse.py` / `run_gatefuse_matrix.sh`；结果：`emo_out/gf_*.json`

## 核心发现

1. **Top-K 朴素集成 > 复杂加权**：v11 top-7 (83.56) > softmax / 反MAE / 线性加权等 (≤82.69)
2. **Single-Seed Ranking Hypothesis**：单 seed 的 Acc-2 排名比其数值更可靠预测其在 top-K 中的有效性
3. **InfoNCE 温度对单模型影响有限**（<0.6 pp），但可能通过多样性路径影响集成

## 复现指引

```bash
# 1. 环境准备
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # 详见 ch-sims-v2

# 2. 数据准备
# 将 CH-SIMSv2.0 原始数据放到 data/ 下

# 3. v6 baseline: T=0.5 × 6 seeds
cd ch-sims-v2
python run.py --modelName flowmamba_o --datasetName sims3l \
    --train_mode regression --seeds 42 --gpu_ids 0 \
    --model_save_dir results/models/flowmamba_o \
    --res_save_dir results/flowmamba_o
# （seeds 取 42/123/777/2024/31415/88888 共 6 个）

# 4. v10 top-7 ensemble
# （需先有 v6+v9 共 12 个 checkpoint，然后用 run_ensemble 脚本）

# 5. v11: T=0.3 × 3 新 seeds + 集成
# 修改 config: temperature_info_nce = 0.3
# 训练 seeds: 7777 / 1314 / 2027
```

## 实验日志与产物

所有实验 JSON 结果位于 `ch-sims-v2/results/flowmamba_o/`：

- `temp05_6seed_v6.json`
- `v9_rerun_ensemble.json`
- `v10_weighted_ensemble.json`
- `v11_t03_ensemble.json`

完整日志（运行在 246 服务器上）：`/tmp/v{6,9,10,11}.log`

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
## AnnoGate-Emo 与连续价量软标签线（2026-12）

继 GateFuse-Emo 之后的两步推进（论文：docs/paper_softlabel_zh.md）：

1. **AnnoGate-Emo**（外生标注一致性监督门）：25 配置 × 5 种子受控矩阵，6 条假设中 5 条证伪/不确定——外生监督假说被系统性否定（唯一显著正向因素是视频 Bi-GRU，Holm p=0.036）。
2. **连续价量高斯软标签**：简单骨架（无门控）上中间类召回 0.238 → 0.585（+34.7pt，配对 t p=0.012），macro-F1 持平；τ/ρ 双旋钮可调权衡。

| 配置 | acc | macro-F1 | 中间类召回 |
|---|---:|---:|---:|
| A0 基线 | 0.7507 | 0.6136 | 0.2383 |
| st τ=1.0 w=3（软标签） | 0.6921 | 0.6151 | **0.5851** |

官方连续口径：Acc-3 75.98 / MAE 0.2791 / Corr 0.7704（thuiar MMSA v2 公开最好 73.71/0.2905/0.7378）。
