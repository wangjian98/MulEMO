# mulEMO 使用指南（v1.1 分支）

> **v1.1 分支定位**：发布用——仅含代码、论文与实验结果。数据集本体与公开预训练模型（SenseVoice/BGE）不入库，按 §3 备齐后即可完整复现论文全部实验。

## 1. 适用场景

| 场景 | 路径 |
|---|---|
| 内部使用（推荐） | 直接用 246 服务器 `/home/ubuntu/mulEMO`（数据全在，**留在 main 分支跑**，代码与 v1.1 完全一致） |
| 新机器 / 新同事 | 按 §2–§5 从零搭建 |

⚠️ 在 246 上若切到 v1.1 分支跑实验，需先取回数据派生文件（本分支已按发布规则摘除）：

```bash
git checkout origin/main -- data/u1_dataset.jsonl emo_out/*_uid.json emo_out/asr_*.json
```

（`AGSplit` 运行时要读 `frames_*_uid.json` 做样本对齐，缺文件会直接报错。）

## 2. 代码与环境

```bash
git clone -b v1.1 git@github.com:wangjian98/MulEMO.git
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 numpy==1.26.4 scikit-learn scipy
```

- **训练/评测只需这四件套**（torch / numpy / scikit-learn / scipy）
- 特征重建管线（§3.3）另需 `transformers` + `funasr`
- GPU：T4（15G）即可，`batch=16` 下支持 3 路并行
- 参考实测版本：Python 3.12.3 / torch 2.11.0+cu130 / numpy 1.26.4 / CUDA 可用

## 3. 数据准备（v1.1 不带数据）

### 3.1 必备文件清单

| 文件 | 作用 | 大小 | 获取途径 |
|---|---|---|---|
| `emo_out/frames_{train,valid,test}.npz` | SenseVoice 音频特征帧（L12–L48 + CTC 后验），**原始 wav 已删，此为唯一来源** | 1.05G | COS 回补（§3.2）或从 CH-SIMS 原始音频重建（§3.3） |
| `emo_out/frames_*_uid.json` | 样本 uid 对齐索引（AGSplit 运行时必读） | 小 | main 分支取回，或管线自动产出 |
| `emo_out/bgeb_{split}.npy + _uid.json` | BGE-base 文本向量（AGSplit 默认 `--text bgeb`） | 13M | `dump_text.py` 重建 |
| `emo_out/bgeb_asr_{split}.npy` / `bgebcat_*` | ASR 转写 / gold⊕ASR 拼接文本向量（`run_text_asr.sh` 消融用） | 21M | `dump_text.py --src asr` 重建；`bgebcat` 由 `run_text_asr.sh` 前置自动生成 |
| `data/gatefuse/{split}.npz` | 视频池化特征 + 三模态回归量（AGSplit 读取；名字带 GateFuse 但与 GateFuse 模型线无关） | 19M | `prep_gatefuse.py`（需 pkl） |
| `data/annogate/{split}_vis.npz` | 原始视频帧（Bi-GRU 帧级编码用，`--bigru 1`） | 82M | `prep_annogate.py`（需 pkl） |
| `data/CHSims_unaligned_s.pkl` | CH-SIMS v2.0 官方数据（`CHSims_aligned2.pkl`、`SimsLargeV6.pkl` 为其符号链接，对应官方 config 文件名） | 3.4G | 公开数据集申请 / 内部服务器已有 |
| `data/u1_dataset.jsonl` | 文本+标签清单（`dump_text.py` 的文本源） | 1.5M | main 分支取回，或 `prep_data.py` 重建 |
| `models/` | `iic/SenseVoiceSmall` + `BAAI/bge-base-zh-v1.5` | 1.7G | ModelScope / HuggingFace 公开下载 |

### 3.2 COS 回补（内部最快路径）

```bash
./venv_u1/bin/coscmd download mulEMO/emo_out/frames_train.npz emo_out/frames_train.npz
./venv_u1/bin/coscmd download mulEMO/emo_out/frames_valid.npz emo_out/frames_valid.npz
./venv_u1/bin/coscmd download mulEMO/emo_out/frames_test.npz  emo_out/frames_test.npz
```

> coscmd 位于 `venv_u1/`（qcloud_cos SDK 已无法从公开镜像安装，此 venv 是唯一可用副本，勿删）。其他归档（原始视频、FlowMamba ckpt）见 `ARCHIVE_20261129.md`。

### 3.3 从公开源重建（新机器）

```bash
# dump_frames 的两个依赖已移出库，从 git 历史取回：
git show 736a906^:patch_fbank.py > patch_fbank.py
git show 736a906^:svext.py        > svext.py

python3 prep_data.py                        # pkl → u1_dataset.jsonl（三分类标签 + valence + A/V/T 回归）
python3 dump_frames.py --layers 36,48       # SenseVoice 抽帧级特征 → frames_*.npz（需原始音频在 data/raw/wave/）
python3 dump_text.py --model models/hf/hub/models--BAAI--bge-base-zh-v1.5 --tag bgeb
python3 prep_gatefuse.py && python3 prep_annogate.py
```

> `dump_frames.py` 需要原始音频（wav）；CH-SIMS 官方发布为视频，需自行抽音频到 `data/raw/wave/`。内部用户直接走 §3.2 COS 回补更省事。

## 4. 硬编码路径（新机器必改两处）

1. 所有 `.py` 里 `BASE = "/home/ubuntu/mulEMO"` → 改为你的部署路径（或把项目放到同路径）
2. 所有 `run_*.sh` 里 `PY=/home/ubuntu/campus-multimodal/.venv/bin/python3` → 改为你的 python

## 5. 跑实验

| 入口 | 内容 | 实测时长（T4 × 3 worker） |
|---|---|---|
| `bash run_badh.sh` | 主实验 + 6 消融（7 配置×5 种子）+ 18 组超参粗搜 | **52 分钟** |
| `bash run_badh_rp.sh` | 粗搜 top-5 × 2 套训练超参 = 10 配置×5 种子 | ~1 小时 |
| `bash run_badh_10s.sh` + `python3 merge_10seeds.py` | 10 种子显著性加固（含基线 A0 / st10w3） | **37 分钟** |
| `bash run_official_repro.sh` | 基线官方口径（Acc-2 / F1 / Acc2_weak）复现 | ~20 分钟 |
| `bash run_text_asr.sh` → `python3 analyze_text_asr.py` | 语义/语音概率/ASR 文本消融（7 配置×5 种子，2026-12-21） | ~50 分钟 |

**单次训练（自定义参数）**：

```bash
python3 train_badh.py --name my_exp --seeds 42 \
  --head dual --bas_mode gauss \
  --v0 0.275 --sigma 0.12 --tau_soft 0.3 \
  --epochs 50 --batch 16 --lr 1e-3
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--head` | `dual` | `single` = 单头消融 |
| `--bas_mode` | `gauss` | `none` = 无软化（硬标签），`full` = 全软化（全局软标签） |
| `--v0 / --sigma / --tau_soft` | 0.275 / 0.12 / 0.3 | BAS 边界带三参数（v₀ 边界宽度、σ 软化强度、τ 一致性门限） |
| `--lam_val` | 0.5 | 价量约束权重（`0` = 消融） |
| `--pol_w` | 1 | 极性头损失权重（`0` = 消融） |
| `--mods / --text / --layers` | `atv` / `bgeb` / `36,48` | 模态 / 文本向量来源 / 音频层选择 |
| `--use_lp` | `0` | `1` = 音频帧特征尾部拼接 CTC 后验 top-K 概率（语音概率注入，2026-12-21 新增） |
| `--seeds` | 5 个 | 多种子逗号分隔，结果按种子分别落盘 |

**建议复现顺序**：先 `run_official_repro.sh` 对上 `emo_out/ag_*off.json`（基线锚点），再跑 `run_badh.sh`（主结果），最后 `run_badh_10s.sh` + `merge_10seeds.py`（显著性）。

## 6. 分析出表（均无需参数）

```bash
python3 analyze_badh.py      # 汇总 badh_*.json，对照基线 A0 / st10w3，5 项成功标准 + 配对 t 检验，输出 markdown
python3 analyze_annogate.py  # 基线矩阵聚合（ag_*.json）
python3 analyze_text_asr.py  # 文本/ASR/语音概率消融矩阵汇总（badh_ta_*.json），5-seed mean±std + 配对差
```

## 7. 结果与论文对照

- `emo_out/badh_*.json`（10 种子版为 `badh10_*`）：BADH 全部实验结果，5/10 种子逐种子落盘
- `emo_out/ag_*.json` / `ag_*off.json`：基线矩阵 + 官方口径（Acc-2/F1/Acc2_weak）
- 以上文件与 `README.md`「官方口径对照」表、论文（`docs/paper_softlabel_zh.md` 主论文 / `docs/paper_badh_sci_zh.md`）表格一一对应

## 8. 注意事项

1. **`frames_*.npz` 是音频特征的唯一来源**（原始 wav 已删）——COS 归档是唯一备份，勿只删本地
2. `venv_u1/` 勿删（内含唯一可用 coscmd，是 COS 回补通道）
3. 服务器上跑实验用 main 分支（v1.1 供对外发布/留档，见 §1）
4. `data/gatefuse/` 名字带 GateFuse，但它是 AGSplit 的数据依赖，与已移除的 GateFuse 模型线无关
5. CASIA 数据已随 2026-12-19 精简移除，归档在 COS `mulEMO/archive_20261219/`；被删入库内容回溯：`git show 40912b5^:<path>`
6. 2026-12-19 二次精简移除了全部过程类文件（修订/检查/探测脚本与运行日志，论文引用的 `run_annogate_matrix.sh`/`loss_grid_runner.sh` 也在其中）——回溯见 `ARCHIVE_20261219.md` 对应小节
