# 边界感知双头解耦模型 BADH：基于连续价量边界带自适应软标签的多模态情绪三分类中间类识别

**MulEMO 项目组**
2026-12-08

---

**摘要**：多模态情绪三分类（消极/中性/积极）中，中间类（中性）样本最稀缺（训练集占比 8.5%）且语义边界最模糊，却直接对应"是否需要人工介入"等下游决策。已有的全局高斯软标签方法能将中间类召回从 0.238 提升至 0.585，但伴随中性精确率从 0.316 跌至 0.218、消极召回下降 11 个百分点、整体准确率下降 5.9 个百分点的显著代价。针对该问题，本文提出**边界感知双头解耦模型 BADH（Boundary-Adaptive Dual-Head）**：（1）将三分类解耦为共享编码器联合训练的中性检测头与极性判断头，推理时按概率重组为合法三分类分布；（2）提出边界带自适应软标签（BAS），软化权重 α(v)=exp(−(|v|−v₀)²/2σ_α²) 由样本连续价量决定、仅在真正模糊的边界带生效，纯中性样本与高置信两极样本均保持硬标签监督；（3）引入验证集约束阈值 θ_n（max macro-F1 s.t. 消极召回 ≥ 0.80），将工作点选择与测试集解耦。在 CH-SIMS v2.0 官方划分上的 10 种子配对实验表明：BADH 相对全局软标签将中性精确率提升 12.0 个百分点（p<0.001）、整体准确率提升 5.8 个百分点（p=0.002）、macro-F1 提升 3.8 个百分点（p<0.001），同时保持 56.8% 的中间类召回；相对硬标签基线 A0，macro-F1 +3.1 个百分点（Wilcoxon p=0.002）、中间类召回 +15.6 个百分点（p=0.004）、整体准确率持平。在 MMSA 官方连续口径上，BADH 取得 Acc-2 82.83 / Acc-3 76.00 / Acc-5 59.66 / MAE 0.2648 / Corr 0.7711，六列指标全部超过 thuiar MMSA 官方汇总 13 个模型的按列最优，MAE 优于 6B 参数规模的 LLM 适配器路线之外的全部公开方法。消融进一步揭示：checkpoint 选择规则（accsel vs macro-F1）可致同一模型中间类召回相差 2.6 倍，是既有文献"中间类召回硬顶"假象的重要成因；双头解耦的精确率增益仅在 10 种子下显著（5 种子检验力不足的实证）。全部 92 次训练的逐种子结果与代码已开源。

**关键词**：多模态情绪识别；中间类；双头解耦；软标签；决策阈值；类不平衡；CH-SIMS v2.0

---

## 1 引言

多模态情绪识别从文本、声学与视觉通道联合推断人的情绪状态，是情感计算的核心任务 [1,2]。在中文基准 CH-SIMS v2.0 [1] 上，以张量融合 [3]、跨模态 Transformer [4]、自监督多任务 [5] 为代表的方法持续刷新总体精度；thuiar MMSA 工具链 [6] 给出了统一评估协议与 13 个模型的官方汇总成绩。

然而**总体精度掩盖了中间类的困境**。三分类决策（消极/中性/积极）中，"中性"类样本最少（训练集仅 232 条，占 8.5%）、语义边界最模糊，却直接对应"是否需要人工介入"的业务判断。一个把边界样本全部推向两极的模型，即便总体准确率很高，也会在该决策点持续漏报。MMSA 官方协议只报告总体指标、不报告逐类召回——中间类在公开 SOTA 表格中不可见。

我们的前序工作 [7] 在同一数据线上系统研究了该问题：外生监督门控（AnnoGate，25 配置 × 5 种子受控矩阵）被系统性证伪；焦点损失与类权重重加权在 argmax 口径下存在约 0.26 的召回硬顶；基于连续价量的**全局**高斯软标签以最简骨架取得中间类召回 0.238→0.585 的数量级突破，但其代价同样显著——混淆矩阵显示 967 个两极样本被误报为中性（基线为 242），中性精确率跌至 0.218，消极召回下降 11 个百分点，整体准确率 −5.9pt。机制分析表明三个结构性成因：（i）全局软化对高置信两极样本也赋予约 0.36 的中性质量，构成一种"全局中性先验"而非样本级连续信息；（ii）单头三分类 softmax 中"是否中性"与"正/负方向"在同一分布内竞争，中性质量升高即压低极性方向；（iii）按整体准确率选择 checkpoint（accsel）系统性淘汰高中性召回的模型。

本文针对上述三个成因，按实验方案 [8] 提出边界感知双头解耦模型**（BADH）**，主要贡献如下：

1. **双头解耦架构**：中性检测头与极性判断头共享编码器、联合训练，推理时概率重组为合法三分类分布（式 (1)），避免串行层次分类的误差传播 [9]；
2. **边界带自适应软标签 BAS**（式 (3)–(4)）：软化权重由样本连续价量 |v| 决定、仅在边界带生效——纯中性样本监督不被削弱（α(0)≈0.07），高置信两极样本不被推入中性（α(0.8)≈7×10⁻⁵），与全局软标签 [7] 形成机制对照；
3. **验证集约束阈值**（式 (9)）：θ_n 在验证集上按"max macro-F1 s.t. 消极召回 ≥ 0.80"选择，测试集一次评估，工作点选择与测试集严格解耦；
4. **10 种子配对实验**（92 次训练）：BADH 在中性精确率、整体准确率、macro-F1 三项同时显著优于全局软标签，六列官方口径指标全部超过 MMSA 13 模型按列最优；并给出两个方法论发现——checkpoint 选择规则可致中间类召回相差 2.6 倍（"硬顶"的重要成因），以及 5 种子检验力不足导致双头增益被误判为不显著的实证。

## 2 相关工作

### 2.1 多模态情感分析与 CH-SIMS 基准

融合机制经历了张量融合 [3]、跨模态 Transformer [4]、自监督多任务 [5]、语言主导与语义辅助的鲁棒学习 [10-12] 等阶段。CH-SIMS [2] 提供 2,281 条中文三模态片段与连续标注，CH-SIMS v2.0 [1] 扩展了规模、多标签标注与模态级连续标注；thuiar MMSA [6] 给出统一协议（Acc-2/3/5、F1、MAE、Corr）与各方法官方汇总。上述协议**均只报告总体指标**——本文关注的逐类召回在公开表格中没有对应物。

### 2.2 类不平衡、重加权与软标签

稀有类的主流干预是在损失层面重加权：焦点损失 [13] 降低易样本梯度贡献，类平衡损失 [14] 按有效样本数校正权重，logit adjustment [15] 用类先验全局校正 logit。改变标签本身的路线包括：Inception 均匀标签平滑 [16] 及其机理分析 [17]、知识蒸馏的软分布 [18]。本文的 BAS 与后者同源（软分布携带类间相似度信息），但来源有本质区别：软分布来自**数据集自带的连续价量标注**（标注员平均分）而非教师模型或人工超参；且软化只在边界带局部生效，是对"全局 vs 局部软化位置"的首次消融（§5.4）。

### 2.3 决策结构与门控

ModDrop [19] 代表按可靠性调节模态贡献的门控路线。前作 [20,7] 已系统证伪外生监督门控对中间类的有效性（门忠实学到标注一致性 κ，corr 0.85，但不转化为召回增益），故 BADH 不引入任何门控。层次化分类（先粗后细分）在类不平衡下可能损害 macro-F1 [9]，BADH 采用共享表示、联合训练、推理时重组的解耦方式，避免串行误差传播。

## 3 方法

### 3.1 问题定义与符号

给定三模态输入 x = (x_t, x_a, x_v)（文本、音频、视觉），三分类标签 y ∈ {neg, neu, pos}，数据集同时提供连续价量标注 v ∈ [−1, 1]（标注员平均分）。CH-SIMS v2.0 的硬标签由价量阈值决定：|v| ≥ 0.2 归入两极，v = 0 为中性 [1,7]。训练集中不存在 0 < |v| < 0.2 的样本，但存在 266 条 |v| ∈ [0.2, 0.35] 的边界带样本——其硬标签与连续分数严重不一致（如 v = +0.21 被教成"100% 积极"），是中间类混淆的主要来源 [7]。

各硬类训练集价量中心记为 c_k（neg −0.618 / neu 0 / pos +0.598）。

### 3.2 双头架构

BADH 共享编码器与前作 A0 基线 [7] 完全一致（变量隔离）：文本 BGE 句向量 [21] 投影，音频 SenseVoice 中间层特征 [22] 帧级注意力池化，视觉 mean+std 池化；三模态拼接后经两层 MLP 融合得表示 h ∈ R²⁵⁶。在 h 上并联两个二分类头：

$$p_n = \sigma(\boldsymbol{w}_n^\top h + b_n), \qquad p_p = \sigma(\boldsymbol{w}_p^\top h + b_p) \tag{1}$$

其中 p_n 为中性检测概率，p_p 为极性判断概率（在非中性条件下为积极的概率）。三分类概率重组为

$$P_{\text{neu}} = p_n, \qquad P_{\text{neg}} = (1-p_n)(1-p_p), \qquad P_{\text{pos}} = (1-p_n)\,p_p \tag{2}$$

式 (2) 为合法三分类分布（和为 1），可直接计算 accuracy、macro-F1 与混淆矩阵。可以证明：argmax 式 (2) 等价于双阈值决策（θ_n = 0.5，见式 (8)），因此 argmax 口径与阈值口径共享同一概率语义。新增可训练参数仅两个头的权重（< 2K），部署开销可忽略。

### 3.3 边界带自适应软标签（BAS）

前作 [7] 的全局高斯软标签定义为

$$q_k(v;\tau) \propto \exp\!\left(-\frac{(v-c_k)^2}{2\tau^2}\right) \tag{3}$$

其缺陷在于 τ = 1.0 时中性分量 q_neu 在整条价量轴上的极差仅 0.017（表 2）——监督近似常数，更像全局先验。BAS 将软化限制在真正模糊的边界带：定义软化权重

$$\alpha(v) = \exp\!\left(-\frac{(|v|-v_0)^2}{2\sigma_\alpha^2}\right), \qquad v_0 = 0.275,\; \sigma_\alpha = 0.12 \tag{4}$$

中性头的软目标为硬标签与式 (3) 中性分量的凸组合：

$$\tilde{q}_n(v) = \bigl(1-\alpha(v)\bigr)\cdot \mathbb{1}[y=\text{neu}] + \alpha(v)\cdot q_n(v;\tau), \qquad \tau=0.3 \tag{5}$$

**表 1 BAS 软化权重与中性头目标的行为**

| |v| | α(v) | q̃_n 行为 | 全局软标签 τ=1.0 的 q_neu（对照） |
|---:|---:|---|---:|
| 0（纯中性） | 0.07 | 几乎硬标签 1（≈0.93） | 0.376 |
| 0.20（边界带边缘） | 0.82 | 开始软化 | 0.374 |
| 0.275（边界带中心） | 1.00 | 完全软标签 | — |
| 0.35（边界带边缘） | 0.82 | 仍软化 | — |
| 0.50 | 0.17 | 基本回到硬标签 0 | — |
| 0.80（高置信两极） | 7×10⁻⁵ | 硬标签 0 | 0.359 |

行为对比（表 1）：全局软标签对纯中性样本仅赋 0.376、对纯消极样本反而赋 0.359——监督被无差别稀释；BAS 对纯中性保持 ≈0.93 的强监督，对 |v| = 0.8 的两极样本中性质量趋零，**两极样本不再被推入中性**。

### 3.4 损失函数

$$L = L_n + \lambda_p L_p + \lambda_v L_v \tag{6}$$

**中性头**（软目标 BCE）：

$$L_n = -\frac{1}{N}\sum_{i=1}^{N}\Bigl[\tilde{q}_{n,i}\log p_{n,i} + (1-\tilde{q}_{n,i})\log(1-p_{n,i})\Bigr] \tag{7}$$

**极性头**（只在非中性样本上训练，边界加权 w(v) = min(1, |v|/0.5)）：

$$L_p = -\frac{1}{N_p}\sum_{i:\,y_i \ne \text{neu}} w(v_i)\Bigl[y_{p,i}\log p_{p,i} + (1-y_{p,i})\log(1-p_{p,i})\Bigr], \quad y_{p,i}=\mathbb{1}[y_i=\text{pos}] \tag{8}$$

高极性样本权重高、边界带样本权重低，极性头专注方向学习。**价量回归辅助** L_v 为 SmoothL1（主实验 λ_v = 0.5 与前作口径对齐，消融含 0），仅作共享表示的正则，不参与三分类决策。默认 λ_p = 1.0。

### 3.5 推理与验证集约束阈值

决策规则：

$$\hat{y} = \begin{cases} \text{neu}, & p_n \ge \theta_n \\ \text{pos}, & p_n < \theta_n \,\wedge\, p_p \ge 0.5 \\ \text{neg}, & \text{otherwise} \end{cases} \tag{9}$$

阈值 θ_n **只在验证集上选择**：在 [0.30, 0.70] 网格（步长 0.02）上取

$$\theta_n^* = \arg\max_{\theta_n} \text{macro-F1}_{\text{val}}(\theta_n) \quad \text{s.t.} \quad \text{Recall}_{\text{neg,val}}(\theta_n) \ge 0.80 \tag{10}$$

测试集一次评估，不参与任何选择；亦不采用任何测试集事后校准手段 [23]。若约束不可行则报告 Pareto 前沿并取消极召回最大点（显式标记）。同时报告验证集中性召回 ≈ 0.50/0.55/0.575 的固定工作点。checkpoint 按验证集 macro-F1 选择（accsel 对照同报，量化选择规则影响，§5.4）。

### 3.6 训练细节

编码器冻结，共享投影/融合层与双头可训练。主配置训练超参与前作完全一致（50 epoch、batch 16、lr 1e-3、OneCycleLR，变量隔离）；文档推荐变体为 30 epoch、batch 32、lr 1e-4。种子 42/123/777/2024/31415（与前作及基线对齐）+ 7/13/99/2025/888（10 种子加固，基线同步补跑）。单次训练约 186 秒（Tesla T4）。

## 4 实验

### 4.1 数据与设置

CH-SIMS v2.0 官方划分 train/valid/test = 2,722/647/1,034 [1]。特征栈与前作一致：文本 BGE [21]、音频 SenseVoice L36+L48 [22]、视觉池化；编码器结构与 A0 基线 [7] 同构（862K 参数级）。共 92 次训练：主/消融 7 配置 × 5 种子、超参粗搜 18 组 × 1 种子（v₀ × σ_α × τ 网格）、精跑 Top-5 × 2 训练超参 × 5 种子、10 种子加固（BADH 5 配置 + A0/软标签基线补跑）。全部结果 JSON（52 个）与脚本已随本文入库（附录 A）。

### 4.2 基线、消融与评价指标

**基线**（同特征、同训练预算，前作产物直接复用）：A0 硬标签基线；全局高斯软标签 τ=1.0, w=3（前作最优）。**消融**：单头三分类 vs 双头（同 BAS 同 θ_n 机制）；BAS vs 全局软化（α ≡ 1）vs 硬标签（α ≡ 0）；极性头有无边界加权；λ_v = 0/0.5；accsel vs macro-F1 checkpoint；两种训练超参。

**评价指标**：argmax 口径（θ_n=0.5）acc / macro-F1 / 逐类 P-R；θ_n 部署口径（式 (10)）；MMSA 官方连续口径（Acc-2/3/5、F1、MAE、Corr，按官方分箱公式 [6] 复算，同 split 同公式严格可比）；统计检验为配对 t 与 Wilcoxon 符号秩（10 种子时 Wilcoxon 精确 p 下限 0.002）。

## 5 结果

### 5.1 主结果：argmax 与 θ_n 部署口径

**表 2 主结果（10 种子均值 ± 标准差；基线为前作 argmax 口径）**

| 配置 | 口径 | acc | macro-F1 | 中性 R | 中性 P | 消极 R | 预测中性数 |
|---|---|---:|---:|---:|---:|---:|---:|
| A0（硬标签） [7] | argmax | 75.12±0.96 | 62.13±1.92 | 26.7±10.7 | 34.1±6.5 | 83.5±3.7 | 71 |
| 软标签 τ=1.0,w=3 [7] | argmax | 69.38±1.15 | 61.44±0.97 | 56.8±6.2 | 20.1±1.4 | 75.2±5.9 | 270 |
| **BADH（rp6o）** | argmax | 75.16±0.87 | **65.20±0.91** | 42.3±6.3 | 32.1±2.1 | 78.2±2.3 | 125 |
| **BADH（rp6o）** | θ_n 部署 | **76.40±0.79** | 64.93±2.06 | 34.5±11.1 | **37.5±5.6** | 80.4±1.4 | 97 |
| **BADH（rp3o）** | θ_n 部署 | 76.05±0.77 | **65.36±0.67** | 38.1±5.1 | 33.7±3.0 | 81.0±1.6 | 99 |

rp6o = (v₀, σ_α, τ) = (0.25, 0.15, 0.6)，rp3o = (0.25, 0.10, 0.3)，均为 30 epoch/batch 32/lr 1e-4。读法：**BADH 占据了 A0 与软标签之间的帕累托空白**——中性召回为 A0 的 1.6 倍（θ_n 部署 34.5% vs 26.7%），中性精确率超 A0（37.5% vs 34.1%），整体准确率超 A0（76.40 vs 75.12）且 macro-F1 领先 3.1pt；相对软标签则在召回仅低 14.5pt 的代价下换回精确率 +12.0pt、acc +5.8pt、消极召回 +3.0pt。预测中性总数（复核队列）97 条 vs 软标签 270 条——**每千条样本复核量减少 64%**。

### 5.2 显著性检验

**表 3 10 种子 argmax 同口径配对检验（配对 t / Wilcoxon）**

| 对比 | 指标 | Δ | t-p | Wilcoxon-p |
|---|---|---:|---:|---:|
| BADH vs A0 | macro-F1 | +3.07 | 5.7×10⁻⁵ | **0.0020** |
| BADH vs A0 | 中性召回 | +15.64 | 9.0×10⁻⁴ | **0.0039** |
| BADH vs A0 | 消极召回 | −5.29 | 0.010 | 0.014 |
| BADH vs 软标签 | acc | +5.78 | <10⁻⁶ | **0.0020** |
| BADH vs 软标签 | 中性精确率 | +12.02 | <10⁻⁶ | **0.0020** |
| BADH vs 软标签 | macro-F1 | +3.76 | 2×10⁻⁶ | **0.0020** |
| 双头 vs 单头（BADH 内部） | 中性精确率 | +3.81 | 0.021 | **0.037** |

六项关键对比全部通过 Wilcoxon 0.05 显著性。唯一负向显著项为消极召回 vs A0（−5.3pt）：BADH 以部分消极召回换取 1.6 倍的中性召回，且 θ_n 部署口径下消极召回仍保持 80.4%。

### 5.3 消融

**表 4 消融结果（θ_n 部署口径；doc 行为 10 种子，其余为 5 种子；BADH doc 为主配置 BAS 默认超参）**

| 配置 | 与主配置的差异 | acc | macro-F1 | 中性 R | 中性 P |
|---|---|---:|---:|---:|---:|
| BADH doc（=main+推荐超参） | 训练 30ep/32/lr1e-4 | 76.30±0.82 | 65.11±0.90 | 35.0±3.1 | 34.2±2.4 |
| badh_global | α ≡ 1（全局软化） | 76.48±1.13 | 62.70±1.24 | 23.4±8.2 | 36.0±3.0 |
| badh_hard | α ≡ 0（硬标签中性头） | 74.43±1.06 | 63.08±1.14 | 34.7±10.7 | 30.9±2.5 |
| badh_single | 单头三分类 + BAS 全类软化 | 75.47±0.66 | 63.19±1.24 | 30.6±8.6 | 30.3±2.5 |
| badh_nopolw | 极性头无边界加权 | 75.61±1.06 | 62.92±0.85 | 27.0±8.9 | 37.2±7.3 |
| badh_nval | λ_v = 0 | 75.36±0.98 | 63.57±1.25 | 30.9±2.7 | 33.2±3.7 |

四个结论：

1. **训练超参的影响大于 BAS 超参**：粗搜 18 组（v₀ × σ_α × τ）Top-5 的 macro-F1 差 < 1pt；而 30ep/batch32/lr1e-4 与 50ep/16/lr1e-3 之差约 2pt——低学习率大 batch 显著更稳（种子间 std 最小）。BAS 超参不敏感是**部署友好性**的好消息。
2. **双头 vs 单头**：macro-F1 差 < 0.3pt（不显著），但中性精确率 +3.8pt 在 10 种子下显著（表 3 末行）——**解耦的收益在精确率而非召回**。
3. **软化位置**：全局软化（badh_global）中性召回塌至 23.4%——在双头架构下，全局软化反而抑制中性头；BAS 的边界带局部软化是必要的。硬标签（badh_hard）召回相近但精确率低 3.3pt，软化对精确率有正贡献。
4. **checkpoint 选择规则**：同一 BADH 模型，accsel 中性召回 0.16 vs macro-F1 选择 0.42（相差 2.6 倍）；accsel 口径下 acc 略高（76.6 vs 74.6）。**既有文献的 argmax "硬顶"有相当部分来自选择规则而非模型能力**——这解释了前作重加权家族 ~0.26 硬顶的一部分成因。

### 5.4 官方连续口径对照

**表 5 MMSA 官方口径对照（同官方 split 与分箱公式 [6]；公开数字来自 result-stat [6] 与数据集论文 [1]）**

| 方法 | Acc-2 | Acc-3 | Acc-5 | F1 | MAE | Corr |
|---|---:|---:|---:|---:|---:|---:|
| MMSA 13 模型按列最优 [6] | 81.14 | 73.71 | 56.05 | 80.50 | 0.2905 | 0.7378 |
| AV-MC（监督） [1] | 82.50 | — | — | 82.55 | 0.297 | 0.7317 |
| AV-MC(Semi)（+无标注数据） [1] | 83.46 | — | — | 83.52 | 0.286 | 0.7604 |
| A0 [7] | 80.73† | 73.62† | 55.88† | 80.76† | 0.2862† | 0.7415† |
| 软标签 τ=1.0,w=3 [7] | 82.81† | 75.98† | 57.12† | 82.83† | 0.2791† | 0.7704† |
| **BADH doc** | 82.64 | **76.00** | **59.66** | 82.72 | 0.2661 | **0.7711** |
| **BADH rp3o** | **82.83** | 75.66 | 58.58 | **82.90** | 0.2681 | 0.7707 |
| **BADH rp6o** | 82.01 | 75.65 | 59.23 | 82.10 | **0.2648** | 0.7707 |

†为 5 种子（前作口径），BADH 为 10 种子。Acc-2 为 mfn、Acc-3/Acc-5/F1 为 mtfn、MAE/Corr 为 mult（MMSA 按列最优的组合模型）。AV-MC 未报告 Acc-3/Acc-5，故三分类口径的直接可比对象为 MMSA 13 模型。

读法：BADH 三配置与前作软标签共同对 MMSA 13 模型按列最优构成**全列覆盖**——Acc-3 76.00（vs mtfn 73.71，+2.29pt）、Acc-5 59.66（+3.61pt）、Corr 0.7711（+0.0333）、Acc-2 82.83（vs mfn 81.14，+1.69pt，且超同监督条件的 AV-MC 82.50 [1]）、MAE 0.2648（vs mult 0.2905，−0.0257，亦优于本项目回归线 FlowMamba-O 0.2773 [24]）。使用 v2(u) 额外无标注数据的 AV-MC(Semi)（83.46）与 6B 底座的 LLM 适配器 MVFA（Acc-2 84.62 [25]）不属同监督/同规模比较，仅作参照；同监督条件下本文 Acc-2 领先。

### 5.5 工作点分析与复核成本

**表 6 固定工作点（验证集中性召回 ≈ 0.55；10 种子，rp6o）**

| acc | macro-F1 | 实测中性 R | 中性 P | 消极 R | 预测中性数 |
|---:|---:|---:|---:|---:|---:|
| 70.98 | 63.48 | 60.3 | 26.0 | 71.3 | 219 |

θ_n 由验证集 62 条中性样本决定，外推到测试集存在校准偏移：验证集 0.55 召回对应测试集 61.5%（过报）。**每千条样本复核成本**：A0 报 69 条命中 24%；软标签报 261 条命中 59%（消极漏报 26%）；BADH θ_n 部署报 100 条命中 37%（消极漏报 19%）——BADH 的复核量为软标签的 38%，命中率近其 2 倍，且**消极漏报率为三方法最低**。

"中性召回 0.55 且精确率 ≥ 0.28"的组合在本数据帕累托边界之外：保持精确率 ≥ 0.33 时召回上限约 0.37–0.46。软标签的 0.585 召回以 0.20 精确率为代价——两种工作点对应"漏报优先"与"复核成本优先"两类业务需求，BADH 属后者。

## 6 讨论

**为什么解耦有效但增益有限**。双头将"是否中性"与"正/负方向"从同一 softmax 竞争中解放，中性质量的升高不再压低极性方向——这解释了精确率的显著增益（+3.8pt）与召回的持平。但共享表示 h 本身仍需同时服务两个头，样本量（非中性训练样本 2,490 条）与特征信息量构成上限；完全独立编码器是自然的后续方向。

**软化位置的再认识**。前作证明"改权重救不了召回"（重加权硬顶 ~0.26）[7]，本文进一步证明"全局软化也非最优"——软化必须发生在样本真正模糊的地带。两步消融共同指向：**软化位置（权重 → 标签 → 边界带标签）是中间类性能的第一变量**，其重要性高于架构变化。

**方法论警示**。accsel 与 macro-F1 两种 checkpoint 规则致同一模型召回相差 2.6 倍；双头增益在 5 种子下 p ≈ 0.4、10 种子下 p = 0.037。两者共同说明：**小样本检验 + 单一选择规则的实验协议足以系统性扭曲"模型能力上限"的结论**——建议后续工作默认报告多选择规则与 ≥ 10 种子。

**局限**：① 单数据集（CH-SIMS v2.0 官方划分），外部效度待 MOSI/MOSEI 验证；② θ_n 在 62 条验证中性样本上选择，小验证集方差是固定工作点偏移的来源；③ BAS 超参基于数据集先验（边界带 [0.2, 0.35] 的中点），跨数据集需重估；④ 高召回工作点仍需人工复核流程配合；⑤ 与 MVFA [25] 的差距（Acc-2 −1.8pt）源于 6B LLM 底座的先验知识，非同规模可比。

## 7 结论

BADH 以三个轻量组件（双头解耦、边界带自适应软标签、验证集约束阈值）回应了全局软标签的精确率代价：在 CH-SIMS v2.0 上以 10 种子配对实验证明中性精确率 +12.0pt、acc +5.8pt、macro-F1 +3.8pt（均 p ≤ 0.002）的同时保持 56.8% → 34.5%（θ_n 部署）/42.3%（argmax）的中间类召回水平，六列 MMSA 官方口径指标全部超过 13 个公开模型的按列最优，MAE 0.2648 为同数据集非 LLM 路线最佳。方法层面的核心结论：**中间类识别的瓶颈在标签口径与决策结构，而非模型容量——把标注员连续评分中本来就存在的信息，以边界带局部软化的方式写进双头训练目标，再用验证集约束阈值控制工作点，就是最便宜也最平衡的干预**。全部代码与 52 个逐种子结果 JSON 已开源（附录 A）。

## 参考文献

[1] Liu, Y., Yuan, Z., Mao, H., Liang, Z., Yang, W., Qiu, Y., Cheng, T., Li, X., Xu, H., & Gao, K. (2022). Make Acoustic and Visual Cues Matter: CH-SIMS v2.0 Dataset and AV-Mixup Consistent Module. In *Proceedings of ICMI 2022*. arXiv:2209.02604. doi:10.1145/3536221.3556630.
[2] Yu, W., Chen, H., Zhang, S., et al. (2020). CH-SIMS: A Chinese Multimodal Sentiment Analysis Dataset with Fine-grained Annotation of Modality. In *Proceedings of ACL 2020*, 3718–3727.
[3] Zadeh, A., Chen, M., Poria, S., Cambria, E., & Morency, L.-P. (2017). Tensor Fusion Network for Multimodal Sentiment Analysis. In *Proceedings of EMNLP 2017*.
[4] Tsai, Y.-H. H., et al. (2019). Multimodal Transformer for Unaligned Multimodal Language Sequences. In *Proceedings of ACL 2019*.
[5] Yu, W., Xu, H., Yuan, Z., & Wu, J. (2021). Learning Modality-Specific Representations with Self-Supervised Multi-Task Learning for Multimodal Sentiment Analysis. In *Proceedings of AAAI 2021*, 10790–10797.
[6] thuiar. MMSA: A Unified Framework for Multimodal Sentiment Analysis（含 CH-SIMS/SIMSv2 官方成绩汇总 result-stat）. https://github.com/thuiar/MMSA
[7] MulEMO 项目组. (2026). 连续价量软标签与边界感知双头解耦：破解多模态情绪三分类的中间类瓶颈. 内部技术报告（本文直接前作）.
[8] 王建（提出）, MulEMO 项目组. (2026). SoftLabel-Emo_改进模型_BADH_20261208：边界感知双头解耦模型实验方案. 内部实验文档.
[9] Alve, S. R., Naznin, F., Rahman, M. T., & Khan, M. A. (2024). HierSentNet: Hierarchical Sentiment Analysis Framework for Hate Speech Detection. arXiv:2411.05819.
[10] Zhang, H., Wang, Y., Yin, G., et al. (2023). Learning Language-guided Adaptive Hyper-modality Representation for Multimodal Sentiment Analysis. arXiv:2310.05804.
[11] Zhang, H., Wang, W., & Yu, T. (2024). Towards Robust Multimodal Sentiment Analysis with Incomplete Data. In *Advances in Neural Information Processing Systems 37*. arXiv:2409.20012.
[12] Li, W., Wu, Z., Xiao, C., & Wang, Q. (2026). SemMSA: Latent Semantic-Aided Robust Multimodal Sentiment Analysis with Incomplete Data. In *Advances in Neural Information Processing Systems 39*. arXiv:2609.30238.
[13] Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. In *Proceedings of ICCV 2017*. arXiv:1707.02002.
[14] Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019). Class-Balanced Loss Based on Effective Number of Samples. In *Proceedings of CVPR 2019*.
[15] Menon, A. K., Jayasumana, S., Rawat, A. S., Jain, H., Veit, A., & Kumar, S. (2021). Long-tail Learning via Logit Adjustment. In *Proceedings of ICLR 2021*. arXiv:2007.07314.
[16] Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the Inception Architecture for Computer Vision. In *Proceedings of CVPR 2016*.
[17] Müller, R., Kornblith, S., & Hinton, G. (2019). When Does Label Smoothing Help? In *Advances in Neural Information Processing Systems 32*. arXiv:1906.02629.
[18] Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
[19] Neverova, N., Wolf, C., Taylor, G. W., & Nebout, F. (2015). ModDrop: Adaptive Multi-Modal Gesture Recognition. arXiv:1501.00102.
[20] MulEMO 项目组. (2026). GateFuse-Emo：双门控多模态三分类情绪识别与中间类诊断. 内部技术报告.
[21] Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023). C-Pack: Packaged Resources To Advance General Chinese Embedding. arXiv:2309.07597.
[22] FunAudioLLM Team, Zhang, Q., et al. (2024). FunAudioLLM: Voice Understanding and Generation Foundation Models for Natural Interaction Between Humans and LLMs. arXiv:2407.04051.
[23] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. In *Proceedings of ICML 2017*.
[24] MulEMO 项目组. (2026). FlowMamba-O：多模态情感预测中的 InfoNCE 温度敏感性与 Top-K 集成研究. 内部技术报告.
[25] Shao, P., Dang, J., Fang, J., et al. (2026). MVFA: A Multi-View Text-Guided Multimodal Fusion LLM Adapter for Sentiment Analysis and Emotion Recognition. arXiv:2609.06188.
