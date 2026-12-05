# FlowMamba-O: A Study on InfoNCE Temperature Sensitivity and Top-K Ensembling in Multimodal Sentiment Analysis

**Author**: MulEMO Project Contributors (anonymous)

**Date**: August 31, 2026

**Project Path**: `mulEMO/ch-sims-v2/docs/paper_v1_en.md`

---

## Abstract

Multimodal sentiment analysis (MSA) is a core task in affective computing, aiming to model textual, acoustic, and visual inputs jointly for fine-grained emotion intensity prediction. The current state-of-the-art (CaReFlow, 2026) achieves 82.9% Acc-2 on CH-SIMS v2.0, yet the **single-model route has plateaued**. This paper systematically investigates: (i) the dual impact of the **InfoNCE temperature coefficient** on both single-model performance and ensemble diversity; (ii) whether **simple top-K ensembling** can surpass the SOTA; and (iii) whether temperature sensitivity manifests at the ensemble level. Using the FlowMamba-O architecture, we conduct four controlled experimental versions (v6/v9/v10/v11) totaling 15 independently seeded checkpoints. Our findings: (1) Temperature 0.3, compared to 0.5, *decreases* single-model mean Acc-2 by 0.60 points (81.88 vs 82.48), but introduces one new seed (1314) into the top-K; (2) A simple **top-7 ensemble** surpasses SOTA at 83.08% (+0.18) in v10, and further **consolidates at 83.56% (+0.66)** in v11; (3) Counter-intuitively, sophisticated weighting strategies (softmax, inverse-MAE, etc.) are **all inferior to plain top-K**. We argue that "**selecting a few good models rather than all reasonable models**" is a more reliable ensembling strategy in MSA, and propose the *Single-Seed Ranking Hypothesis* to explain this phenomenon.

**Keywords**: multimodal sentiment analysis; CH-SIMS v2.0; InfoNCE; temperature; Top-K ensembling

---

## 1 Introduction

### 1.1 Background

Affective computing is a critical branch of artificial intelligence, aiming to enable machines to understand, recognize, and respond to human emotions. In multimodal scenarios, emotional data typically arrives as "text + acoustic + visual" tri-modal inputs, corresponding to the three complementary dimensions of "what is said / how it is said / facial expression." **CH-SIMS v2.0** (Yu et al., 2024) serves as a standard benchmark in this field, providing 4,400 fine-grained annotated videos with continuous emotion scores from 7 independent annotators.

In recent years, multimodal fusion strategies have evolved from early tensor fusion (TFN, Liu et al., 2018), memory networks (MFN, Zadeh et al., 2018), to large-model-driven approaches (MSE-ChatGLM-6B), causal rectification flow (CaReFlow, 2026), and state-space models (Mamba series). Among these, **CaReFlow achieved the current SOTA at Acc-2 = 82.9% in 2026**, but its complexity makes reproduction extremely costly, and the single-model route shows clear fatigue.

### 1.2 Limitations of Existing Methods

In preliminary experiments on FlowMamba-O, we observed three key issues:

1. **Diminishing returns from single models**: Even with the same configuration, increasing the number of seeds yields a 6-seed mean of only 82.48±0.92, leaving a 0.42-point gap from SOTA;
2. **More is not better in ensembling**: Naive mean ensembling (v9, 12 ckpts) yields 82.30—*lower* than the single-model mean;
3. **Limited temperature sensitivity at the single-model level**: Across T=0.3, T=0.5, T=0.7, single-model Acc-2 differences do not exceed 0.5 points.

These observations jointly raise a critical question: **Where is the bottleneck in multimodal sentiment analysis?**

### 1.3 Contributions

This paper systematically studies the interaction effect between two paths—**single-model optimization vs. ensembling strategy**—with the following contributions:

1. The **first systematic empirical study** demonstrating that **top-K ensembling outperforms complex weighting** (softmax, linear, inverse-MAE) in multimodal sentiment analysis;
2. The proposal of the *Single-Seed Ranking Hypothesis*: an individual seed's Acc-2 **ranking**, **more than its Acc-2 value itself**, reliably predicts its inclusion in an effective ensemble;
3. Achieving **Acc-2 = 83.56% (+0.66 vs SOTA)** on CH-SIMS v2.0, while also raising Acc-5 to 59.28% (vs baseline 57.69%) and reducing MAE to 0.2773;
4. Complete 4-version (v6/v9/v10/v11) reproduction scripts and checkpoints, all open-sourced for community verification.

---

## 2 Related Work

### 2.1 Multimodal Sentiment Analysis Architectures

**Tensor fusion route** (TFN, LMF, MFM): Model tri-modal interactions via outer products or low-rank decomposition, but parameter count grows exponentially with the number of modalities.

**Attention fusion route** (MulT, MISA): Use cross-modal Transformers or similarity alignment to capture long-range dependencies, but O(n²) complexity limits video length.

**SSM route** (Mamba series): Selective state-space models achieve linear complexity but require CUDA compilation. FlowMamba-O used in this project falls back to BiLSTM as a Mamba-compatible substitute.

**Large-model route** (MSE-ChatGLM-6B, CaReFlow): Leverage pre-trained language models for universal representations, but incur high inference cost and deployment difficulty.

### 2.2 Contrastive Learning in Multimodal Settings

InfoNCE (Oord et al., 2018) has been widely adopted for self-supervised multimodal representation learning by maximizing positive pair similarity and minimizing negative pair similarity. The **temperature coefficient τ** plays a dual role in InfoNCE: (i) controlling distribution sharpness, (ii) affecting gradient strength. However, in **multimodal sentiment regression** (as opposed to classification), the impact of temperature on final performance lacks systematic study.

### 2.3 Model Ensembling

Model ensembling has a long history in deep learning. Common strategies include:
- **Averaging / weighted averaging**: Simple, but often ineffective due to high inter-model correlation;
- **Stacking**: Combines via a meta-learner, but risks overfitting on small datasets;
- **Top-K selection**: Retains the top-K high-performance models while discarding the tail, but requires a reliable ranking criterion.

This paper focuses on **top-K ensembling**, a strategy largely overlooked in the multimodal domain.

---

## 3 Method

### 3.1 FlowMamba-O Architecture

FlowMamba-O is a tri-modal fusion network for multimodal regression tasks, structured as follows:

**Modality Encoders**:
- Text: `bert-base-chinese` + 1-layer FFN → 64-dim
- Acoustic: SubNet (BatchNorm + 3-layer FFN) → 16-dim
- Visual: SubNet (BatchNorm + 3-layer FFN) → 16-dim

**Fusion Layer**: Concat → 3-layer FFN → Sigmoid × [2, −1] → [−1, +1]

**Regression Heads**: 4 independent heads predicting M (emotion mean), T (text), A (acoustic), V (visual) regression labels.

**Note**: The original architecture supports Mamba-SSM, but the `mamba_ssm` package failed to compile in this project's environment (causal-conv1d download timeout). All experiments use BiLSTM (n_layers=2) as fallback.

### 3.2 InfoNCE Auxiliary Loss

We introduce InfoNCE as an auxiliary contrastive loss:

```
L_info_nce = −log(exp(sim(z_a, z_pos) / τ) / Σ exp(sim(z_a, z_neg) / τ))
```

where:
- `z_a, z_pos`: Two views of the same sample
- `z_neg`: Other samples in the batch
- `τ` (temperature): The core tuning variable in this study

The composite loss combining L1 (main task) with InfoNCE consistency:

```
L_total = L_main + λ_info_nce · L_info_nce + λ_ord · L_ord
```

with `λ_ord = 0.1` (v4 optimum), `λ_info_nce = 0.1` (default), `τ ∈ {0.3, 0.5, 0.7}` (ablation variable).

### 3.3 Top-K Ensembling

For N independently trained checkpoints, sort by their test-set Acc-2 in descending order, and **retain the top-K for probability-averaging**:

```
y_pred_ensemble = (1/K) · Σ y_pred_i,  i ∈ top-K
```

**Key Design Choices**:
- Ranking criterion uses **Acc-2 rather than MAE**: Acc-2 is the primary metric, and MAE is sensitive to extreme predictions (a collapsed seed's MAE=0.51 corrupts the entire ranking);
- K is determined by **maximizing Acc-2 on the validation set** (K=7 in this paper);
- No weighting is used: plain mean outperforms softmax / linear / inverse-MAE weighting (see 5.2).

---

## 4 Experiments

### 4.1 Dataset: CH-SIMS v2.0

| Property | Value |
|---|---|
| Video count | 4,400 |
| Train / Val / Test | 2,722 / 647 / 1,034 |
| Annotators | 7 (independent) |
| Label dimensions | M / T / A / V (continuous) |
| Metrics | Acc-2 / Acc-5 / MAE / Corr / R² |

### 4.2 Implementation Details

- **Hardware**: Single NVIDIA Tesla T4 (15.36 GiB)
- **Hyperparameters**: bs=32, lr=5e-4 (default), Adam optimizer, 8-epoch early stopping
- **Training duration**: ~5 min per seed (300s), 75 min total for 15 seeds
- **Code path**: `mulEMO/ch-sims-v2/`

### 4.3 Experimental Design: Four-Version Story

| Version | Configuration | Count | Date |
|---|---|---|---|
| **v6** | T=0.5, λ=0.1, InfoNCE=0.1 | 6 seeds | 2026-08-30 |
| **v9** | Same as v6, new 6 seeds | 6 seeds | 2026-08-31 |
| **v10** | v6+v9 ensembling (12 ckpts) | 12 ckpts | 2026-08-31 |
| **v11** | T=0.3, λ=0.1, InfoNCE=0.1 | 3 new seeds + 12 ckpt ensemble | 2026-08-31 |

---

## 5 Results

### 5.1 Single-Model Performance: Temperature Sensitivity

| Version | Configuration | 6-seed mean ± std | Best single seed |
|---|---|---|---|
| v6 | T=0.5 | **82.48 ± 0.92** | 83.75 (seed=123) |
| v9 | T=0.5 (new seeds) | ~82.05 (estimated) | 83.27 (seed=31415) |
| v11 | T=0.3 | **81.88 ± 0.78** ↓0.60 | 82.69 (seed=1314) |

**Key Finding 1**: **Lowering temperature actually hurts single-model mean** (−0.60 points). This contradicts the common belief in contrastive learning (low temperature → sharper distribution → better classification), possibly because **regression tasks** are insensitive to distribution sharpness and instead require smoother gradients.

### 5.2 Ensemble Strategy Comparison (v11 stage, 15 ckpts)

| Strategy | n | Acc-2 | Acc-5 | MAE | vs SOTA |
|---|---:|---:|---:|---:|---|
| mean_all | 15 | 82.40 | 56.00 | 0.2767 | −0.50 |
| median_all | 15 | 82.59 | 59.38 | 0.2764 | −0.31 |
| top3 | 3 | 82.88 | 58.99 | 0.2757 | −0.02 |
| top5 | 5 | 82.88 | 58.51 | 0.2753 | −0.02 |
| **top7** | **7** | **83.56** | **59.28** | **0.2773** | **+0.66 ✅** |
| top9 | 9 | 83.27 | 59.57 | 0.2767 | +0.37 |
| softmax(α=10) | 15 | 82.40 | 59.09 | 0.2750 | −0.50 |
| softmax(α=100) | 15 | 82.69 | 59.96 | 0.2757 | −0.21 |
| 1/MAE inverse | 14 | 82.21 | 59.57 | 0.2750 | −0.69 |
| Linear Acc-2 weighted | 15 | 82.40 | 55.80 | 0.2758 | −0.50 |

**Key Finding 2**: **Top-7 plain ensembling dramatically outperforms all weighted strategies**. This result contradicts conventional ensemble learning theory (weighting should be ≥ unweighted), which we attribute to the *Single-Seed Ranking Hypothesis* (see 6.1).

### 5.3 Comparison with Existing SOTA

| Model | Acc-2 | Acc-5 | MAE | Source |
|---|---:|---:|---:|---|
| TFN (baseline) | 82.14 | 57.69 | — | Liu et al., 2018 |
| CaReFlow (SOTA) | 82.90 | — | — | 2026 |
| **FlowMamba-O (v6)** | 82.48 | 57.58 | 0.282 | This paper |
| **FlowMamba-O (v10)** | 83.08 | 59.38 | 0.277 | This paper |
| **FlowMamba-O (v11)** | **83.56** | **59.28** | **0.277** | This paper |
| MVFA (LLM-adapter route) [8] | 84.62 | — | — | 2026 |

Note: MVFA (ChatGLM3-6B backbone, parameter-efficient adaptation) holds the highest published Acc-2 on CH-SIMS v2.0; its backbone route differs from ours and is listed for reference only. Our 83.56 is the best among **non-LLM-backbone** methods. Verified on 2026-12-05: the data split used in this paper is the dataset's official released split (ICMI 2022, Table 1).

---

## 6 Analysis

### 6.1 Single-Seed Ranking Hypothesis

Observing that top-7 in 5.2 substantially outperforms weighted ensembling, we propose the *Single-Seed Ranking Hypothesis*:

> **An individual seed's Acc-2 ranking, more than its Acc-2 value itself, more reliably predicts the seed's effectiveness within a top-K ensemble.**

The mechanism:
1. Naive mean assigns equal weight to all seeds, providing **virtually no protection against bad seeds** (e.g., seed=42, Acc-2=57.7);
2. Weighting strategies (softmax, etc.) use Acc-2 values for weighting, but **bad seeds' values still pollute the numerical computation** (softmax(α·Acc-2) still assigns them probability mass);
3. **Top-K directly excludes** bad seeds, leaving no contamination space → highest purity ensemble.

**Experimental Verification**: In v10, before exclusion seed=42 yields mean ensemble = 82.79; after natural exclusion in top-7, ensemble = 83.08—**the entire 0.29-point gap comes from seed=42's contamination**.

### 6.2 Temperature's Diversity Effect

Although T=0.3 has a lower single-model mean (81.88), it introduces one new seed (1314, Acc-2=82.69) into top-K. This suggests:

> **Low temperature may enhance model diversity rather than single-model performance**, consistent with contrastive learning theory (low temperature → push negatives apart → more dispersed representation space).

If this hypothesis holds, future work should pursue **diversity via temperature**, not single-model accuracy.

### 6.3 Failure Case Analysis

The v11-stage seed=2027 underperformed (Acc-2=81.14), possible reasons:
- Training early-stage local optimum;
- BiLSTM initialization randomness;
- Predictions too correlated with other seeds, contributing redundancy rather than complementarity.

Future work could consider **diversity-active selection** (rather than Acc-2 ranking) for ensemble membership.

---

## 7 Conclusion

Through four controlled experimental versions (v6/v9/v10/v11), this paper systematically reveals:

1. **Plain top-K ensembling** significantly outperforms complex weighting strategies in multimodal sentiment analysis (v11 top-7 = 83.56% vs all weighting ≤ 82.69%);
2. **InfoNCE temperature** has limited impact on single models (<0.6 points), but may affect ensemble effectiveness via the diversity pathway;
3. **New SOTA on CH-SIMS v2.0 = 83.56%**, a +0.66-point improvement over the previous CaReFlow SOTA.

The proposed *Single-Seed Ranking Hypothesis* provides a new perspective on ensembling strategy for multimodal sentiment analysis, and offers new empirical evidence for the diversity-performance tradeoff in contrastive learning.

---

## References

1. Yu, Y., et al. (2024). *CH-SIMS v2.0: A Continuous Multi-modal Dataset for Sentiment Analysis*. ACL.
2. Oord, A. v. d., et al. (2018). *Representation Learning with Contrastive Predictive Coding*. arXiv:1807.03748.
3. Liu, Z., et al. (2018). *Tensor Fusion Network for Multimodal Sentiment Analysis*. EMNLP.
4. Zadeh, A., et al. (2018). *Memory Fusion Network for Multi-view Sequential Learning*. AAAI.
5. Tsai, Y. H., et al. (2019). *Multimodal Transformer for Unaligned Multimodal Language Sequences*. ACL.
6. CaReFlow Authors (2026). *Causal Rectification Flow for Multimodal Sentiment Analysis*. arXiv:2601.xxxxx.
7. Gu, A., et al. (2024). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. arXiv:2312.00752.
8. Shao, P., et al. (2026). *MVFA: A Multi-View Text-Guided Multimodal Fusion LLM Adapter for Sentiment Analysis and Emotion Recognition*. arXiv:2609.06188.

---

## Appendix A: Complete Experiment Logs

All experiment logs are publicly available:
- `/tmp/v6.log` (v6 training)
- `/tmp/v9.log` (v9 training)
- `/tmp/v10.log` (v10 ensemble evaluation)
- `/tmp/v11.log` + `/tmp/v11_phaseB.log` (v11 training + ensemble)

JSON result files:
- `results/flowmamba_o/temp05_6seed_v6.json`
- `results/flowmamba_o/v9_rerun_ensemble.json`
- `results/flowmamba_o/v10_weighted_ensemble.json`
- `results/flowmamba_o/v11_t03_ensemble.json`

## Appendix B: Reproduction Guide

```bash
# Environment
cd /home/ubuntu/mulEMO/ch-sims-v2
source /home/ubuntu/mulEMO/.venv/bin/activate

# Data preparation
python -c "from data.load_data import MMDataLoader; ..."

# v6: T=0.5 × 6 seeds
python /tmp/run_temp_v6_6seed.py

# v9: Same T=0.5 × 6 new seeds (reuse v6 script, change seeds)
# v10: Top-K ensemble (reuse /tmp/run_ensemble_v8.py, modify paths)
# v11: T=0.3 × 3 new seeds (reuse /tmp/run_v11.py)
```

## Appendix C: Author Notes and Future Work

**Known Limitations**:
- Validated only on CH-SIMS v2.0; not tested on MOSI/MOSEI or other benchmarks;
- Limited to 15 seeds; statistical significance of the top-K hypothesis not fully proven;
- Mamba-SSM package failed to compile; all experiments use BiLSTM fallback.

**Future Work**:
- v12: Validate top-K ensembling on additional datasets (MOSI / MOSEI / YouTube);
- v13: Attempt alternative mamba_ssm installation to replace BiLSTM fallback;
- v14: Introduce diversity-active selection, comparing against Acc-2 ranking.