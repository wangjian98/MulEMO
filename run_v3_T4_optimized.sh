#!/usr/bin/env bash
set -e
# FlowMamba-O v3 T4 优化版 (按 v2 T4 方案 §1.4 + §1.5 实现)
# 启动日期: 2026-09-10
# 关键优化: AMP FP16 + accum=4 + use_grad_checkpoint + mamba fallback chain + 8bit AdamW (可选)

MULEMO=/home/ubuntu/mulEMO/ch-sims-v2
RESULT_BASE=/home/ubuntu/mulEMO/ch-sims-v2/results
MODEL_DIR=$RESULT_BASE/models/flowmamba_o/v3_t4_optimized
LOG=/tmp/v3_t4_optimized.log

mkdir -p $MODEL_DIR
cd $MULEMO

echo "[$(date)] === v3 T4 优化版 5 seed 训练启动 ===" | tee -a $LOG
echo "配置: AMP FP16 | accum=4 | batch=8 | use_grad_checkpoint=True | T=0.1 | fallback=BiLSTM" | tee -a $LOG

# 5 seed 训练 (论文 v1.0 §1.5: 42/123/777/2024/8888)
for SEED in 42 123 777 2024 8888; do
    SEED_DIR=$MODEL_DIR/seed_$SEED
    mkdir -p $SEED_DIR
    echo "[$(date)] seed=$SEED 启动 -> $SEED_DIR" | tee -a $LOG

    /home/ubuntu/mulEMO/.venv/bin/python run.py \
        --modelName flowmamba_o --datasetName sims3l --train_mode regression \
        --seeds $SEED --gpu_ids 0 \
        --model_save_dir $SEED_DIR \
        --res_save_dir $RESULT_BASE/flowmamba_o/v3_t4_optimized/seed_$SEED \
        2>&1 | tee -a $LOG

    echo "[$(date)] seed=$SEED 完成" | tee -a $LOG
done

echo "[$(date)] === v3 T4 优化版 5 seed 训练全部完成 ===" | tee -a $LOG

# Ensemble 14 ckpt (5 seed × 包含 best ckpt)
echo "[$(date)] === Ensemble 启动 ===" | tee -a $LOG
SEED_DIRS=$(ls -d $MODEL_DIR/seed_* | tr '\n' ' ')
/home/ubuntu/mulEMO/.venv/bin/python /home/ubuntu/mulEMO/ensemble_topk.py \
    --ckpt_dirs $SEED_DIRS \
    --output $RESULT_BASE/flowmamba_o/v3_t4_optimized/v3_real_mamba_ensemble_FINAL.json \
    2>&1 | tee -a $LOG

echo "[$(date)] === v3 全部完成 ===" | tee -a $LOG
