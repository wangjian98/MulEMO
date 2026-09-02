#!/usr/bin/env bash
# run_v11_ensemble.sh — v9 完成后自动跑的流水线
#
# 步骤:
#  1. 改 config_regression.py: temperature_info_nce 0.1 -> 0.3 (v11 T=0.3)
#  2. 跑 v11 训练 (3 seeds: 1314 2027 7777)
#  3. 改回 temperature_info_nce 0.3 -> 0.1 (恢复默认)
#  4. 跑 v10 ensemble (v6 + v9, 12 ckpt, top-K strategies)
#  5. 跑 v11 ensemble (v6 + v9 + v11, 15 ckpt, top-K strategies)
#  6. 输出: 控制台 + JSON 结果
#
# 预计耗时: v11 训练 ~20 分钟 + ensemble ~5 分钟 = ~25 分钟
# 退出码: 0=成功, 非0=有失败

set -e

CONFIG=/home/ubuntu/mulEMO/ch-sims-v2/config/config_regression.py
MULEMO=/home/ubuntu/mulEMO/ch-sims-v2
RESULT_BASE=/home/ubuntu/mulEMO/ch-sims-v2/results

LOG=/tmp/v11_ensemble_pipeline.log
echo "[$(date)] === 流水线启动 ===" | tee -a $LOG

# ============================
# 1. 改 T=0.3
# ============================
echo "[$(date)] step 1: 改 temperature_info_nce 0.1 -> 0.3" | tee -a $LOG
/home/ubuntu/mulEMO/.venv/bin/python -c "
path = '$CONFIG'
with open(path) as f:
    lines = f.readlines()
changed = False
for i, line in enumerate(lines):
    if \"'temperature_info_nce'\" in line and '0.1' in line:
        lines[i] = line.replace('0.1', '0.3')
        print(f'  -> line {i+1} changed to: {lines[i].rstrip()}')
        changed = True
if not changed:
    raise RuntimeError('cannot find temperature_info_nce: 0.1 line')
with open(path, 'w') as f:
    f.writelines(lines)
" | tee -a $LOG

# ============================
# 2. 跑 v11 训练 (T=0.3, 3 seeds)
# ============================
echo "[$(date)] step 2: v11 训练 (seeds: 1314 2027 7777, T=0.3)" | tee -a $LOG
mkdir -p $RESULT_BASE/models/flowmamba_o/v11_full_rerun
mkdir -p $RESULT_BASE/flowmamba_o/v11_full_rerun/normals

cd $MULEMO
/home/ubuntu/mulEMO/.venv/bin/python run.py \
    --modelName flowmamba_o \
    --datasetName sims3l \
    --train_mode regression \
    --seeds 1314 2027 7777 \
    --gpu_ids 0 \
    --model_save_dir $RESULT_BASE/models/flowmamba_o/v11_full_rerun \
    --res_save_dir $RESULT_BASE/flowmamba_o/v11_full_rerun \
    2>&1 | tee -a $LOG

echo "[$(date)] v11 训练完成" | tee -a $LOG

# ============================
# 3. 改回 T=0.1
# ============================
echo "[$(date)] step 3: 改回 temperature_info_nce 0.3 -> 0.1" | tee -a $LOG
/home/ubuntu/mulEMO/.venv/bin/python -c "
path = '$CONFIG'
with open(path) as f:
    lines = f.readlines()
changed = False
for i, line in enumerate(lines):
    if \"'temperature_info_nce'\" in line and '0.3' in line:
        lines[i] = line.replace('0.3', '0.1')
        print(f'  -> line {i+1} restored to: {lines[i].rstrip()}')
        changed = True
if not changed:
    raise RuntimeError('cannot find temperature_info_nce: 0.3 line')
with open(path, 'w') as f:
    f.writelines(lines)
" | tee -a $LOG

# ============================
# 4. v10 ensemble (v6 + v9)
# ============================
echo "[$(date)] step 4: v10 ensemble (v6+v9, 12 ckpt)" | tee -a $LOG
/home/ubuntu/mulEMO/.venv/bin/python /home/ubuntu/mulEMO/ensemble_topk.py \
    --ckpt_dirs \
        $RESULT_BASE/models/flowmamba_o/v6_full_rerun \
        $RESULT_BASE/models/flowmamba_o/v9_full_rerun \
    --output $RESULT_BASE/flowmamba_o/v10_real_mamba_ensemble.json \
    2>&1 | tee -a $LOG

# ============================
# 5. v11 ensemble (v6 + v9 + v11)
# ============================
echo "[$(date)] step 5: v11 ensemble (v6+v9+v11, 15 ckpt)" | tee -a $LOG
/home/ubuntu/mulEMO/.venv/bin/python /home/ubuntu/mulEMO/ensemble_topk.py \
    --ckpt_dirs \
        $RESULT_BASE/models/flowmamba_o/v6_full_rerun \
        $RESULT_BASE/models/flowmamba_o/v9_full_rerun \
        $RESULT_BASE/models/flowmamba_o/v11_full_rerun \
    --output $RESULT_BASE/flowmamba_o/v11_real_mamba_ensemble.json \
    2>&1 | tee -a $LOG

echo "[$(date)] === 流水线全部完成 ===" | tee -a $LOG