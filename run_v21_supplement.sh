#!/usr/bin/env bash
set -e
CONFIG=/home/ubuntu/mulEMO/ch-sims-v2/config/config_regression.py
MULEMO=/home/ubuntu/mulEMO/ch-sims-v2
RESULT_BASE=/home/ubuntu/mulEMO/ch-sims-v2/results
LOG=/tmp/v21_supplement.log
echo "[$(date)] === v21 补训+ensemble 启动 ===" | tee -a $LOG

# 1. T=0.3
/home/ubuntu/mulEMO/.venv/bin/python -c "
lines=open(\"$CONFIG\").readlines(); out=[]; ch=False
for l in lines:
    if \"temperature_info_nce\" in l and \"0.1\" in l: l=l.replace(\"0.1\",\"0.3\"); ch=True
    out.append(l)
assert ch, \"no temperature line found\"
open(\"$CONFIG\",\"w\").writelines(out)
print(\"T=0.3 set\")
" | tee -a $LOG

# 2. 训练 2 新 seeds
mkdir -p $RESULT_BASE/models/flowmamba_o/v21_supplement
cd $MULEMO
/home/ubuntu/mulEMO/.venv/bin/python run.py \
    --modelName flowmamba_o --datasetName sims3l --train_mode regression \
    --seeds 314 2025 --gpu_ids 0 \
    --model_save_dir $RESULT_BASE/models/flowmamba_o/v21_supplement \
    --res_save_dir $RESULT_BASE/flowmamba_o/v21_supplement \
    2>&1 | tee -a $LOG

# 3. 恢复 T=0.1
/home/ubuntu/mulEMO/.venv/bin/python -c "
lines=open(\"$CONFIG\").readlines(); out=[]; ch=False
for l in lines:
    if \"temperature_info_nce\" in l and \"0.3\" in l: l=l.replace(\"0.3\",\"0.1\"); ch=True
    out.append(l)
assert ch
open(\"$CONFIG\",\"w\").writelines(out)
print(\"T restored 0.1\")
" | tee -a $LOG

# 4. ensemble: v6+v9+v11+v21 (18 ckpt 含 2028 可能不兼容会跳过)
/home/ubuntu/mulEMO/.venv/bin/python /home/ubuntu/mulEMO/ensemble_topk.py \
    --ckpt_dirs \
        $RESULT_BASE/models/flowmamba_o/v6_full_rerun \
        $RESULT_BASE/models/flowmamba_o/v9_full_rerun \
        $RESULT_BASE/models/flowmamba_o/v11_full_rerun \
        $RESULT_BASE/models/flowmamba_o/v21_supplement \
    --output $RESULT_BASE/flowmamba_o/v21_real_mamba_ensemble_FINAL.json \
    2>&1 | tee -a $LOG

echo "[$(date)] === v21 全部完成 ===" | tee -a $LOG
