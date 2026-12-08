#!/bin/bash
# run_badh_rp.sh — BADH 精跑实验（文档 §5.3：粗搜 top-5 × 5 seeds）
# Top-5 来自 18 组粗搜（seed 42）按"验证集约束工作点 macro-F1（消极召回≥0.80）"排序：
#   1. v0=0.275 σ=0.15 τ=0.3  (val mf1 0.6689)
#   2. v0=0.25  σ=0.15 τ=0.6  (0.6687)
#   3. v0=0.25  σ=0.10 τ=0.6  (0.6628)
#   4. v0=0.25  σ=0.10 τ=0.3  (0.6582)
#   5. v0=0.275 σ=0.10 τ=0.3  (0.6577)
# 每个组合跑两套训练超参（与粗搜一致的默认 50ep/16/lr1e-3 + 文档§2.6 的 30ep/32/lr1e-4），
# 共 10 配置 × 5 seeds，3 worker 并行。
set -u
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python3
SEEDS="42,123,777,2024,31415"
LOG=emo_out/badh_rp.log
mkdir -p emo_out
NW=3

ts() { date +%m-%d\ %H:%M:%S; }

run_job() {
  local name="$1" extra="$2"
  echo "=== [$(ts)] START ${name} ${extra} ===" >> "$LOG"
  if $PY train_badh.py --name "$name" --seeds "$SEEDS" $extra >> "$LOG" 2>&1; then
    echo "=== [$(ts)] DONE  ${name} ===" >> "$LOG"
  else
    echo "=== [$(ts)] FAIL  ${name} (exit $?) ===" >> "$LOG"
  fi
}

echo "########## BADH REFINED RUN $(ts) ##########" >> "$LOG"

TOP5=(
  "0275|0.15|0.3"
  "025|0.15|0.6"
  "025|0.10|0.6"
  "025|0.10|0.3"
  "0275|0.10|0.3"
)
for entry in "${TOP5[@]}"; do
  v0="${entry%%|*}"; rest="${entry#*|}"
  sg="${rest%%|*}"; tau="${rest#*|}"
  # 默认训练超参（与粗搜一致）
  run_job "rp_${v0}_${sg}_${tau}d" "--v0 0.${v0#0} --sigma $sg --tau_soft $tau" &
  while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
  # doc 训练超参（30ep/32/lr1e-4）
  run_job "rp_${v0}_${sg}_${tau}o" "--v0 0.${v0#0} --sigma $sg --tau_soft $tau --lr 1e-4 --wd 1e-4 --batch 32 --epochs 30" &
  while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
done
wait
echo "########## RP ALL DONE $(ts) ##########" >> "$LOG"
