#!/bin/bash
# run_badh.sh — BADH 实验矩阵（依据 SoftLabel-Emo_改进模型_BADH_20261208.md §5）
# 阶段 1：7 配置（主 + 6 消融）× 5 seeds（42/123/777/2024/31415）
# 阶段 2：超参粗搜 18 组 × seed 42（v0 × σα × τ；λ_val 已在消融覆盖）
# 3 worker 并行（T4，与论文 AnnoGate 矩阵同做法）
# 基线 A0 / st τ=1.0 w=3 直接引用论文产物 emo_out/ag_*.json，不重跑。
set -u
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python3
SEEDS="42,123,777,2024,31415"
LOG=emo_out/badh_run.log
mkdir -p emo_out
NW=3   # 并行 worker 数

ts() { date +%m-%d\ %H:%M:%S; }

run_job() {  # $1 = name, $2 = extra args (single string), $3 = seeds
  local name="$1" extra="$2" seeds="$3"
  echo "=== [$(ts)] START ${name} ${extra} ===" >> "$LOG"
  if $PY train_badh.py --name "$name" --seeds "$seeds" $extra >> "$LOG" 2>&1; then
    echo "=== [$(ts)] DONE  ${name} ===" >> "$LOG"
  else
    echo "=== [$(ts)] FAIL  ${name} (exit $?) ===" >> "$LOG"
  fi
}

echo "########## BADH PHASE1 $(ts) ##########" >> "$LOG"

# 阶段 1：主实验 + 6 消融
PHASE1=(
  "badh_main|"
  "badh_nval|--lam_val 0"
  "badh_hard|--bas_mode none"
  "badh_global|--bas_mode full"
  "badh_single|--head single"
  "badh_nopolw|--pol_w 0"
  "badh_doc|--lr 1e-4 --wd 1e-4 --batch 32 --epochs 30"
)
for entry in "${PHASE1[@]}"; do
  name="${entry%%|*}"; extra="${entry#*|}"
  run_job "$name" "$extra" "$SEEDS" &
  while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
done
wait
echo "########## PHASE1 DONE $(ts) ##########" >> "$LOG"

echo "########## BADH PHASE2 coarse $(ts) ##########" >> "$LOG"
for v0 in 0.25 0.275 0.30; do
  for sg in 0.10 0.15 0.20; do
    for t in 0.3 0.6; do
      n="hs_$(echo ${v0}_${sg}_${t} | tr -d '.')"
      run_job "$n" "--v0 $v0 --sigma $sg --tau_soft $t" "42" &
      while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
    done
  done
done
wait
echo "########## ALL DONE $(ts) ##########" >> "$LOG"
