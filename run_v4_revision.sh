#!/bin/bash
# run_v4_revision.sh — v4 审稿（2026-12-13）M2/M3 补实验
# M2 超参单因素归因（审稿 M2：A0lr4r10 是四变量联合，需拆分）：
#   A0lrOnly  — 只改 lr   (50ep/16/lr1e-4/wd1e-2) × 10 seeds
#   A0bsOnly  — 只改 batch (50ep/32/lr1e-3/wd1e-2) × 10 seeds
#   （wd/ep 保持 A0 默认 1e-2/50，隔离单变量）
# M3 A0 同等粗搜预算（审稿 M3：BADH 有 18 组粗搜，A0 只有 1 组）：
#   lr{1e-3,3e-4,1e-4} × batch{16,32} × (ep,wd){(30,1e-4),(50,1e-2),(50,1e-4)} = 18 组 × seed 42
#   排名口径与 BADH 粗搜一致：f1sel.thn.constrained 的验证集 macro-F1（消极召回≥0.80 约束）
# 3 worker 并行，T4；预计约 40 分钟
set -u
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python3
SEEDS10="42,123,777,2024,31415,7,13,99,2025,888"
LOG=emo_out/v4_revision.log
mkdir -p emo_out
NW=3
ts() { date +%m-%d\ %H:%M:%S; }

run() {
  local name="$1"; shift
  echo "=== [$(ts)] START ${name} ===" >> "$LOG"
  if $PY train_annogate.py --name "$name" "$@" >> "$LOG" 2>&1; then
    echo "=== [$(ts)] DONE  ${name} ===" >> "$LOG"
  else
    echo "=== [$(ts)] FAIL  ${name} (exit $?) ===" >> "$LOG"
  fi
}

echo "########## V4 M2+M3 RUN START $(ts) ##########" >> "$LOG"

# ---- M2: 单因素 × 10 seeds ----
run "A0lrOnly" --arch gf --gate none --epochs 50 --batch 16 --lr 1e-4 --seeds "$SEEDS10" &
while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
run "A0bsOnly" --arch gf --gate none --epochs 50 --batch 32 --lr 1e-3 --seeds "$SEEDS10" &
while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done

# ---- M3: A0 粗搜 18 组 × seed 42 ----
for lr in 0.001 0.0003 0.0001; do
  for bs in 16 32; do
    for pair in "30 0.0001" "50 0.01" "50 0.0001"; do
      ep=$(echo $pair | cut -d' ' -f1); wd=$(echo $pair | cut -d' ' -f2)
      lrt=$(echo $lr | tr -d '.'); wdt=$(echo $wd | tr -d '.')
      run "A0cs_${lrt}_${bs}_${ep}_${wdt}" --arch gf --gate none --epochs $ep --batch $bs --lr $lr --wd $wd --seeds 42 &
      while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
    done
  done
done
wait
echo "########## V4 M2+M3 ALL DONE $(ts) ##########" >> "$LOG"
