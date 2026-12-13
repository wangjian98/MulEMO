#!/bin/bash
# run_v4_top10.sh — M3 最优配置 10 种子验证（A0 等预算粗搜 Top-1: lr3e-4/bs32/50ep/wd1e-2）
set -u
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python3
SEEDS10="42,123,777,2024,31415,7,13,99,2025,888"
LOG=emo_out/v4_top10.log
echo "=== [$(date +%m-%d\ %H:%M:%S)] START A0top10 ===" >> "$LOG"
if $PY train_annogate.py --name A0top10 --arch gf --gate none --epochs 50 --batch 32 --lr 0.0003 --wd 0.01 --seeds "$SEEDS10" >> "$LOG" 2>&1; then
  echo "=== [$(date +%m-%d\ %H:%M:%S)] DONE A0top10 ===" >> "$LOG"
else
  echo "=== [$(date +%m-%d\ %H:%M:%S)] FAIL A0top10 ===" >> "$LOG"
fi
