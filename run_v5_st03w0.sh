#!/bin/bash
# run_v5_st03w0.sh — v5 D4: 验证集选型配置 st τ=0.3 w=0 官方口径（5 种子）
set -u
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python3
SEEDS="42,123,777,2024,31415"
LOG=emo_out/v5_st03w0.log
echo "=== [$(date +%m-%d\ %H:%M:%S)] START st03w0v5 ===" >> "$LOG"
if $PY train_annogate.py --name st03w0v5 --plain 1 --bigru 1 --soft_tau 0.3 --neutral_w 0 --lam_g 0 --lam_ord 0 --lam_mod 0 --lam_mval 0 --lam_conf 0 --epochs 50 --seeds "$SEEDS" >> "$LOG" 2>&1; then
  echo "=== [$(date +%m-%d\ %H:%M:%S)] DONE st03w0v5 ===" >> "$LOG"
else
  echo "=== [$(date +%m-%d\ %H:%M:%S)] FAIL st03w0v5 ===" >> "$LOG"
fi
