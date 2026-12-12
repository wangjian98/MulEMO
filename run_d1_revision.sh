#!/bin/bash
# run_d1_revision.sh — D1 补实验（审稿 Major Revision 2026-12-12 王建批准）
# 目的：分离 结构(BADH双头) vs 阈值(θn自由度) vs 训练超参(低LR大batch) 的贡献
#   组1 A0r10     — A0 原训练口径(50ep/16/1e-3) × 10 seeds + θn评估 + 官方口径
#   组2 st10w3r10 — 软标签 原训练口径 × 10 seeds + θn评估 + 官方口径
#   组3 A0lr4r10  — A0 换 BADH 训练口径(30ep/32/lr1e-4/wd1e-4) × 10 seeds
# θn 评估已并入三个 run（覆盖审稿建议 #2 的 A0+θn 与 软标签+θn）
# 审稿建议 #3 的 10 seeds 官方口径由组1/组2 直接满足（BADH 侧 badh10_*.json 已有）
set -u
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python3
SEEDS10="42,123,777,2024,31415,7,13,99,2025,888"
LOG=emo_out/d1_revision.log
mkdir -p emo_out
ts() { date +%m-%d\ %H:%M:%S; }

run() {
  local name="$1"; shift
  echo "=== [$(ts)] START ${name} ===" >> "$LOG"
  if $PY train_annogate.py --name "$name" --seeds "$SEEDS10" "$@" >> "$LOG" 2>&1; then
    echo "=== [$(ts)] DONE  ${name} ===" >> "$LOG"
  else
    echo "=== [$(ts)] FAIL  ${name} (exit $?) ===" >> "$LOG"
  fi
}

ZERO="--lam_g 0 --lam_ord 0 --lam_mod 0 --lam_mval 0 --lam_conf 0"

echo "########## D1 REVISION RUN START $(ts) ##########" >> "$LOG"
run "A0r10"      --arch gf --gate none --epochs 50 &
run "st10w3r10"  --plain 1 --bigru 1 --soft_tau 1.0 --neutral_w 3 $ZERO --epochs 50 &
run "A0lr4r10"   --arch gf --gate none --epochs 30 --batch 32 --lr 1e-4 --wd 1e-4 &
wait
echo "########## D1 REVISION ALL DONE $(ts) ##########" >> "$LOG"
