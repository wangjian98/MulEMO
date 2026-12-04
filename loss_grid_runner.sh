#!/bin/bash
# loss_grid_runner.sh — 2026-12-04 王建批准执行:#2 focal×中性权重网格 + #5 连续valence软标签
# 环境与口径对齐 run_annogate_matrix.sh:PY=campus-multimodal/.venv,L3 系列带 lam 置零
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python
ZERO="--lam_g 0 --lam_ord 0 --lam_mod 0 --lam_mval 0 --lam_conf 0"
SEEDS="42,123,777,2024,31415"
LOG=emo_out/lossgrid_run.log
echo "=== runner start $(date) ===" >> $LOG

# ---- smoke:验证两个新分支(2 epoch 单 seed) ----
echo "=== smoke soft ===" >> $LOG
$PY train_annogate.py --name smoke_soft --plain 1 --bigru 1 --soft_tau 0.6 $ZERO --epochs 2 --seeds 42 >> $LOG 2>&1
if [ $? -ne 0 ]; then echo "SMOKE_FAIL_SOFT" >> $LOG; exit 1; fi
echo "=== smoke focal+w ===" >> $LOG
$PY train_annogate.py --name smoke_fw --plain 1 --bigru 1 --focal 1.0 --neutral_w 2 $ZERO --epochs 2 --seeds 42 >> $LOG 2>&1
if [ $? -ne 0 ]; then echo "SMOKE_FAIL_FW" >> $LOG; exit 1; fi
rm -f emo_out/ag_smoke_soft.json emo_out/ag_smoke_fw.json
echo "=== smoke OK $(date) ===" >> $LOG

# ---- GRID1 (#2):focal γ × neutral_w,8 新配置(γ1w1=L3f1 已有,跳过) ----
for g in 0.5 1.0 1.5; do
  for w in 1 2 3; do
    if [ "$g" == "1.0" ] && [ "$w" == "1" ]; then continue; fi
    name=$(echo "fg${g}w${w}" | tr -d '.')
    echo "=== GRID1 $name focal=$g w=$w $(date) ===" >> $LOG
    $PY train_annogate.py --name $name --plain 1 --bigru 1 --focal $g --neutral_w $w $ZERO --seeds $SEEDS >> $LOG 2>&1
    rc=$?
    echo "=== GRID1 $name rc=$rc ===" >> $LOG
    if [ $rc -ne 0 ]; then echo "GRID1_FAIL_$name" >> $LOG; fi
  done
done

# ---- GRID2 (#5):soft_tau × neutral_w,6 配置(w0=无权重 / w3=中性×3) ----
for t in 0.3 0.6 1.0; do
  for w in 0 3; do
    name=$(echo "st${t}w${w}" | tr -d '.')
    echo "=== GRID2 $name tau=$t w=$w $(date) ===" >> $LOG
    $PY train_annogate.py --name $name --plain 1 --bigru 1 --soft_tau $t --neutral_w $w $ZERO --seeds $SEEDS >> $LOG 2>&1
    rc=$?
    echo "=== GRID2 $name rc=$rc ===" >> $LOG
    if [ $rc -ne 0 ]; then echo "GRID2_FAIL_$name" >> $LOG; fi
  done
done
echo "ALL_DONE $(date)" >> $LOG
