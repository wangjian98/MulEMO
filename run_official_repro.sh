#!/bin/bash
# run_official_repro.sh — 2026-12-05 王建指令:官方口径(Acc-2/F1/Acc2_weak)补齐重跑
# 同种子(42,123,777,2024,31415)重跑 Table 9 三行配置,输出到 ag_*off.json(不覆盖原始文件)
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python
SEEDS="42,123,777,2024,31415"
ZERO="--lam_g 0 --lam_ord 0 --lam_mod 0 --lam_mval 0 --lam_conf 0"
LOG=emo_out/official_repro.log
echo "=== official repro start $(date) ===" >> $LOG

run() {
  name=$1; shift
  echo "=== $name start $(date '+%H:%M:%S') ===" >> $LOG
  $PY train_annogate.py --name "$name" "$@" --seeds $SEEDS --epochs 50 >> $LOG 2>&1
  echo "=== $name rc=$? done $(date '+%H:%M:%S') ===" >> $LOG
}

run A0off --arch gf --gate none &
run A6off --arch ag --ord_spread 1 --bigru 1 &
run st10w3off --plain 1 --bigru 1 --soft_tau 1.0 --neutral_w 3 $ZERO &
wait
echo "=== ALL DONE $(date) ===" >> $LOG
