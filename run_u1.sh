#!/bin/bash
cd /home/ubuntu/mulEMO
LOG=/home/ubuntu/mulEMO/emo_out/u1_run.log
: > $LOG
echo "=== [$(date '+%F %T')] STEP1: 重建音素 PPG 帧（.venv，需下载 wav2vec2 2.4G）===" >> $LOG
/home/ubuntu/mulEMO/.venv/bin/python dump_ppg.py >> $LOG 2>&1
echo "=== [$(date '+%F %T')] STEP1 rc=$? ===" >> $LOG
ls -la emo_out/frames_pho_*.npz >> $LOG 2>&1
df -h / >> $LOG
echo "=== [$(date '+%F %T')] STEP2: U1 四变体 × {ce,cw} × 3 seeds ===" >> $LOG
python3 train_u1.py --frames frames_pho --modes hemo,ppg,concat,cma --losses ce,cw --seeds 3 --epochs 50 --out u1_results.json >> $LOG 2>&1
echo "=== [$(date '+%F %T')] STEP2 rc=$? ===" >> $LOG
echo "=== [$(date '+%F %T')] ALL_DONE ===" >> $LOG
