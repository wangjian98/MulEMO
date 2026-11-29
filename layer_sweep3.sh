#!/bin/bash
cd /home/ubuntu/mulEMO
LOG=emo_out/layer_sweep3.log
: > $LOG
for L in 28; do
  (
    python3 train_u1.py --frames frames --layer $L --modes hemo,concat --losses ce,cw --seeds 3 \
      --epochs 50 --out u1_res_L$L.json > emo_out/layer_$L.log 2>&1
    echo "=== [$(date '+%F %T')] L$L done rc=$? ===" >> $LOG
  ) &
done
wait
echo "=== [$(date '+%F %T')] ALL DONE ===" >> $LOG
