#!/bin/bash
cd /home/ubuntu/mulEMO
LOG=emo_out/ml_run.log
: > $LOG
for cfg in "36,48" "12,36,48" "12,48"; do
  tag=$(echo $cfg | tr ',' '_')
  (
    python3 train_ml.py --layers $cfg --losses ce,cw --seeds 3 --epochs 50 \
      --out ml_res_${tag}.json > emo_out/ml_${tag}.log 2>&1
    echo "=== [$(date '+%F %T')] layers=$cfg done rc=$? ===" >> $LOG
  ) &
done
wait
echo "=== [$(date '+%F %T')] ALL DONE ===" >> $LOG
