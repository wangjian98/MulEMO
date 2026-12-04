#!/bin/bash
mkdir -p /tmp/ag
cd /home/ubuntu/mulEMO
for W in 0 1 2; do
  setsid nohup bash run_annogate_matrix.sh $W 3 > /tmp/ag/worker$W.log 2>&1 < /dev/null &
done
sleep 3
pgrep -f train_annogate.py
echo LAUNCHED
