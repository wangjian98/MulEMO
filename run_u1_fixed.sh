#!/bin/bash
# U1 全网格重跑（修 vocab 越界 + 内存快路径）
# 8 个并行任务 = 2 种语义源 × 4 个变体，每任务 {ce,cw} × 3 seeds
cd /home/ubuntu/mulEMO || exit 1
LOGDIR=emo_out/logs_u1
mkdir -p "$LOGDIR"
rm -f emo_out/U1_ALL_DONE emo_out/U1_PARTIAL

pids=()
for FS in frames_pho frames; do
  if [ "$FS" = "frames_pho" ]; then NAME="pho"; else NAME="orig"; fi
  for M in hemo ppg concat cma; do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup python3 train_u1_v2.py \
      --frames "$FS" --modes "$M" --losses ce,cw --seeds 3 --epochs 50 --vocab 0 \
      --out "u1_res_${NAME}_${M}.json" > "$LOGDIR/${NAME}_${M}.log" 2>&1 &
    pids+=($!)
    echo "launch ${NAME}_${M} pid=$!"
  done
done

fail=0
for p in "${pids[@]}"; do
  wait "$p" || fail=1
done

if [ "$fail" -eq 0 ]; then
  echo "=== [$(date '+%F %T')] U1_ALL_DONE ===" > emo_out/U1_ALL_DONE
  echo "=== [$(date '+%F %T')] U1_PARTIAL ===" > emo_out/U1_PARTIAL
else
  echo "=== [$(date '+%F %T')] U1_PARTIAL ===" > emo_out/U1_ALL_DONE
fi
echo "=== [$(date '+%F %T')] grid finished fail=$fail ==="
