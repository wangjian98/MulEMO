#!/bin/bash
# 层扫描（模型级）：SenseVoice-Small 50 块，逐层测情绪判别力
# 背景：Qieemo 规则「中间层(8-10块)情绪最强」在我们的骨干上是否成立
# L12 已测过；这里补 L4/L8/L10/L20/L28/L32/L36/L40/L48
cd /home/ubuntu/mulEMO
LOG=emo_out/layer_sweep.log
: > $LOG
echo "=== [$(date '+%F %T')] 层扫描启动 ===" >> $LOG

# hemo-only 快速扫层：7 层 × {ce,cw} × 3 seeds
for L in 4 8 10 20 32 36 40 48; do
  (
    python3 train_u1.py --frames frames --layer $L --modes hemo --losses ce,cw --seeds 3 \
      --epochs 50 --out u1_res_layer$L.json > emo_out/layer_$L.log 2>&1
    echo "=== [$(date '+%F %T')] L$L done rc=$? ===" >> $LOG
  ) &
done
wait
echo "=== [$(date '+%F %T')] 全部完成 ===" >> $LOG
