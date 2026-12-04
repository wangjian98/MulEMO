#!/bin/bash
# H4 视觉单模态对照：Vp（mean+std 池化，对照旧 gf_v）vs Vg（Bi-GRU）
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python
SEEDS='42,123,777,2024,31415'
mkdir -p /tmp/ag
echo "=== $(date '+%m-%d %H:%M:%S') V-stream start: Vp ==="
$PY train_annogate.py --name Vp --arch gf --gate none --mods v --seeds $SEEDS --epochs 50 >> /tmp/ag/Vp.log 2>&1
echo "=== $(date '+%m-%d %H:%M:%S') V-stream done : Vp ==="
tail -2 /tmp/ag/Vp.log
echo "=== $(date '+%m-%d %H:%M:%S') V-stream start: Vg ==="
$PY train_annogate.py --name Vg --arch ag --plain 1 --bigru 1 --mods v --lam_g 0 --lam_ord 0 --lam_mod 0 --lam_mval 0 --lam_conf 0 --seeds $SEEDS --epochs 50 >> /tmp/ag/Vg.log 2>&1
echo "=== $(date '+%m-%d %H:%M:%S') V-stream done : Vg ==="
tail -2 /tmp/ag/Vg.log
