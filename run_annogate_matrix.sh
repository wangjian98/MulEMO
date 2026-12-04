#!/bin/bash
# run_annogate_matrix.sh <worker_idx> <n_workers>
# AnnoGate-Emo 实验矩阵（§4.5）：A0-A6 累积链 / B1-B4 组件消融 / MB 方案B /
# L3 简单重加权基线（H5）/ C1-C3 敏感性。全部 5 seed（42,123,777,2024,31415）
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python
W=${1:-0}; N=${2:-3}
SEEDS="42,123,777,2024,31415"
mkdir -p /tmp/ag

CFG=(
"A0|--arch gf --gate none"
"A1|--arch gf --gate cons"
"A2|--arch gf --gate cons --exo_gate 1"
"A3|--arch ag --ord_spread 0 --lam_conf 0 --bigru 0"
"A4|--arch ag --ord_spread 1 --lam_conf 0 --bigru 0"
"A5|--arch ag --ord_spread 1 --bigru 0"
"A6|--arch ag --ord_spread 1 --bigru 1"
"L3r3|--plain 1 --bigru 1 --neutral_w 3 --lam_g 0 --lam_ord 0 --lam_mod 0 --lam_mval 0 --lam_conf 0"
"L3r2|--plain 1 --bigru 1 --neutral_w 2 --lam_g 0 --lam_ord 0 --lam_mod 0 --lam_mval 0 --lam_conf 0"
"L3r5|--plain 1 --bigru 1 --neutral_w 5 --lam_g 0 --lam_ord 0 --lam_mod 0 --lam_mval 0 --lam_conf 0"
"L3f1|--plain 1 --bigru 1 --focal 1 --lam_g 0 --lam_ord 0 --lam_mod 0 --lam_mval 0 --lam_conf 0"
"L3f2|--plain 1 --bigru 1 --focal 2 --lam_g 0 --lam_ord 0 --lam_mod 0 --lam_mval 0 --lam_conf 0"
"B1|--arch ag --ord_spread 1 --bigru 1 --lam_ord 0"
"B2|--arch ag --ord_spread 1 --bigru 1 --lam_mod 0 --lam_mval 0"
"B3|--arch ag --ord_spread 1 --bigru 1 --lam_conf 0"
"B4|--arch ag --ord_spread 1 --bigru 1 --lam_g 0"
"MB|--arch ag --ord_spread 1 --bigru 1 --gate_h_only 1"
"C1t04|--arch ag --ord_spread 1 --bigru 1 --tau 0.4"
"C1t06|--arch ag --ord_spread 1 --bigru 1 --tau 0.6"
"C2g01|--arch ag --ord_spread 1 --bigru 1 --lam_g 0.1"
"C2g10|--arch ag --ord_spread 1 --bigru 1 --lam_g 1.0"
"C3p0|--arch ag --ord_spread 1 --bigru 1 --p_mod 0"
"C3p30|--arch ag --ord_spread 1 --bigru 1 --p_mod 0.3"
)

i=0
for c in "${CFG[@]}"; do
  name="${c%%|*}"; args="${c#*|}"
  if [ $((i % N)) -eq $((W % N)) ]; then
    echo "=== $(date '+%m-%d %H:%M:%S') worker$W start: $name ==="
    $PY train_annogate.py --name "$name" $args --seeds $SEEDS --epochs 50 >> "/tmp/ag/$name.log" 2>&1
    echo "=== $(date '+%m-%d %H:%M:%S') worker$W done : $name ==="
    tail -2 "/tmp/ag/$name.log"
  fi
  i=$((i+1))
done
echo "=== $(date '+%m-%d %H:%M:%S') worker$W ALL DONE ==="
