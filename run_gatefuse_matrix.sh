#!/bin/bash
# run_gatefuse_matrix.sh <worker_idx> <n_workers>
# GateFuse-Emo 实验矩阵：单模态 / 融合 / 双门控分解 / ASR 文本口径 / U-T 原始基线
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python
W=${1:-0}; N=${2:-3}
mkdir -p /tmp/gf

# name|script|args
CFG=(
"a|train_gatefuse.py|--mods a --gate none"
"t|train_gatefuse.py|--mods t --gate none"
"v|train_gatefuse.py|--mods v --gate none"
"at|train_gatefuse.py|--mods at --gate none"
"atv|train_gatefuse.py|--mods atv --gate none"
"atv_rel|train_gatefuse.py|--mods atv --gate rel"
"atv_cons|train_gatefuse.py|--mods atv --gate cons"
"atv_both|train_gatefuse.py|--mods atv --gate both"
"at_both|train_gatefuse.py|--mods at --gate both"
"atv_both_asr|train_gatefuse.py|--mods atv --gate both --text bgeb_asr"
"utbase|train_ut.py|--frames frames --layers 36,48 --sem text --text bgeb --losses ce,cw --seeds 42,123,777 --out ut_repro.json"
)

i=0
for c in "${CFG[@]}"; do
  name="${c%%|*}"; rest="${c#*|}"
  script="${rest%%|*}"; args="${rest#*|}"
  if [ $((i % N)) -eq $((W % N)) ]; then
    echo "=== $(date '+%H:%M:%S') worker$W start: $name ($script $args) ==="
    $PY "$script" $args --seeds 42,123,777 --epochs 50 --out "gf_$name.json" >> "/tmp/gf/$name.log" 2>&1
    echo "=== $(date '+%H:%M:%S') worker$W done : $name ==="
    tail -3 "/tmp/gf/$name.log"
  fi
  i=$((i+1))
done
echo "=== $(date '+%H:%M:%S') worker$W ALL DONE ==="
