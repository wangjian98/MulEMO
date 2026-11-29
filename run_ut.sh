#!/bin/bash
# U-T 线正式矩阵（阶段 A：oracle 文本 = 数据集自带 text）
# 基线：U4 最佳 = 音频 L48 单流 acc 0.7076 / macro_f1 0.5896 / 中间类召回 0.4256
cd /home/ubuntu/mulEMO
LOG=emo_out/ut_run.log
: > $LOG

run() {  # name layers sem text
  local name=$1 layers=$2 sem=$3 text=$4
  (
    python3 train_ut.py --layers "$layers" --sem "$sem" --text "$text" \
      --head attn_max --losses ce,cw --seeds 3 --epochs 50 \
      --out ut_${name}.json > emo_out/ut_${name}.log 2>&1
    echo "=== [$(date '+%F %T')] $name (layers=$layers sem=$sem text=$text) done rc=$? ===" >> $LOG
  ) &
}

run textonly       48     textonly bgeb   # 纯文本基线
run L48text        48     text     bgeb   # 音频 + 文本
run L36L48text     36,48  text     bgeb   # 多层音频 + 文本
run L36L48textppg  36,48  textppg  bgeb   # 多层音频 + 文本 + 末层语义 PPG

wait
echo "=== [$(date '+%F %T')] ALL DONE ===" >> $LOG
