#!/bin/bash
# U1 修订版完整实验矩阵
# 保留 U1 骨架（冻结骨干 + 单次前向取帧级特征 + 轻量读法 + 分类头）
# 改1：层位置 → L48 末层（对比多层）
# 改2：融合方式 → concat 早融合（对比 CMA）
# 改3：第二路 → 另一深度情绪层（多层）或 末层语义PPG
# 保留 U4：cw 类别加权 + macro_f1 选型 + valid 后验校准
cd /home/ubuntu/mulEMO
LOG=emo_out/u1v2_run.log
: > $LOG

run() {  # name layers sem
  local name=$1 layers=$2 sem=$3
  (
    python3 train_u1v2.py --layers "$layers" --sem "$sem" --head attn_max \
      --losses ce,cw --seeds 3 --epochs 50 --out u1v2_${name}.json \
      > emo_out/u1v2_${name}.log 2>&1
    echo "=== [$(date '+%F %T')] $name (layers=$layers sem=$sem) done rc=$? ===" >> $LOG
  ) &
}

# 修订版主力：L48 单流（对照 U3 主线）
run L48        48       none
# 修订版主推：L36+L48 多层 concat 早融合（改1+改3）
run L36L48     36,48    none
# 修订版：三层
run L12L36L48  12,36,48 none
# 修订版：L48 + 末层语义PPG concat（改2，验证语义路在 L48 上）
run L48ppg     48       ppg
# 修订版：L36+L48 + 语义PPG concat（三路全上）
run L36L48ppg  36,48    ppg

wait
echo "=== [$(date '+%F %T')] ALL DONE ===" >> $LOG
