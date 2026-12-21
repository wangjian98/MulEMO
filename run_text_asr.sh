#!/bin/bash
# run_text_asr.sh — 文本语义 / 语音概率(lp) / ASR 文本 消融矩阵（王建 2026-12-21 指令）
# 问题：【语义 + 语音概率 为特征】 vs 【再加入文本 ASR 内容】的实验对比
# 全部使用 BADH 冠军超参（rp_025_0.15_0.6o 同款：v0=0.25 σ=0.15 τ=0.6, 30ep/batch32/lr1e-4）× 5 seeds
# 1 worker 串行（GPU 被 llama-server 常驻占用 ~11.3G，仅剩 ~2.3G）
set -u
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python3
SEEDS="42,123,777,2024,31415"
CH="--v0 0.25 --sigma 0.15 --tau_soft 0.6 --lr 1e-4 --wd 1e-4 --batch 32 --epochs 30"
LOG=emo_out/text_asr_run.log
mkdir -p emo_out

ts() { date +%m-%d\ %H:%M:%S; }

run_job() {
  local name="$1" extra="$2"
  echo "=== [$(ts)] START ${name} ${extra} ===" >> "$LOG"
  if $PY train_badh.py --name "$name" --seeds "$SEEDS" $extra >> "$LOG" 2>&1; then
    echo "=== [$(ts)] DONE  ${name} ===" >> "$LOG"
  else
    echo "=== [$(ts)] FAIL  ${name} (exit $?) ===" >> "$LOG"
  fi
}

# ---- 前置：生成 gold⊕ASR 拼接文本向量 bgebcat（若缺失）----
if [ ! -f emo_out/bgebcat_train.npy ]; then
  $PY - <<'PREP'
import numpy as np, json
for sp in ("train", "valid", "test"):
    v1 = np.load(f"emo_out/bgeb_{sp}.npy"); u1 = json.load(open(f"emo_out/bgeb_{sp}_uid.json"))
    v2 = np.load(f"emo_out/bgeb_asr_{sp}.npy"); u2 = json.load(open(f"emo_out/bgeb_asr_{sp}_uid.json"))
    assert set(u1) == set(u2)
    m = {u: i for i, u in enumerate(u2)}
    idx = [m[u] for u in u1]
    np.save(f"emo_out/bgebcat_{sp}.npy", np.concatenate([v1, v2[idx]], 1).astype(np.float32))
    json.dump(u1, open(f"emo_out/bgebcat_{sp}_uid.json", "w"))
    print("bgebcat", sp, "ok")
PREP
fi

echo "########## TEXT/ASR/LP MATRIX $(ts) ##########" >> "$LOG"

# 1) 基线复刻：gold 文本语义 bgeb（确定性校验：应复现 rp_025_0.15_0.6o）
run_job "ta_gold" "$CH"
# 2) ASR 文本替换 gold（真实 ASR 误差影响）
run_job "ta_asr" "$CH --text bgeb_asr"
# 3) gold ⊕ ASR 拼接（语义 + ASR 文本内容）
run_job "ta_goldasr" "$CH --text bgebcat"
# 4) 无文本（a+v，文本分支贡献）
run_job "ta_av" "$CH --mods av"
# 5) 语音概率注入 · 无文本（hemo + CTC 后验概率，无显式文本）
run_job "ta_lp_av" "$CH --mods av --use_lp 1"
# 6) 语音概率 + ASR 文本（hemo+lp + bgeb_asr）
run_job "ta_lp_asr" "$CH --text bgeb_asr --use_lp 1"
# 7) 语音概率 + gold ⊕ ASR 全量
run_job "ta_lp_goldasr" "$CH --text bgebcat --use_lp 1"

echo "########## TEXT/ASR/LP MATRIX DONE $(ts) ##########" >> "$LOG"
