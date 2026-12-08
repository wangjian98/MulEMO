#!/bin/bash
# run_badh_10s.sh — 10 seeds 显著性加固（BADH 文档 §2.6/§5.5）
# 新增 5 种子：7,13,99,2025,888（与原 42/123/777/2024/31415 合并成 10 seeds）
# BADH 侧 5 配置（冠军/次优/主/单头/doc）+ 基线侧 A0 与 st10w3（train_annogate.py）
# 输出 *_x5.json，跑完后由 merge_10seeds.py 合并成 10 seeds 文件
set -u
cd /home/ubuntu/mulEMO
PY=/home/ubuntu/campus-multimodal/.venv/bin/python3
AG=$PY
SEEDS5="7,13,99,2025,888"
LOG=emo_out/badh_10s.log
mkdir -p emo_out
NW=3

ts() { date +%m-%d\ %H:%M:%S; }

run_job() {
  local name="$1"; shift
  echo "=== [$(ts)] START ${name} ===" >> "$LOG"
  if $PY train_badh.py --name "$name" --seeds "$SEEDS5" "$@" >> "$LOG" 2>&1; then
    echo "=== [$(ts)] DONE  ${name} ===" >> "$LOG"
  else
    echo "=== [$(ts)] FAIL  ${name} (exit $?) ===" >> "$LOG"
  fi
}

run_ag() {
  local name="$1"; shift
  echo "=== [$(ts)] START ${name} (annogate) ===" >> "$LOG"
  if $AG train_annogate.py --name "$name" --seeds "$SEEDS5" "$@" >> "$LOG" 2>&1; then
    echo "=== [$(ts)] DONE  ${name} ===" >> "$LOG"
  else
    echo "=== [$(ts)] FAIL  ${name} (exit $?) ===" >> "$LOG"
  fi
}

ZERO="--lam_g 0 --lam_ord 0 --lam_mod 0 --lam_mval 0 --lam_conf 0"

echo "########## BADH 10SEEDS RUN $(ts) ##########" >> "$LOG"

# BADH 侧（5 配置 × 新 5 seeds）
run_job "rp_025_0.15_0.6o_x5" --v0 0.25 --sigma 0.15 --tau_soft 0.6 --lr 1e-4 --wd 1e-4 --batch 32 --epochs 30 &
while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
run_job "rp_025_0.10_0.3o_x5" --v0 0.25 --sigma 0.10 --tau_soft 0.3 --lr 1e-4 --wd 1e-4 --batch 32 --epochs 30 &
while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
run_job "badh_doc_x5" --lr 1e-4 --wd 1e-4 --batch 32 --epochs 30 &
while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
run_job "badh_main_x5" &
while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
run_job "badh_single_x5" --head single &
while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
wait
echo "########## BADH SIDE DONE $(ts) ##########" >> "$LOG"

# 基线侧（train_annogate.py，同种子）
run_ag "A0_x5" --arch gf --gate none --epochs 50 &
while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
run_ag "st10w3_x5" --plain 1 --bigru 1 --soft_tau 1.0 --neutral_w 3 $ZERO --epochs 50 &
while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do wait -n; done
wait
echo "########## 10SEEDS ALL DONE $(ts) ##########" >> "$LOG"
