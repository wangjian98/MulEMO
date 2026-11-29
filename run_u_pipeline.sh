#!/bin/bash
# run_u_pipeline.sh —— CH-SIMS v2(u) 无标注语料 → 特征 → 伪标签（自动串联）
set -e
cd /home/ubuntu/mulEMO
LOG=emo_out/u_pipeline.log
: > $LOG

echo "[$(date '+%F %T')] 等待 8 个下载 shard 完成" >> $LOG
for i in $(seq 1 600); do
  p=$(pgrep -fc fetch_raw_u.py 2>/dev/null || echo 0)
  if [ "$p" -eq 0 ]; then break; fi
  sleep 30
done
echo "[$(date '+%F %T')] 下载完成，语料 $(wc -l < emo_out/u_corpus.jsonl) 条" >> $LOG

python3 - <<'EOF' >> $LOG 2>&1
import json
rows=[json.loads(l) for l in open('emo_out/u_corpus.jsonl')]
for r in rows: r['split']='train'
open('emo_out/u_corpus_ds.jsonl','w').write('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows))
print('u 语料 dataset:', len(rows))
EOF

echo "[$(date '+%F %T')] 抽帧特征" >> $LOG
PYTHONPATH=/home/ubuntu/mulEMO/shadow venv_u1/bin/python -u dump_frames_any.py \
  --data emo_out/u_corpus_ds.jsonl --tag u --layers 36,48 --batch 8 >> $LOG 2>&1

echo "[$(date '+%F %T')] 抽文本特征" >> $LOG
export HF_HUB_DISABLE_XET=1 HF_HOME=/home/ubuntu/mulEMO/models/hf HF_ENDPOINT=https://hf-mirror.com
.venv/bin/python dump_text.py --model BAAI/bge-base-zh-v1.5 --tag bgeb_u \
  --data emo_out/u_corpus_ds.jsonl >> $LOG 2>&1

echo "[$(date '+$F %T')] 生成伪标签" >> $LOG
python3 pseudo_label.py --text bgeb --frames frames --extra_frames u \
  --corpus emo_out/u_corpus_ds.jsonl --min_conf 0.6 --require_agree 1 \
  --out u_pseudo >> $LOG 2>&1

echo "[$(date '+%F %T')] PIPELINE_DONE" >> $LOG
