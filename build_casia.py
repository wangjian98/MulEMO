#!/usr/bin/env python3
"""
build_casia.py —— 把 CASIA 中文语音情感 1200 条整理成与 CH-SIMS 同口径的数据集

原始文件名形如 {id}-{emotion}-{speaker}.wav（如 201-angry-ZhaoZuoxiang.wav）
6 类 → 我们的三分类映射：
  happy → 正面(2)，valence +0.6
  angry / sad / fear → 负面(0)，valence -0.6
  neutral / surprise → 中性(1)，valence 0.0
同时保留 emotion6 字段，供多任务实验用。

输出：data/casia_dataset.jsonl
"""
import os, json, glob, collections

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
SRC = f"{BASE}/data/casia"

MAP3 = {"happy": (2, 0.6), "angry": (0, -0.6), "sad": (0, -0.6), "fear": (0, -0.6),
        "neutral": (1, 0.0), "surprise": (1, 0.0)}
EMOS = list(MAP3.keys())


def main():
    files = sorted(glob.glob(f"{SRC}/*.wav"))
    if not files:
        print("no wav found in", SRC)
        return
    rows = []
    for f in files:
        name = os.path.basename(f)
        parts = name[:-4].split("-")
        if len(parts) < 3:
            continue
        emo = parts[1]
        if emo not in MAP3:
            continue
        spk = "-".join(parts[2:])
        lab, val = MAP3[emo]
        rows.append({"uid": name[:-4], "split": "train", "wav": f, "text": "",
                     "ann": emo, "label": lab, "valence": val,
                     "valence_A": val, "valence_V": val, "valence_T": val,
                     "emotion6": emo, "speaker": spk, "emo3": EMOS.index(emo)})
    with open(f"{BASE}/data/casia_dataset.jsonl", "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("总数", len(rows))
    print("3类分布", dict(collections.Counter(r["label"] for r in rows)))
    print("6类分布", dict(collections.Counter(r["emotion6"] for r in rows)))
    print("说话人数", len(set(r["speaker"] for r in rows)))
    print("样例", rows[0])


if __name__ == "__main__":
    main()
