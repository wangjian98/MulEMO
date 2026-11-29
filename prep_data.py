#!/usr/bin/env python3
"""
方法 U1 数据准备：从 CH-SIMS v2 的 pkl 抽出 wav 路径 + 标签，写成 jsonl。

标签口径（王建指令）：
  HAPPY        -> 正向 (Positive)
  SAD / ANGRY  -> 负面 (Negative)
  NEUTRAL      -> 中性 (Neutral)
CH-SIMS v2 原始标注只有 3 类（Positive/Neutral/Negative），不区分 SAD 与 ANGRY，
因此"负类"= 数据集的 Negative，等价于 SAD∪ANGRY 的合并口径。

同时保留 valence(=regression_labels) 及 A/V/T 分模态回归标签，用于复算
metricsTop 的 Acc-2 / Acc-3 / Acc-5 / MAE。
"""
import pickle, json, os, sys

BASE = "/home/ubuntu/mulEMO"
PKL = f"{BASE}/data/CHSims_unaligned_s.pkl"
WAVE_DIR = f"{BASE}/data/raw/wave"
OUT = f"{BASE}/data/u1_dataset.jsonl"

LAB2ID = {"Negative": 0, "Neutral": 1, "Positive": 2}
ID2LAB = {0: "Negative", 1: "Neutral", 2: "Positive"}

def main():
    with open(PKL, "rb") as f:
        d = pickle.load(f)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    n = 0
    missing = []
    with open(OUT, "w", encoding="utf-8") as fo:
        for split in ("train", "valid", "test"):
            s = d[split]
            ids = [str(x) for x in s["id"]]
            ann = [str(x) for x in s["annotations"]]
            rl = [float(x) for x in s["regression_labels"]]
            rla = [float(x) for x in s["regression_labels_A"]]
            rlv = [float(x) for x in s["regression_labels_V"]]
            rlt = [float(x) for x in s["regression_labels_T"]]
            raws = [str(x) for x in s["raw_text"]]
            for i in range(len(ids)):
                clip, utt = ids[i].split("$_$")
                wav = os.path.join(WAVE_DIR, clip, utt + ".wav")
                if not os.path.exists(wav):
                    missing.append(wav)
                    continue
                fo.write(json.dumps({
                    "uid": f"{split}_{i}",
                    "split": split,
                    "id": ids[i],
                    "clip": clip,
                    "utt": utt,
                    "wav": wav,
                    "ann": ann[i],
                    "label": LAB2ID[ann[i]],
                    "valence": rl[i],
                    "valence_A": rla[i],
                    "valence_V": rlv[i],
                    "valence_T": rlt[i],
                    "text": raws[i],
                }, ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} samples -> {OUT}")
    print(f"missing wav: {len(missing)}")
    for m in missing[:5]:
        print("  MISS", m)

    # 分布统计
    import collections
    cnt = collections.Counter()
    per_split = collections.defaultdict(collections.Counter)
    with open(OUT, encoding="utf-8") as fi:
        for line in fi:
            r = json.loads(line)
            cnt[r["ann"]] += 1
            per_split[r["split"]][r["ann"]] += 1
    print("total:", dict(cnt))
    for s in ("train", "valid", "test"):
        print(f"  {s}: {dict(per_split[s])}")

if __name__ == "__main__":
    main()
