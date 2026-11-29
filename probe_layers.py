#!/usr/bin/env python3
"""
层扫描探针：SenseVoice-Small 中间层 vs 末层的情绪判别力
（检验「中间层(8-10)情绪最强、末层语义最强」这条规律在我们的骨干上是否成立）

数据：emo_out/frames_{split}.npz 里已有 hemo_l12 / l28 / l36 / l48（帧级 512 维）
做法：每层做 mean+max 池化 → 在 train 拟合探针（线性 / MLP）→ 在 valid 上评
"""
import json, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
DATA = f"{BASE}/data/u1_dataset.jsonl"

meta = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA, encoding="utf-8")}


def pool_layer(layer):
    X = {}
    for split in ("train", "valid"):
        z = np.load(f"{OUT}/frames_{split}.npz")
        h = z[f"hemo_l{layer}"]
        off = z["off"]
        uids = json.load(open(f"{OUT}/frames_{split}_uid.json"))
        feats = np.zeros((len(uids), 1024), np.float32)
        for i in range(len(uids)):
            a, b = int(off[i]), int(off[i + 1])
            seg = h[a:b].astype(np.float32)
            if seg.shape[0] == 0:
                continue
            feats[i, :512] = seg.mean(0)
            feats[i, 512:] = seg.max(0)
        y = np.array([meta[u]["label"] for u in uids])
        X[split] = (feats, y)
        del z, h
    return X


def main():
    for layer in [12, 28, 36, 48]:
        t0 = time.time()
        X = pool_layer(layer)
        (xtr, ytr), (xva, yva) = X["train"], X["valid"]
        res = {}
        lr = LogisticRegression(max_iter=2000, n_jobs=-1).fit(xtr, ytr)
        res["linear"] = float((lr.predict(xva) == yva).mean())
        mlp = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, random_state=0,
                            early_stopping=True, n_iter_no_change=15).fit(xtr, ytr)
        res["mlp"] = float((mlp.predict(xva) == yva).mean())
        print(f"L{layer:2d}  linear={res['linear']:.4f}  MLP={res['mlp']:.4f}   "
              f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
