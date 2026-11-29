#!/usr/bin/env python3
"""
多层情绪特征拼接探针：把 L12/L28/L36/L48 的 mean+max 池化拼起来，
检验「不引语义流、只做多层情绪特征融合」能否超过单层 L48。

动机：U1 证伪的是「语义流 + CMA」。但 L12 组里 concat(+1.3点) 增益 > L48 组(+0.2点)，
说明「弱情绪层 + 补充信息」确实有互补性 —— 那就问：补充信息能不能来自其他情绪层？
"""
import json, time
import numpy as np
from sklearn.neural_network import MLPClassifier

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
DATA = f"{BASE}/data/u1_dataset.jsonl"
meta = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA, encoding="utf-8")}


def pool(layers):
    X = {}
    for split in ("train", "valid"):
        z = np.load(f"{OUT}/frames_{split}.npz")
        off = z["off"]
        uids = json.load(open(f"{OUT}/frames_{split}_uid.json"))
        feats = np.zeros((len(uids), 1024 * len(layers)), np.float32)
        for i in range(len(uids)):
            a, b = int(off[i]), int(off[i + 1])
            for j, l in enumerate(layers):
                seg = z[f"hemo_l{l}"][a:b].astype(np.float32)
                if seg.shape[0] == 0:
                    continue
                feats[i, 1024 * j: 1024 * j + 512] = seg.mean(0)
                feats[i, 1024 * j + 512: 1024 * j + 1024] = seg.max(0)
        y = np.array([meta[u]["label"] for u in uids])
        X[split] = (feats, y)
        del z
    return X


def run(tag, layers):
    t0 = time.time()
    X = pool(layers)
    (xtr, ytr), (xva, yva) = X["train"], X["valid"]
    mlp = MLPClassifier(hidden_layer_sizes=(256,), max_iter=400, random_state=0,
                        early_stopping=True, n_iter_no_change=20).fit(xtr, ytr)
    p = mlp.predict(xva)
    acc = float((p == yva).mean())
    rec1 = float((p[yva == 1] == 1).mean())
    print(f"{tag:22s} layers={layers} acc={acc:.4f} cls1rec={rec1:.4f}  ({time.time()-t0:.0f}s)",
          flush=True)


if __name__ == "__main__":
    run("L48 only", [48])
    run("L12 only", [12])
    run("L12+L48", [12, 48])
    run("L28+L48", [28, 48])
    run("L12+L28+L36+L48", [12, 28, 36, 48])
    run("L12+L36", [12, 36])
    run("L36+L48", [36, 48])
