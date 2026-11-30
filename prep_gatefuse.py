#!/usr/bin/env python3
"""
prep_gatefuse.py —— GateFuse-Emo 数据准备

把 CH-SIMS v2.0 pkl 里的三模态特征与情绪线（frames uid 顺序）对齐并缓存：
  视频 vision : pkl vision (N,232,177) → mean+std 池化 → 354 维
  音频 pkl 版 : pkl audio  (N,925,25)  → mean+std 池化 → 50 维（弱基线用）
  文本 pkl 版 : pkl text   (N,50,768)  → mean 池化     → 768 维（弱基线用）
  连续标签    : regression_labels (M) / _A / _V / _T
  质量代理    : vision_lengths / audio_lengths（供可靠性门使用）
  三分类标签  : 沿用情绪线 u1_dataset.jsonl 的 label（0 负 / 1 中 / 2 正）

音频主路不用 pkl 的 25 维弱特征，而用情绪线的 SenseVoice frames_*.npz（L36/L48）；
文本主路用 bge-base 句向量（bgeb_*.npy）。本脚本只负责 pkl 侧（视频 + 弱基线 + 连续标签）。

输出：/home/ubuntu/mulEMO/data/gatefuse/{train,valid,test}.npz
"""
import os, json, pickle, time
import numpy as np

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/data/gatefuse"


def pool_mean_std(x, lengths):
    """x: (N,T,D) float64; lengths: (N,) 有效帧数 → (mean, std) 各 (N,D) float32"""
    N, T, D = x.shape
    t = np.arange(T)[None, :]
    mask = (t < lengths[:, None]).astype(np.float32)
    s = x.astype(np.float32)
    denom = np.maximum(mask.sum(1, keepdims=True), 1.0)
    mean = (s * mask[:, :, None]).sum(1) / denom
    var = (((s - mean[:, None, :]) ** 2) * mask[:, :, None]).sum(1) / denom
    return mean.astype(np.float32), np.sqrt(var + 1e-8).astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    print("load pkl ...", flush=True)
    with open(f"{BASE}/data/CHSims_unaligned_s.pkl", "rb") as f:
        d = pickle.load(f)
    print(f"  loaded in {time.time()-t0:.1f}s, keys={list(d.keys())}", flush=True)

    meta = {}
    for line in open(f"{BASE}/data/u1_dataset.jsonl", encoding="utf-8"):
        r = json.loads(line)
        meta[r["uid"]] = r

    for split in ("train", "valid", "test"):
        uid = json.load(open(f"{BASE}/emo_out/frames_{split}_uid.json"))
        blk = d[split]
        id2row = {s: i for i, s in enumerate(blk["id"])}
        miss = [u for u in uid if meta[u]["id"] not in id2row]
        if miss:
            raise RuntimeError(f"{split}: {len(miss)} 个 uid 在 pkl 里找不到 id，例如 {miss[:3]}")
        rows = np.array([id2row[meta[u]["id"]] for u in uid])

        vmean, vstd = pool_mean_std(blk["vision"][rows], blk["vision_lengths"][rows])
        amean, astd = pool_mean_std(blk["audio"][rows], blk["audio_lengths"][rows])
        tmean, _ = pool_mean_std(blk["text"][rows], np.full(len(uid), blk["text"].shape[1]))

        np.savez_compressed(
            f"{OUT}/{split}.npz",
            uid=np.array(uid),
            id=np.array([meta[u]["id"] for u in uid]),
            vis_mean=vmean, vis_std=vstd,
            aud_mean=amean, aud_std=astd,
            txt_pkl=tmean,
            vlen=blk["vision_lengths"][rows].astype(np.float32),
            alen=blk["audio_lengths"][rows].astype(np.float32),
            reg_M=blk["regression_labels"][rows].astype(np.float32),
            reg_A=blk["regression_labels_A"][rows].astype(np.float32),
            reg_V=blk["regression_labels_V"][rows].astype(np.float32),
            reg_T=blk["regression_labels_T"][rows].astype(np.float32),
            label=np.array([meta[u]["label"] for u in uid]),
            valence=np.array([meta[u]["valence"] for u in uid], dtype=np.float32),
        )
        print(f"  {split}: n={len(uid)} vis{vmean.shape} aud{amean.shape} txt{tmean.shape} "
              f"vlen[{blk['vision_lengths'][rows].min()},{blk['vision_lengths'][rows].max()}] "
              f"({time.time()-t0:.1f}s)", flush=True)

    print("done", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
