#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prep_annogate.py —— AnnoGate-Emo 数据准备（视频原始帧版）

把 CH-SIMS v2.0 pkl 的原始视频帧 (N,232,177) 按 frames uid 顺序对齐并缓存为 fp16，
供 Bi-GRU 帧级编码使用（train_annogate.py --bigru 1）。
输出：/home/ubuntu/mulEMO/data/annogate/{train,valid,test}_vis.npz
"""
import os, json, pickle, time
import numpy as np

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/data/annogate"


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    print("load pkl ...", flush=True)
    with open(f"{BASE}/data/CHSims_unaligned_s.pkl", "rb") as f:
        d = pickle.load(f)
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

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
            raise RuntimeError(f"{split}: {len(miss)} 个 uid 在 pkl 里找不到 id")
        rows = np.array([id2row[meta[u]["id"]] for u in uid])

        vis = blk["vision"][rows].astype(np.float16)          # (N,232,177)
        vlen = blk["vision_lengths"][rows].astype(np.float32)
        np.savez_compressed(f"{OUT}/{split}_vis.npz",
                            uid=np.array(uid), vis=vis, vlen=vlen)
        print(f"  {split}: n={len(uid)} vis{vis.shape} vlen[{vlen.min():.0f},{vlen.max():.0f}] "
              f"({time.time()-t0:.1f}s)", flush=True)

    print("done", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
