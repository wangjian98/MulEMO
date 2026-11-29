#!/usr/bin/env python3
"""
dump_frames_any.py —— 通用帧特征抽取（任意 wav 列表 → 与 CH-SIMS 同口径的 frames npz）

用途：把 CASIA（外部标注数据）和 CH-SIMS v2(u)（无标注语料）的音频
抽成和 CH-SIMS 完全一致的帧特征格式，可直接喂给 train_ut2.py。

输入 jsonl 需含：uid / wav / split（可选 label / valence）
输出：emo_out/{tag}_{split}.npz + {tag}_{split}_uid.json
      （字段：hemo_l48 / ids / lp / off，与 emo_core.Split 兼容）
"""
import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import patch_fbank
patch_fbank.apply_patch()
from svext import SenseVoiceFeat, batched

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="jsonl 路径")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layers", default="48")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--maxt", type=int, default=200)
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    print(f"tag={args.tag} n={len(rows)} layers={layers}", flush=True)

    fe = SenseVoiceFeat(device="cuda:0", layers=layers)
    store = {sp: {"hemo": {l: [] for l in layers}, "ids": [], "lp": [], "off": [0], "uid": []}
             for sp in ("train", "valid", "test")}

    t0 = time.time()
    nfail = 0
    for bi, batch in enumerate(batched(rows, args.batch)):
        wavs = [r["wav"] for r in batch]
        try:
            outs = fe.encode(wavs, max_frames=args.maxt + 4)
        except Exception as e:
            print(f"[batch {bi}] FAIL {type(e).__name__}: {e}", flush=True)
            nfail += len(batch)
            continue
        for r, o in zip(batch, outs):
            sp = r.get("split", "train")
            if sp not in store:
                sp = "train"
            T = min(o["len"], args.maxt)
            st = store[sp]
            for l in layers:
                v = o[f"L{l}"].float()
                if v.size(0) > 4:
                    v = v[4:]
                v = v[:T].to(torch.float16).numpy()
                st["hemo"][l].append(v)
            p = o["ppg"].float()
            if p.size(0) > 4:
                p = p[4:]
            p = p[:T]
            if p.size(0) == 0:
                ids = np.zeros((0, args.topk), np.int32)
                lp = np.zeros((0, args.topk), np.float16)
            else:
                vals, idx = torch.topk(p, k=args.topk, dim=-1)
                ids = idx.to(torch.int32).numpy()
                lp = vals.to(torch.float16).numpy()
            st["ids"].append(ids)
            st["lp"].append(lp)
            st["off"].append(st["off"][-1] + ids.shape[0])
            st["uid"].append(r["uid"])
        if (bi + 1) % 50 == 0:
            done = (bi + 1) * args.batch
            el = time.time() - t0
            print(f"[{done}/{len(rows)}] {el:.0f}s eta={(len(rows)-done)/max(done/el,1e-9):.0f}s", flush=True)

    for sp, st in store.items():
        if not st["uid"]:
            continue
        np.savez(f"{OUT}/{args.tag}_{sp}.npz",
                 **{f"hemo_l{l}": np.concatenate(st["hemo"][l], 0) for l in layers},
                 ids=np.concatenate(st["ids"], 0) if st["ids"] else np.zeros((0, args.topk), np.int32),
                 lp=np.concatenate(st["lp"], 0) if st["lp"] else np.zeros((0, args.topk), np.float16),
                 off=np.array(st["off"], np.int64))
        json.dump(st["uid"], open(f"{OUT}/{args.tag}_{sp}_uid.json", "w"))
        print(f"saved {sp}: {len(st['uid'])} samples", flush=True)
    print(f"DONE {time.time()-t0:.0f}s nfail={nfail}", flush=True)


if __name__ == "__main__":
    main()
