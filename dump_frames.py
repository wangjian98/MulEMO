#!/usr/bin/env python3
"""
Pass B：抽帧级特征落盘
  Hemo : 指定层的帧级 hidden states (T,512) fp16
  Hppg : 末层 CTC 后验的每帧 top-K 稀疏表示 (T,K) ids + logprob
两者天然同帧对齐，直接供 CMA 使用。
"""
import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import patch_fbank
patch_fbank.apply_patch()
from svext import SenseVoiceFeat, batched

BASE = "/home/ubuntu/mulEMO"
DATA = f"{BASE}/data/u1_dataset.jsonl"
OUT_DIR = f"{BASE}/emo_out"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="8,10,12")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--maxt", type=int, default=200)
    ap.add_argument("--out", default="frames")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    fe = SenseVoiceFeat(device="cuda:0", layers=layers)
    print(f"layers={layers} topk={args.topk} maxt={args.maxt} n={len(rows)}", flush=True)

    store = {sp: {"hemo": {l: [] for l in layers}, "ids": [], "lp": [], "off": [0], "uid": []}
             for sp in ("train", "valid", "test")}

    t0 = time.time()
    for bi, batch in enumerate(batched(rows, args.batch)):
        wavs = [r["wav"] for r in batch]
        try:
            outs = fe.encode(wavs, max_frames=args.maxt + 4)
        except Exception as e:
            print(f"[batch {bi}] FAIL {type(e).__name__}: {e}", flush=True)
            continue
        for r, o in zip(batch, outs):
            sp = r["split"]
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
        np.savez(f"{OUT_DIR}/{args.out}_{sp}.npz",
                 **{f"hemo_l{l}": np.concatenate(st["hemo"][l], 0) for l in layers},
                 ids=np.concatenate(st["ids"], 0) if st["ids"] else np.zeros((0, args.topk), np.int32),
                 lp=np.concatenate(st["lp"], 0) if st["lp"] else np.zeros((0, args.topk), np.float16),
                 off=np.array(st["off"], np.int64))
        with open(f"{OUT_DIR}/{args.out}_{sp}_uid.json", "w") as f:
            json.dump(st["uid"], f)
        print(f"saved {sp}: {len(st['uid'])} samples", flush=True)
    print(f"DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
