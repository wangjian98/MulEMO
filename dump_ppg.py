#!/usr/bin/env python3
"""
重建「音素级 PPG 帧」（U1 方法的语义分支）

2026-10-25：原 dump_frames_pho.py 已按指令删除，本文件按记忆库留存的协议重建。

协议（与原实现一致）：
  - 独立声学模型：facebook/wav2vec2-xlsr-53-espeak-cv-ft（音素 CTC）
  - 帧对齐：SenseVoice 保留帧 = 60ms 一跳（去 4 个 query 帧后），wav2vec2 CTC = 20ms 一跳
            → SenseVoice kept frame k 严格对齐 wav2vec2 frame 3k（整数倍，无插值）
  - 输出 ids (T,V) int32 = tile(arange(V))，lp (T,V) float16 = 帧级 log_softmax（未 top-k）
  - npz 内同时保存 hemo_l48（从 frames_{split}.npz 原样复制），保证单文件即可训练
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HOME", "/home/ubuntu/mulEMO/models/hf")

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
DATA = f"{BASE}/data/u1_dataset.jsonl"
W2V = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"


def load_audio(path, sr=16000):
    import soundfile as sf
    x, s = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if s != sr:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(s), sr)
        x = resample_poly(x, sr // g, int(s) // g).astype(np.float32)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--out", default="frames_pho")
    ap.add_argument("--layer", type=int, default=48)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from transformers import AutoFeatureExtractor, AutoModelForCTC
    proc = AutoFeatureExtractor.from_pretrained(W2V)
    model = AutoModelForCTC.from_pretrained(W2V).to(args.device).eval()
    V = int(model.config.vocab_size)
    print(f"w2v2 vocab_size={V}", flush=True)

    meta = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA, encoding="utf-8")}
    for split in ("train", "valid", "test"):
        uids = json.load(open(f"{OUT}/{args.frames}_{split}_uid.json"))
        z = np.load(f"{OUT}/{args.frames}_{split}.npz")
        hemo = z[f"hemo_l{args.layer}"]
        off = z["off"]
        T_all = np.diff(off)
        ids_all, lp_all = [], []
        t0 = time.time()
        for i, u in enumerate(uids):
            T = int(T_all[i])
            x = load_audio(meta[u]["wav"])
            iv = proc(x, sampling_rate=16000, return_tensors="pt").input_values.to(args.device)
            with torch.no_grad():
                lg = model(iv).logits[0]                     # (T2, V)
            lp = F.log_softmax(lg.float(), dim=-1).cpu().numpy().astype(np.float16)
            idx = np.arange(T) * 3                         # 3 倍对齐
            keep = idx < lp.shape[0]
            rows = lp[idx[keep]]
            if rows.shape[0] < T:
                pad = np.full((T - rows.shape[0], lp.shape[1]), -20.0, np.float16)
                rows = np.concatenate([rows, pad], 0)
            lp_all.append(rows[:T])
            ids_all.append(np.tile(np.arange(lp.shape[1]), (T, 1)).astype(np.int32))
            if (i + 1) % 200 == 0:
                el = time.time() - t0
                print(f"[{split}] {i+1}/{len(uids)} {el:.0f}s eta={(len(uids)-i-1)/(i+1)*el:.0f}s", flush=True)
        ids_arr = np.concatenate(ids_all, 0)
        lp_arr = np.concatenate(lp_all, 0)
        np.savez(f"{OUT}/{args.out}_{split}.npz",
                 **{f"hemo_l{args.layer}": hemo, "ids": ids_arr, "lp": lp_arr, "off": off})
        with open(f"{OUT}/{args.out}_{split}_uid.json", "w") as f:
            json.dump(uids, f)
        print(f"saved {args.out}_{split}.npz ids={ids_arr.shape} lp={lp_arr.shape}", flush=True)


if __name__ == "__main__":
    main()
