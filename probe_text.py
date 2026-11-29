#!/usr/bin/env python3
"""
probe_text.py —— 纯文本语义的信息量探针  [U-T 线 · 阶段 A]

问题：外部文本句向量单独能判出多少情绪？（valid acc / macro_f1）
对照基准（已有结论）：
  · 骨干内生 char-PPG 单流   0.6019
  · 外生 phone-PPG 单流      0.5206
  · 音频 L48 单流（模型级）  0.7018~0.7076
若文本单流明显高于 PPG 单流 → 「外接语义」这条路值得继续。

MLP 探针：LayerNorm → Linear(d,256) → GELU → Dropout → Linear(256,3)
3 seeds，报 valid acc / macro_f1 / 中间类召回。
"""
import os, sys, json, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
DATA = f"{BASE}/data/u1_dataset.jsonl"


def load(tag, sp):
    v = np.load(f"{OUT}/{tag}_{sp}.npy")
    uids = json.load(open(f"{OUT}/{tag}_{sp}_uid.json"))
    meta = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA, encoding="utf-8")}
    y = np.array([meta[u]["label"] for u in uids])
    return v, y


def metrics(logits, y):
    pred = logits.argmax(1)
    acc = float((pred == y).mean())
    rec = []
    for c in range(3):
        m = y == c
        rec.append(float((pred[m] == c).mean()) if m.sum() else 0.0)
    f1s = []
    for c in range(3):
        tp = float(((pred == c) & (y == c)).sum())
        fp = float(((pred == c) & (y != c)).sum())
        fn = float(((pred != c) & (y == c)).sum())
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1e-9))
    return acc, float(np.mean(f1s)), rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    dev = "cuda:0"
    Xtr, ytr = load(args.tag, "train")
    Xva, yva = load(args.tag, "valid")
    d = Xtr.shape[1]
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd
    print(f"tag={args.tag} d={d} train={Xtr.shape} valid={Xva.shape}", flush=True)

    out = []
    for seed in range(args.seeds):
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        model = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(),
                              nn.Dropout(0.3), nn.Linear(256, 3)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        Xt = torch.tensor(Xtr, device=dev); yt = torch.tensor(ytr, device=dev)
        bs = 64
        steps = max(1, len(yt) // bs) * args.epochs
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.3)
        best = None
        for ep in range(args.epochs):
            model.train()
            idx = torch.randperm(len(yt), device=dev)
            for bi in range(0, len(yt) - bs + 1, bs):
                b = idx[bi:bi + bs]
                loss = F.cross_entropy(model(Xt[b]), yt[b])
                opt.zero_grad(); loss.backward(); opt.step()
                if sch.last_epoch < steps - 1:
                    sch.step()
            model.eval()
            with torch.no_grad():
                lg = model(torch.tensor(Xva, device=dev)).cpu().numpy()
            a, f1, rec = metrics(lg, yva)
            if best is None or f1 > best[1]:
                best = (a, f1, rec[1], ep)
        print(f"[{args.tag}|s{seed}] valid acc={best[0]:.4f} macro_f1={best[1]:.4f} "
              f"cls1rec={best[2]:.4f} (ep{best[3]})", flush=True)
        out.append({"acc": best[0], "f1": best[1], "cls1": best[2], "ep": best[3]})
    print(f"AVG {args.tag}: acc={np.mean([o['acc'] for o in out]):.4f} "
          f"f1={np.mean([o['f1'] for o in out]):.4f} "
          f"cls1={np.mean([o['cls1'] for o in out]):.4f}", flush=True)
    json.dump(out, open(f"{OUT}/probe_text_{args.tag}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
