#!/usr/bin/env python3
"""
多层情绪特征融合（模型级）—— U1 的正确改造版

U1 原设计：Hemo(中间层) + Hppg(末层语义) → CMA
本实验检验的替代方案：Hemo(多层情绪特征拼接) → 注意力池化
  动机：L12 组显示 concat(情绪+语义) 在弱情绪层上有 +1.3 点增益
        说明"第二路信息"有价值；那第二路如果换成另一个情绪层呢？
        （不同深度的情绪层携带不同粒度的情绪信息，不是语义重复）

用法：--layers 36,48 表示把 L36 与 L48 的帧级特征在特征维拼接
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emo_core as E

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"


class ML(nn.Module):
    """多层情绪特征 + 帧级注意力池化（U3 的 attn_max 读法）"""

    def __init__(self, d_in, d=128, n_cls=3, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU())
        self.attn = nn.Linear(d, 1)
        self.clf = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d, n_cls))
        self.val = nn.Linear(2 * d, 1)

    def forward(self, h, mask):
        m = mask.unsqueeze(-1)
        z = self.proj(h) * m
        a = self.attn(z).squeeze(-1)
        a = a.masked_fill(mask < 0.5, -1e4)
        w = torch.softmax(a, dim=1).unsqueeze(-1)
        att = (z * w).sum(1)
        mx = z.masked_fill(m == 0, -1e4).max(1).values
        feat = torch.cat([att, mx], -1)
        return self.clf(feat), self.val(feat).squeeze(-1)


def collate_ml(batch, layers, maxT=160, train=True, rng=None):
    H, M = [], []
    for it in batch:
        hs = [it["hemo"][l] for l in layers]
        T = min(hs[0].shape[0], maxT)
        if train and T > 32:
            st = rng.randint(0, max(1, T - 32))
            T = min(T, st + rng.randint(48, maxT)) if T > 48 else T
        seg = np.concatenate([h[:T].astype(np.float32) for h in hs], axis=1)
        if train and T > 10:
            nm = max(1, int(T * 0.08))
            for p in rng.choice(range(T), nm, replace=False):
                seg[p] = 0.0
        H.append(seg)
        M.append(np.ones(T, np.float32))
    T = max(x.shape[0] for x in H)
    d = H[0].shape[1]
    X = np.zeros((len(H), T, d), np.float32)
    MK = np.zeros((len(H), T), np.float32)
    for i, (x, m) in enumerate(zip(H, M)):
        X[i, :len(x)] = x
        MK[i, :len(m)] = m
    return (torch.from_numpy(X), torch.from_numpy(MK))


def macro_f1(pred, y):
    f1s = []
    for c in range(3):
        tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def metrics(pred, valpred, y, yv):
    out = {"acc": float((pred == y).mean()), "macro_f1": macro_f1(pred, y)}
    rec = []
    for c in range(3):
        m = y == c
        rec.append(float((pred[m] == c).mean()) if m.sum() else 0.0)
    out["per_class_recall"] = rec
    if valpred is not None:
        for k, thr in (("mae", 0.0), ("acc2", 0.5), ("acc3", 0.25), ("acc5", 0.15)):
            out[k] = float((np.abs(valpred - yv) <= (thr if k != "mae" else 0.0)).mean()) if k == "mae" \
                else float((np.abs(valpred - yv) <= thr).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="48")
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--losses", default="ce,cw")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--val_w", type=float, default=0.5)
    ap.add_argument("--maxt", type=int, default=160)
    ap.add_argument("--out", default="ml_results.json")
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",")]
    tr = E.Split("train", args.frames); va = E.Split("valid", args.frames); te = E.Split("test", args.frames)
    print(f"layers={layers} frames={args.frames} train={tr.n} valid={va.n} test={te.n}", flush=True)
    d_in = 512 * len(layers)
    dev = "cuda:0"
    out = []

    for loss_kind in args.losses.split(","):
        for seed in range(args.seeds):
            torch.manual_seed(seed); np.random.seed(seed); random_state = seed
            import random as _r; _r.seed(seed)
            rng = np.random.RandomState(seed)
            model = ML(d_in, args.d, 3, args.dropout).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
            n_tr = tr.n
            steps = max(1, n_tr // args.batch) * args.epochs
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.3)
            cnt = np.bincount(tr.label, minlength=3).astype(np.float32)
            w = (cnt.sum() / (3 * cnt)) if loss_kind == "cw" else np.ones(3, np.float32)
            wc = torch.tensor(w, device=dev, dtype=torch.float32)
            print(f"[ml|{loss_kind}|s{seed}] cnt={cnt.tolist()} w={[round(x,3) for x in w.tolist()]}", flush=True)

            idx = np.arange(n_tr)
            best = {"acc": -1}
            for ep in range(args.epochs):
                model.train()
                rng.shuffle(idx)
                for bi in range(0, n_tr - args.batch + 1, args.batch):
                    b = idx[bi:bi + args.batch]
                    items = [tr.get(int(i)) for i in b]
                    h, mask = collate_ml(items, layers, args.maxt, True, rng)
                    h, mask = h.to(dev), mask.to(dev)
                    y = torch.tensor(tr.label[b], device=dev, dtype=torch.long)
                    yv = torch.tensor(tr.valence[b], device=dev, dtype=torch.float32)
                    lg, vp = model(h, mask)
                    loss = F.cross_entropy(lg, y, weight=wc)
                    if args.val_w > 0:
                        loss = loss + args.val_w * F.smooth_l1_loss(vp, yv)
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if sch.last_epoch < steps - 1: sch.step()

                model.eval()
                with torch.no_grad():
                    def infer(sp):
                        P, V, Y, YV = [], [], [], []
                        for i in range(sp.n):
                            h, mask = collate_ml([sp.get(i)], layers, args.maxt, False, None)
                            lg, vp = model(h.to(dev), mask.to(dev))
                            P.append(lg.argmax(1).cpu().numpy()); V.append(vp.cpu().numpy())
                            Y.append(sp.label[i]); YV.append(sp.valence[i])
                        return (np.concatenate(P), np.concatenate(V),
                                np.array(Y), np.array(YV))
                    vpred, vvalp, vy, vyv = infer(va)
                    m = metrics(vpred, vvalp, vy, vyv)
                if m["acc"] > best["acc"]:
                    best = {"acc": m["acc"], "f1": m["macro_f1"], "ep": ep,
                            "rec": m["per_class_recall"], "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
                if ep % 10 == 0 or ep == args.epochs - 1:
                    print(f"  [ml|{loss_kind}|s{seed}] ep{ep} loss={float(loss):.4f} "
                          f"valid_acc={m['acc']:.4f} valid_f1={m['macro_f1']:.4f}", flush=True)

            model.load_state_dict(best["state"]); model.eval()
            with torch.no_grad():
                def infer2(sp):
                    P, V, Y, YV = [], [], [], []
                    for i in range(sp.n):
                        h, mask = collate_ml([sp.get(i)], layers, args.maxt, False, None)
                        lg, vp = model(h.to(dev), mask.to(dev))
                        P.append(lg.argmax(1).cpu().numpy()); V.append(vp.cpu().numpy())
                        Y.append(sp.label[i]); YV.append(sp.valence[i])
                    return (np.concatenate(P), np.concatenate(V),
                            np.array(Y), np.array(YV))
                tpred, tvalp, ty, tyv = infer2(te)
                res = {"layers": layers, "loss": loss_kind, "seed": seed,
                       "argmax_accsel": metrics(tpred, tvalp, ty, tyv),
                       "valid_best": {"acc": best["acc"], "f1": best["f1"], "ep": best["ep"]}}
                # 后验校准：valid 上拟合 logit 偏置
                model.eval()
                with torch.no_grad():
                    vlogits = []
                    for i in range(va.n):
                        h, mask = collate_ml([va.get(i)], layers, args.maxt, False, None)
                        lg, _ = model(h.to(dev), mask.to(dev))
                        vlogits.append(lg.cpu().numpy())
                    vlogits = np.concatenate(vlogits)
                bestB, bestF1 = None, -1
                for b1 in np.arange(-1.0, 1.01, 0.1):
                    for b2 in np.arange(-1.0, 1.01, 0.1):
                        tl = vlogits.copy(); tl[:, 1] += b1; tl[:, 2] += b2
                        f1 = macro_f1(tl.argmax(1), vy)
                        if f1 > bestF1: bestF1, bestB = f1, (b1, b2)
                b1, b2 = bestB
                tl = tpred.copy()
                # 用 test logits 重新算
                with torch.no_grad():
                    tlogits = []
                    for i in range(te.n):
                        h, mask = collate_ml([te.get(i)], layers, args.maxt, False, None)
                        lg, _ = model(h.to(dev), mask.to(dev))
                        tlogits.append(lg.cpu().numpy())
                    tlogits = np.concatenate(tlogits)
                tl2 = tlogits.copy(); tl2[:, 1] += b1; tl2[:, 2] += b2
                res["calib"] = metrics(tl2.argmax(1), tvalp, ty, tyv)
                res["calib_bias"] = [float(b1), float(b2)]
            out.append(res)
            json.dump(out, open(f"{OUT}/{args.out}", "w"), indent=2, ensure_ascii=False)
            print(f">>> ml|layers={layers}|{loss_kind}|s{seed} accsel acc={res['argmax_accsel']['acc']:.4f} "
                  f"f1={res['argmax_accsel']['macro_f1']:.4f} | calib acc={res['calib']['acc']:.4f} "
                  f"f1={res['calib']['macro_f1']:.4f}", flush=True)
    print("saved -> " + f"{OUT}/{args.out}", flush=True)


if __name__ == "__main__":
    main()
