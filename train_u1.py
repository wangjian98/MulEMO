#!/usr/bin/env python3
"""
U1 方法（2026-10-25 按协议重建版）

原 train_cma.py 已按指令删除，本文件按记忆库留存的设计重建：

  Hemo : SenseVoice-Small 中间层帧级 hidden states (T,512)  —— 情绪
  Hppg : 独立声学模型 wav2vec2-XLSR-53-espeak 的音素 CTC 帧级后验 (T,V) —— 语义
  CMA : 轻量交叉注意力（Q=Hemo, K=V=Hppg）帧级融合 → 池化 → 分类头

  变体(mode)：
    hemo   只有情绪特征（mean+max 池化 + 线性头）        ← 基线
    ppg    只有语义特征（mean+max 池化 + 线性头）
    concat 两路 pooled 直接拼接
    cma    完整 U1（交叉注意力融合）

  标签：CH-SIMS 三分类 Positive(0) / Negative(2) / Neutral(1)
  附带 valence 回归头 → 按 metricsTop 口径算 Acc-2/3/5 + MAE

  两种选型口径同时评估（这是 U4 得到的最大杠杆之一）：
    argmax_accsel : 按 valid acc 选 epoch（U1 原口径，可与历史结果对照）
    argmax_f1sel  : 按 valid macro_f1 选 epoch（U4 口径）
    calib         : valid 上拟合 logit 偏置做后验校准
  两种目标函数：ce（普通） / cw（类别加权，对冲 8.5% 的中间类）
"""
import os, sys, json, time, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emo_core as E

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
D_HEMO = E.D_HEMO


class U1(nn.Module):
    def __init__(self, mode="cma", d=128, ppg_d=64, heads=4, dropout=0.3, n_cls=3,
                 ppg_repr="randproj", rand_seed=1234, vocab=32):
        super().__init__()
        self.mode = mode
        self.d = d
        self.use_hemo = mode in ("hemo", "concat", "cma")
        self.use_ppg = mode in ("ppg", "concat", "cma")
        self.use_cma = mode == "cma"
        if self.use_hemo:
            self.hemo_proj = nn.Sequential(nn.LayerNorm(D_HEMO), nn.Linear(D_HEMO, d), nn.GELU())
        if self.use_ppg:
            g = torch.Generator().manual_seed(rand_seed)
            R = torch.randn(vocab, ppg_d, generator=g) / (ppg_d ** 0.5)
            self.register_buffer("R", R.to(torch.float32))
            self.ppg_proj = nn.Sequential(nn.LayerNorm(ppg_d), nn.Linear(ppg_d, d), nn.GELU())
        if self.use_cma:
            self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
            self.ln1 = nn.LayerNorm(d)
            self.ffn = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * 2, d))
            self.ln2 = nn.LayerNorm(d)
        clf_in = 2 * d if self.use_cma else (4 * d if mode == "concat" else 2 * d)
        self.clf = nn.Linear(clf_in, n_cls)
        self.val = nn.Linear(clf_in, 1)

    def _meanmax(self, z, mask):
        m = mask.unsqueeze(-1)
        denom = mask.sum(1, keepdim=True).clamp(min=1.0)
        mean = (z * m).sum(1) / denom
        mx = z.masked_fill(m == 0, -1e4).max(1).values
        return torch.cat([mean, mx], -1)

    def _ppg_feat(self, ids, lp, mask):
        w = torch.softmax(lp, dim=-1)                    # (B,T,K)
        R = self.R.to(ids.device)
        if self._is_tile(ids):
            # ids[t,k] == k  →  sum_k w_k * R[k] 等价于 w @ R（省掉 (B,T,K,d) 巨张量）
            s = torch.einsum("btk,kd->btd", w, R)
        else:
            mx = int(ids.max())
            if mx >= R.shape[0]:
                raise ValueError(f"ppg id out of range: max={mx} vocab={R.shape[0]}")
            proj = R[ids]                                # (B,T,K,ppg_d)
            s = (proj * w.unsqueeze(-1)).sum(2)
        p = self.ppg_proj(s) * mask.unsqueeze(-1)
        return p

    def _is_tile(self, ids):
        K = ids.shape[-1]
        if K != self.R.shape[0]:
            return False
        ar = torch.arange(K, device=ids.device, dtype=ids.dtype)
        first = ids.reshape(-1, K)[0]
        if not torch.equal(first, ar):
            return False
        return bool(torch.equal(ids, first.expand_as(ids)))

    def forward(self, memo, ids, lp, mask):
        m = mask.unsqueeze(-1)
        if self.use_cma:
            h = self.hemo_proj(memo) * m
            p = self._ppg_feat(ids, lp, mask)
            a, _ = self.attn(h, p, p, key_padding_mask=(mask < 0.5))
            z = self.ln1(h + a) * m
            z = self.ln2(z + self.ffn(z)) * m
            feat = self._meanmax(z, mask)
        else:
            feats = []
            if self.use_hemo:
                feats.append(self._meanmax(self.hemo_proj(memo) * m, mask))
            if self.use_ppg:
                feats.append(self._meanmax(self._ppg_feat(ids, lp, mask), mask))
            feat = torch.cat(feats, -1)
        return self.clf(feat), self.val(feat).squeeze(-1)


def macro_f1(pred, y):
    f1s = []
    for c in range(3):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def metrics(pred, valpred, y, yv):
    out = {"acc": float((pred == y).mean()), "macro_f1": macro_f1(pred, y)}
    rec = []
    for c in range(3):
        tp = int(((pred == c) & (y == c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        rec.append(round(tp / (tp + fn), 4) if tp + fn else 0.0)
    out["per_class_recall"] = rec
    if valpred is not None:
        out.update({k: v for k, v in E.eval_metrics(
            np.eye(3)[pred], valpred, y, yv).items() if k in ("mae", "acc2", "acc3", "acc5")})
    return out


def calib_bias(logits, y, lo=-3.0, hi=3.0, step=0.05):
    best = (-1.0, 0.0, 0.0, -1.0)
    L = logits.copy()
    for b1 in np.arange(lo, hi + 1e-9, step):
        for b2 in np.arange(lo, hi + 1e-9, step):
            L2 = L.copy()
            L2[:, 1] += b1
            L2[:, 2] += b2
            pred = L2.argmax(1)
            f1 = macro_f1(pred, y)
            acc = float((pred == y).mean())
            if f1 > best[0] + 1e-9 or (abs(f1 - best[0]) < 1e-9 and acc > best[3]):
                best = (f1, float(b1), float(b2), acc)
    return best[1], best[2]


def gather(model, split, args, dev, rng):
    model.eval()
    L, V = [], []
    with torch.no_grad():
        for i in range(0, split.n, 64):
            items = [split.get(j) for j in range(i, min(i + 64, split.n))]
            memo, ids, lp, mask = E.collate(items, args.layer, args.maxt, False, rng)
            memo, ids, lp, mask = memo.to(dev), ids.to(dev), lp.to(dev), mask.to(dev)
            lg, vp = model(memo, ids, lp, mask)
            L.append(lg.cpu()); V.append(vp.cpu())
    return torch.cat(L).numpy(), torch.cat(V).numpy()


def train_one(mode, loss_kind, tr, va, te, args, seed=0):
    rng = random.Random(seed)
    np.random.seed(seed); torch.manual_seed(seed)
    dev = args.device
    model = U1(mode=mode, d=args.d, ppg_d=args.ppg_d, heads=args.heads,
               dropout=args.dropout, vocab=args.vocab).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * (tr.n // args.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.2)
    ytr = torch.tensor(tr.label, device=dev)
    vtr = torch.tensor(tr.valence, device=dev, dtype=torch.float32)
    cnt = np.bincount(tr.label, minlength=3).astype(np.float64)
    w = cnt.sum() / (3.0 * np.maximum(cnt, 1))
    wt = torch.tensor(w, dtype=torch.float32, device=dev)
    print(f"[{mode}|{loss_kind}|s{seed}] cnt={cnt.tolist()} w={np.round(w,3).tolist()}", flush=True)

    best = {"acc": -1, "f1": -1, "acc_state": None, "acc_epoch": -1, "f1_state": None, "f1_epoch": -1}
    for ep in range(args.epochs):
        model.train()
        idx = list(range(tr.n)); rng.shuffle(idx)
        tot, nb = 0.0, 0
        for i in range(0, len(idx), args.batch):
            bidx = idx[i:i + args.batch]
            items = [tr.get(j) for j in bidx]
            memo, ids, lp, mask = E.collate(items, args.layer, args.maxt, True, rng)
            memo, ids, lp, mask = memo.to(dev), ids.to(dev), lp.to(dev), mask.to(dev)
            y = ytr[bidx]; v = vtr[bidx]
            logits, valp = model(memo, ids, lp, mask)
            if loss_kind == "cw":
                loss = F.cross_entropy(logits, y, weight=wt)
            else:
                loss = F.cross_entropy(logits, y)
            loss = loss + args.val_w * F.smooth_l1_loss(valp, v)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            try: sched.step()
            except Exception: pass
            tot += float(loss.item()); nb += 1
        vl, _ = gather(model, va, args, dev, rng)
        vpred = vl.argmax(1)
        vf1 = macro_f1(vpred, va.label)
        vacc = float((vpred == va.label).mean())
        if vacc > best["acc"]:
            best.update(acc=vacc, acc_epoch=ep,
                        acc_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if vf1 > best["f1"]:
            best.update(f1=vf1, f1_epoch=ep,
                        f1_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if ep % 10 == 0:
            print(f"  [{mode}|{loss_kind}|s{seed}] ep{ep} loss={tot/max(nb,1):.4f} "
                  f"valid_acc={vacc:.4f} valid_f1={vf1:.4f}", flush=True)

    y = te.label; yv = te.valence
    res = {"mode": mode, "loss": loss_kind, "seed": seed,
           "valid_acc": best["acc"], "valid_f1": best["f1"]}
    # A) U1 原口径：按 valid acc 选 epoch
    model.load_state_dict(best["acc_state"])
    tl, tv = gather(model, te, args, dev, rng)
    res["argmax_accsel"] = metrics(tl.argmax(1), tv, y, yv)
    res["argmax_accsel_epoch"] = best["acc_epoch"]
    # B) U4 口径：按 valid macro_f1 选 epoch
    model.load_state_dict(best["f1_state"])
    tl, tv = gather(model, te, args, dev, rng)
    vlm, vvm = gather(model, va, args, dev, rng)
    res["argmax_f1sel"] = metrics(tl.argmax(1), tv, y, yv)
    res["argmax_f1sel_epoch"] = best["f1_epoch"]
    # C) 后验校准（bias 在 valid 上拟合，套到 test）
    b1, b2 = calib_bias(vlm, va.label)
    tl2 = tl.copy(); tl2[:, 1] += b1; tl2[:, 2] += b2
    res["calib"] = metrics(tl2.argmax(1), tv, y, yv)
    res["calib_bias"] = [b1, b2]
    print(f">>> {mode}|{loss_kind}|s{seed} accsel acc={res['argmax_accsel']['acc']:.4f} "
          f"f1={res['argmax_accsel']['macro_f1']:.4f} | f1sel acc={res['argmax_f1sel']['acc']:.4f} "
          f"f1={res['argmax_f1sel']['macro_f1']:.4f} | calib acc={res['calib']['acc']:.4f} "
          f"f1={res['calib']['macro_f1']:.4f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="frames_pho")
    ap.add_argument("--layer", type=int, default=48)
    ap.add_argument("--modes", default="hemo,ppg,concat,cma")
    ap.add_argument("--losses", default="ce,cw")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--ppg_d", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--val_w", type=float, default=0.5)
    ap.add_argument("--maxt", type=int, default=160)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--vocab", type=int, default=0)
    ap.add_argument("--out", default="u1_results.json")
    args = ap.parse_args()

    tr = E.Split("train", args.frames); va = E.Split("valid", args.frames); te = E.Split("test", args.frames)
    print(f"loaded train={tr.n} valid={va.n} test={te.n} frames={args.frames}", flush=True)
    if args.vocab <= 0:
        mx = 0
        for sp in (tr, va, te):
            if sp.ids.size and sp.ids.shape[-1] > 1:
                mx = max(mx, int(sp.ids.max()))
        args.vocab = mx + 1
    print(f"vocab(auto)={args.vocab}", flush=True)
    out = []
    for loss_kind in args.losses.split(","):
        for mode in args.modes.split(","):
            for s in range(args.seeds):
                out.append(train_one(mode, loss_kind, tr, va, te, args, seed=s))
                json.dump(out, open(f"{OUT}/{args.out}", "w"), indent=2, ensure_ascii=False)
    print("saved -> " + f"{OUT}/{args.out}", flush=True)


if __name__ == "__main__":
    main()
