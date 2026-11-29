#!/usr/bin/env python3
"""
train_u1v2.py —— U1 修订版正式脚本（2026-10-26）

保留 U1 骨架：
  冻结 ASR 骨干（SenseVoice-Small）→ 单次前向取帧级特征 → 轻量读法 → 分类头
  （不使用外部 ASR 转写、不使用文本编码器，保留 U1「一路语音」优势）

改 1：情绪特征层位置 —— 中间层(8-10块) → 末层 L48（可多选层拼接）
       依据：层扫描 L12 0.6525 / L28 0.6776 / L36 0.6831 / L48 0.7018（模型级 3 seeds）
             情绪判别力随深度单调上升，Qieemo「中间层最强」规律在 SenseVoice 上不成立
改 2：融合方式 —— CMA 交叉注意力 → concat 早融合（第二路可选：另一深度情绪层 或 末层语义PPG）
       依据：CMA 在所有层/所有口径下都未超过 concat，更未超过单流
             （L48 cw: cma 0.6854±0.0009 vs hemo 0.7028±0.0084，-1.7 点且显著）
改 3：第二路的选择 —— 不是「情绪+语义」冗余对，而是「不同深度的情绪层」或「骨干里没有的语义」
       依据：concat 增益随情绪层变强而消失（L12 +1.3 点 3/3 同号 → L48 +0.16 点不显著）
             说明语义流仅在情绪层不够强时才补充信息；在 L48 上相对骨干内生语义冗余

保留 U4 的方法论（不动模型结构的真实增益来源）：
  · 类别加权 CE（cw）—— 对冲 8.5% 的中间类
  · 按 valid macro_f1 选 epoch（f1sel）
  · valid 上拟合 logit 偏置做后验校准（calib）
  · 三种解码口径同时报：argmax_accsel / argmax_f1sel / calib

用法：
  python3 train_u1v2.py --frames frames --layer 48 --head attn_max \
      --sem none --losses ce,cw --seeds 3 --epochs 50 --out u1v2_L48.json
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


class U1v2(nn.Module):
    """
    保留 U1 骨架：帧级情绪特征 → 投影 → 读出
    改 2：第二路以 concat 早融合方式接入（不再是 CMA 交叉注意力）
      sem='none' : 单流（纯情绪）
      sem='ppg'  : 情绪 + 末层语义 PPG（骨干内生，词表 25020 字符后验）
      sem='layer': 情绪 + 另一深度的情绪层（改 3 的正解）
    """
    def __init__(self, d_in, d=128, dropout=0.3, n_cls=3,
                 sem="none", ppg_d=64, rand_seed=1234, vocab=25020,
                 head="attn_max", val_head=True):
        super().__init__()
        self.sem = sem
        self.head_kind = head
        self.d = d
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU())
        if sem == "ppg":
            g = torch.Generator().manual_seed(rand_seed)
            R = torch.randn(vocab, ppg_d, generator=g) / (ppg_d ** 0.5)
            self.register_buffer("R", R.to(torch.float32))
            self.ppg_proj = nn.Sequential(nn.LayerNorm(ppg_d), nn.Linear(ppg_d, d), nn.GELU())
            d_out = 4 * d          # 两路各 attn+max
        else:
            d_out = 2 * d
        if head == "attn_max":
            self.q = nn.Parameter(torch.randn(1, d) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.clf = nn.Sequential(nn.Linear(d_out, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, n_cls))
        self.val = nn.Sequential(nn.Linear(d_out, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))

    # ---- 帧级注意力池化（U3 attn_max 读法）----
    def _attn_pool(self, z, mask):
        B, T, d = z.shape
        q = self.q.expand(B, -1, -1)
        scores = (z * q).sum(-1) / (d ** 0.5)
        scores = scores.masked_fill(mask < 0.5, -1e4)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return (z * w).sum(1)

    def _pool(self, z, mask):
        m = mask.unsqueeze(-1)
        if self.head_kind == "attn_max":
            mx = z.masked_fill(m == 0, -1e4).max(1).values
            return torch.cat([self._attn_pool(z, mask), mx], -1)
        return self._attn_pool(z, mask)

    def _ppg_feat(self, ids, lp, mask):
        w = torch.softmax(lp, dim=-1)                    # (B,T,K)
        R = self.R.to(ids.device)
        if self._is_tile(ids):
            s = torch.einsum("btk,kd->btd", w, R)
        else:
            mx = int(ids.max())
            if mx >= R.shape[0]:
                raise ValueError(f"ppg id out of range: max={mx} vocab={R.shape[0]}")
            s = (R[ids] * w.unsqueeze(-1)).sum(2)
        return self.ppg_proj(s) * mask.unsqueeze(-1)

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
        z = self.proj(memo) * m
        feats = [self._pool(self.drop(z), mask)]
        if self.sem == "ppg":
            p = self._ppg_feat(ids, lp, mask)
            feats.append(self._pool(self.drop(p), mask))
        feat = torch.cat(feats, -1)
        return self.clf(feat), self.val(feat).squeeze(-1)


def collate(batch, layers, sem, maxT=160, train=True, rng=None):
    """多层情绪特征（改 1）+ 可选语义 PPG（改 2/3）"""
    H, I, L = [], [], []
    for it in batch:
        hs = [it["hemo"][l] for l in layers]
        T = min(hs[0].shape[0], maxT)
        if train and T > 32:
            st = rng.randint(0, max(1, T - 32))
            T = min(T, st + rng.randint(48, maxT)) if T > 48 else T
        h = np.concatenate([x[:T].astype(np.float32) for x in hs], axis=1)
        if train and T > 10:
            nm = max(1, int(T * 0.08))
            for p in rng.sample(range(T), nm):
                h[p] = 0.0
        H.append(h)
        if sem == "ppg":
            ids, lp = it["ids"], it["lp"]
            I.append(ids[:T].astype(np.int64)); L.append(lp[:T].astype(np.float32))
    T = max(x.shape[0] for x in H)
    d = H[0].shape[1]
    X = np.zeros((len(H), T, d), np.float32)
    M = np.zeros((len(H), T), np.float32)
    for i, (h, msk) in enumerate(zip(H, [np.ones(x.shape[0], np.float32) for x in H])):
        X[i, :len(h)] = h; M[i, :len(msk)] = msk
    if sem == "ppg":
        K = I[0].shape[1]
        Ii = np.zeros((len(H), T, K), np.int64)
        Ll = np.full((len(H), T, K), -20.0, np.float32)
        for i, (ids, lp) in enumerate(zip(I, L)):
            Ii[i, :len(ids)] = ids; Ll[i, :len(lp)] = lp
        return (torch.from_numpy(X), torch.from_numpy(Ii), torch.from_numpy(Ll), torch.from_numpy(M))
    return (torch.from_numpy(X), None, None, torch.from_numpy(M))


def gather(model, split, args, dev, rng):
    model.eval()
    LG, VP = [], []
    with torch.no_grad():
        for i in range(split.n):
            h, ids, lp, mask = collate([split.get(i)], args.layers, args.sem, args.maxt, False, rng)
            h, mask = h.to(dev), mask.to(dev)
            if ids is not None:
                ids, lp = ids.to(dev), lp.to(dev)
            lg, vp = model(h, ids, lp, mask)
            LG.append(lg.cpu().numpy()); VP.append(vp.cpu().numpy())
    return np.concatenate(LG), np.concatenate(VP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--layers", default="48", help="逗号分隔，如 48 或 36,48")
    ap.add_argument("--sem", default="none", choices=["none", "ppg"])
    ap.add_argument("--head", default="attn_max", choices=["attn", "attn_max"])
    ap.add_argument("--losses", default="ce,cw")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--ppg_d", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--val_w", type=float, default=0.5)
    ap.add_argument("--maxt", type=int, default=160)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--vocab", type=int, default=0)
    ap.add_argument("--out", default="u1v2_results.json")
    args = ap.parse_args()

    args.layers = [int(x) for x in args.layers.split(",")]
    tr = E.Split("train", args.frames); va = E.Split("valid", args.frames); te = E.Split("test", args.frames)
    print(f"layers={args.layers} sem={args.sem} head={args.head} frames={args.frames} "
          f"train={tr.n} valid={va.n} test={te.n}", flush=True)
    if args.vocab <= 0:
        mx = 0
        for sp in (tr, va, te):
            if args.sem == "ppg" and sp.ids.size and sp.ids.shape[-1] > 1:
                mx = max(mx, int(sp.ids.max()))
        args.vocab = mx + 1
    print(f"vocab(auto)={args.vocab}", flush=True)

    dev = args.device
    d_in = D_HEMO * len(args.layers)
    out = []

    for loss_kind in args.losses.split(","):
        for seed in range(args.seeds):
            rng = random.Random(seed)
            np.random.seed(seed); torch.manual_seed(seed)
            model = U1v2(d_in, args.d, args.dropout, 3, args.sem, args.ppg_d,
                         vocab=args.vocab, head=args.head).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
            steps = max(1, tr.n // args.batch) * args.epochs
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.3)
            cnt = np.bincount(tr.label, minlength=3).astype(np.float32)
            w = (cnt.sum() / (3 * cnt)) if loss_kind == "cw" else np.ones(3, np.float32)
            wc = torch.tensor(w, device=dev, dtype=torch.float32)
            print(f"[{args.sem}|{loss_kind}|s{seed}] cnt={cnt.tolist()} w={[round(x,3) for x in w.tolist()]}", flush=True)

            idx = list(range(tr.n))
            best_acc = {"acc": -1}
            best_f1 = {"f1": -1}
            for ep in range(args.epochs):
                model.train()
                rng.shuffle(idx)
                for bi in range(0, tr.n - args.batch + 1, args.batch):
                    b = idx[bi:bi + args.batch]
                    items = [tr.get(int(i)) for i in b]
                    h, ids, lp, mask = collate(items, args.layers, args.sem, args.maxt, True, rng)
                    h, mask = h.to(dev), mask.to(dev)
                    if ids is not None:
                        ids, lp = ids.to(dev), lp.to(dev)
                    y = torch.tensor(tr.label[b], device=dev, dtype=torch.long)
                    yv = torch.tensor(tr.valence[b], device=dev, dtype=torch.float32)
                    lg, vp = model(h, ids, lp, mask)
                    loss = F.cross_entropy(lg, y, weight=wc)
                    if args.val_w > 0:
                        loss = loss + args.val_w * F.smooth_l1_loss(vp, yv)
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if sch.last_epoch < steps - 1:
                        sch.step()

                vl, vv = gather(model, va, args, dev, rng)
                vm = E.eval_metrics(vl, vv, va.label, va.valence)
                # U4 口径 A：按 valid acc 选 epoch
                if vm["acc"] > best_acc["acc"]:
                    best_acc = {"acc": vm["acc"], "f1": vm["macro_f1"], "ep": ep,
                                "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
                # U4 口径 B：按 valid macro_f1 选 epoch
                if vm["macro_f1"] > best_f1["f1"]:
                    best_f1 = {"f1": vm["macro_f1"], "acc": vm["acc"], "ep": ep,
                               "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
                if ep % 10 == 0 or ep == args.epochs - 1:
                    print(f"  [{args.sem}|{loss_kind}|s{seed}] ep{ep} loss={float(loss):.4f} "
                          f"valid_acc={vm['acc']:.4f} valid_f1={vm['macro_f1']:.4f}", flush=True)

            res = {"layers": args.layers, "sem": args.sem, "head": args.head,
                   "loss": loss_kind, "seed": seed,
                   "valid_best_acc": {"acc": best_acc["acc"], "f1": best_acc["f1"], "ep": best_acc["ep"]},
                   "valid_best_f1": {"acc": best_f1["acc"], "f1": best_f1["f1"], "ep": best_f1["ep"]}}

            for tag, best in (("argmax_accsel", best_acc), ("argmax_f1sel", best_f1)):
                model.load_state_dict(best["state"])
                tl, tv = gather(model, te, args, dev, rng)
                res[tag] = E.eval_metrics(tl, tv, te.label, te.valence)

            # U4 口径 C：valid 上拟合 logit 偏置 → 后验校准（用 f1sel 权重）
            model.load_state_dict(best_f1["state"])
            vl, vv = gather(model, va, args, dev, rng)
            tl, tv = gather(model, te, args, dev, rng)
            bestB, bestF1 = None, -1
            for b1 in np.arange(-1.2, 1.21, 0.1):
                for b2 in np.arange(-1.2, 1.21, 0.1):
                    t2 = vl.copy(); t2[:, 1] += b1; t2[:, 2] += b2
                    f1v = E.eval_metrics(t2, None, va.label, None)["macro_f1"]
                    if f1v > bestF1:
                        bestF1, bestB = f1v, (b1, b2)
            b1, b2 = bestB
            tl2 = tl.copy(); tl2[:, 1] += b1; tl2[:, 2] += b2
            res["calib"] = E.eval_metrics(tl2, tv, te.label, te.valence)
            res["calib_bias"] = [float(b1), float(b2)]
            res["calib_valid_f1"] = float(bestF1)

            out.append(res)
            json.dump(out, open(f"{OUT}/{args.out}", "w"), indent=2, ensure_ascii=False)
            print(f">>> layers={args.layers}|sem={args.sem}|{loss_kind}|s{seed} "
                  f"accsel acc={res['argmax_accsel']['acc']:.4f} f1={res['argmax_accsel']['macro_f1']:.4f} | "
                  f"f1sel acc={res['argmax_f1sel']['acc']:.4f} f1={res['argmax_f1sel']['macro_f1']:.4f} | "
                  f"calib acc={res['calib']['acc']:.4f} f1={res['calib']['macro_f1']:.4f} "
                  f"cls1={res['calib']['per_class_recall'][1]:.4f}", flush=True)
    print("saved -> " + f"{OUT}/{args.out}", flush=True)


if __name__ == "__main__":
    main()
