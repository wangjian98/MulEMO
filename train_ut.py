#!/usr/bin/env python3
"""
train_ut.py —— U1 + 外部文本语义（U-T 线）  [2026-10-26]

在 U1 修订版骨架（train_u1v2.py）上新增一路：**骨干之外的语义**（外部中文文本编码器句向量）。
这是 U1 调整方案第 3 条「第二路不选情绪+语义冗余对，而选骨干里没有的语义」的唯一未试项。

语义模式：
  none      : 纯音频（对照：L48 单流 = 现有 U4 基线 0.7076 / macro_f1 0.5896）
  textonly  : 纯文本（基线：文本本身能判多少情绪）
  text      : 音频 + 文本（早融合 concat）
  textppg   : 音频 + 文本 + 末层语义 PPG（三路，验证叠加是否还有空间）

保留 U4 方法论（不动结构也能拿到的真实增益来源）：
  · 类别加权 CE（cw）—— 对冲 8.5% 的中间类
  · 按 valid macro_f1 选 epoch（f1sel）
  · valid 上拟合 logit 偏置做后验校准（calib）
  · 三种解码口径同时报：argmax_accsel / argmax_f1sel / calib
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


class TextEmb:
    """外部文本句向量，按 frames 的 uid 顺序对齐"""

    def __init__(self, tag, frames_tag):
        self.tag = tag
        self.frames_tag = frames_tag
        self.by_split = {}
        for sp in ("train", "valid", "test"):
            p = f"{OUT}/{tag}_{sp}.npy"
            if not os.path.exists(p):
                continue
            v = np.load(p)
            uids = json.load(open(f"{OUT}/{tag}_{sp}_uid.json"))
            self.by_split[sp] = (v, {u: i for i, u in enumerate(uids)})

    def aligned(self, split_name, frame_uids):
        v, m = self.by_split[split_name]
        return np.stack([v[m[u]] for u in frame_uids])


class UT(nn.Module):
    def __init__(self, d_in, d=128, dropout=0.3, n_cls=3, sem="none", ppg_d=64,
                 rand_seed=1234, vocab=25020, head="attn_max", d_text=768, dt=128):
        super().__init__()
        self.sem = sem
        self.head_kind = head
        self.d = d
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU())
        if sem in ("ppg", "textppg"):
            g = torch.Generator().manual_seed(rand_seed)
            R = torch.randn(vocab, ppg_d, generator=g) / (ppg_d ** 0.5)
            self.register_buffer("R", R.to(torch.float32))
            self.ppg_proj = nn.Sequential(nn.LayerNorm(ppg_d), nn.Linear(ppg_d, d), nn.GELU())
        if sem in ("text", "textonly", "textppg"):
            self.txt_proj = nn.Sequential(nn.LayerNorm(d_text), nn.Linear(d_text, dt), nn.GELU())
        d_out = 0
        if sem != "textonly":
            d_out += 2 * d
        if sem == "textppg":
            d_out += 2 * d
        if sem in ("text", "textonly", "textppg"):
            d_out += dt
        self.d_out = d_out
        if head == "attn_max":
            self.q = nn.Parameter(torch.randn(1, d) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.clf = nn.Sequential(nn.Linear(d_out, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, n_cls))
        self.val = nn.Sequential(nn.Linear(d_out, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))

    def _attn_pool(self, z, mask):
        B, T, d = z.shape
        q = self.q.expand(B, -1, -1)
        scores = (z * q).sum(-1) / (d ** 0.5)
        scores = scores.masked_fill(mask < 0.5, -1e4)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return (z * w).sum(1)

    def _pool(self, z, mask):
        if self.head_kind == "attn_max":
            mx = z.masked_fill(mask.unsqueeze(-1) == 0, -1e4).max(1).values
            return torch.cat([self._attn_pool(z, mask), mx], -1)
        return self._attn_pool(z, mask)

    def _ppg_feat(self, ids, lp, mask):
        w = torch.softmax(lp, dim=-1)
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

    def forward(self, memo, ids, lp, mask, tx=None):
        feats = []
        if self.sem != "textonly":
            m = mask.unsqueeze(-1)
            z = self.proj(memo) * m
            feats.append(self._pool(self.drop(z), mask))
        if self.sem == "textppg":
            p = self._ppg_feat(ids, lp, mask)
            feats.append(self._pool(self.drop(p), mask))
        if self.sem in ("text", "textonly", "textppg"):
            t = self.txt_proj(tx)
            feats.append(self.drop(t))
        feat = torch.cat(feats, -1)
        return self.clf(feat), self.val(feat).squeeze(-1)


def collate(batch, layers, sem, tx_list, maxT=160, train=True, rng=None):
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
        if sem == "textppg":
            ids, lp = it["ids"], it["lp"]
            I.append(ids[:T].astype(np.int64)); L.append(lp[:T].astype(np.float32))
    T = max(x.shape[0] for x in H)
    d = H[0].shape[1]
    X = np.zeros((len(H), T, d), np.float32)
    M = np.zeros((len(H), T), np.float32)
    for i, h in enumerate(H):
        X[i, :len(h)] = h; M[i, :len(h)] = 1.0
    TX = torch.from_numpy(np.stack(tx_list).astype(np.float32)) if tx_list is not None else None
    if sem == "textppg":
        K = I[0].shape[1]
        Ii = np.zeros((len(H), T, K), np.int64)
        Ll = np.full((len(H), T, K), -20.0, np.float32)
        for i, (ids, lp) in enumerate(zip(I, L)):
            Ii[i, :len(ids)] = ids; Ll[i, :len(lp)] = lp
        return (torch.from_numpy(X), torch.from_numpy(Ii), torch.from_numpy(Ll),
                torch.from_numpy(M), TX)
    return (torch.from_numpy(X), None, None, torch.from_numpy(M), TX)


def gather(model, split, args, dev, rng, tx=None):
    model.eval()
    LG, VP = [], []
    with torch.no_grad():
        for i in range(split.n):
            txl = None if tx is None else [tx[i]]
            h, ids, lp, mask, txb = collate([split.get(i)], args.layers, args.sem, txl,
                                            args.maxt, False, rng)
            h, mask = h.to(dev), mask.to(dev)
            if ids is not None:
                ids, lp = ids.to(dev), lp.to(dev)
            if txb is not None:
                txb = txb.to(dev)
            lg, vp = model(h, ids, lp, mask, txb)
            LG.append(lg.cpu().numpy()); VP.append(vp.cpu().numpy())
    return np.concatenate(LG), np.concatenate(VP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--layers", default="48")
    ap.add_argument("--sem", default="text", choices=["none", "text", "textonly", "textppg"])
    ap.add_argument("--text", default="bges", help="文本特征 tag（emo_out/{tag}_{split}.npy）")
    ap.add_argument("--head", default="attn_max", choices=["attn", "attn_max"])
    ap.add_argument("--losses", default="ce,cw")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed_list", default="", help="逗号分隔显式 seed 列表，优先于 --seeds 计数")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dt", type=int, default=128)
    ap.add_argument("--ppg_d", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--val_w", type=float, default=0.5)
    ap.add_argument("--maxt", type=int, default=160)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--vocab", type=int, default=0)
    ap.add_argument("--out", default="ut_results.json")
    args = ap.parse_args()

    args.layers = [int(x) for x in args.layers.split(",")]
    tr = E.Split("train", args.frames); va = E.Split("valid", args.frames); te = E.Split("test", args.frames)
    tx = None
    d_text = 0
    if args.sem in ("text", "textonly", "textppg"):
        T = TextEmb(args.text, args.frames)
        tx = {"train": T.aligned("train", tr.uid), "valid": T.aligned("valid", va.uid),
              "test": T.aligned("test", te.uid)}
        d_text = tx["train"].shape[1]
    print(f"layers={args.layers} sem={args.sem} text={args.text} d_text={d_text} head={args.head} "
          f"train={tr.n} valid={va.n} test={te.n}", flush=True)

    if args.vocab <= 0 and args.sem == "textppg":
        mx = 0
        for sp in (tr, va, te):
            if sp.ids.size and sp.ids.shape[-1] > 1:
                mx = max(mx, int(sp.ids.max()))
        args.vocab = mx + 1
        print(f"vocab(auto)={args.vocab}", flush=True)

    dev = args.device
    d_in = D_HEMO * len(args.layers)
    out = []

    seed_list = [int(x) for x in args.seed_list.split(",") if x.strip()] or list(range(args.seeds))
    for loss_kind in args.losses.split(","):
        for seed in seed_list:
            rng = random.Random(seed)
            np.random.seed(seed); torch.manual_seed(seed)
            model = UT(d_in, args.d, args.dropout, 3, args.sem, args.ppg_d,
                       vocab=args.vocab, head=args.head, d_text=max(d_text, 1),
                       dt=args.dt).to(dev)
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
                    txl = None if tx is None else [tx["train"][i] for i in b]
                    h, ids, lp, mask, txb = collate(items, args.layers, args.sem, txl, args.maxt, True, rng)
                    h, mask = h.to(dev), mask.to(dev)
                    if ids is not None:
                        ids, lp = ids.to(dev), lp.to(dev)
                    if txb is not None:
                        txb = txb.to(dev)
                    y = torch.tensor(tr.label[b], device=dev, dtype=torch.long)
                    yv = torch.tensor(tr.valence[b], device=dev, dtype=torch.float32)
                    lg, vp = model(h, ids, lp, mask, txb)
                    loss = F.cross_entropy(lg, y, weight=wc)
                    if args.val_w > 0:
                        loss = loss + args.val_w * F.smooth_l1_loss(vp, yv)
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if sch.last_epoch < steps - 1:
                        sch.step()

                vl, vv = gather(model, va, args, dev, rng, tx["valid"] if tx else None)
                vm = E.eval_metrics(vl, vv, va.label, va.valence)
                if vm["acc"] > best_acc["acc"]:
                    best_acc = {"acc": vm["acc"], "f1": vm["macro_f1"], "ep": ep,
                                "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
                if vm["macro_f1"] > best_f1["f1"]:
                    best_f1 = {"f1": vm["macro_f1"], "acc": vm["acc"], "ep": ep,
                               "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
                if ep % 10 == 0 or ep == args.epochs - 1:
                    print(f"  [{args.sem}|{loss_kind}|s{seed}] ep{ep} loss={float(loss):.4f} "
                          f"valid_acc={vm['acc']:.4f} valid_f1={vm['macro_f1']:.4f}", flush=True)

            res = {"layers": args.layers, "sem": args.sem, "text": args.text, "head": args.head,
                   "loss": loss_kind, "seed": seed,
                   "valid_best_acc": {"acc": best_acc["acc"], "f1": best_acc["f1"], "ep": best_acc["ep"]},
                   "valid_best_f1": {"f1": best_f1["f1"], "acc": best_f1["acc"], "ep": best_f1["ep"]}}

            for tag, best in (("argmax_accsel", best_acc), ("argmax_f1sel", best_f1)):
                model.load_state_dict(best["state"])
                tl, tv = gather(model, te, args, dev, rng, tx["test"] if tx else None)
                res[tag] = E.eval_metrics(tl, tv, te.label, te.valence)

            model.load_state_dict(best_f1["state"])
            vl, vv = gather(model, va, args, dev, rng, tx["valid"] if tx else None)
            tl, tv = gather(model, te, args, dev, rng, tx["test"] if tx else None)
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
