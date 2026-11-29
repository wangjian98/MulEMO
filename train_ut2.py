#!/usr/bin/env python3
"""
train_ut2.py —— U-T 线 + LLM 情绪推理特征（阶段 C）  [2026-10-27]

在 train_ut.py 基础上扩展为可插拔的**多路融合**，并支持**软标签蒸馏**：

融合路（可组合）：
  audio  : SenseVoice 帧级情绪特征（多层 concat + attn/max 池化）
  text   : 外部文本编码器句向量（bge-base）
  llmnum : LLM 情绪推理的数值特征 [p_neg, p_neu, p_pos, strength, hidden]
  llmtxt : LLM 给出的「情绪线索」文本的 bge 句向量

蒸馏（可选）：把 LLM 的三分类分布当软标签，与真标签 CE 一起训练
  loss = CE(y, weight) + λ · KL(p_llm ‖ q_model)

保留 U4 方法论：cw 类别加权 + valid macro_f1 选型 + valid 后验校准 + 三口径汇报。
"""
import os, sys, json, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emo_core as E

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
D_HEMO = E.D_HEMO


def load_vec(tag, split, frames_tag="frames"):
    """按 frames 的 uid 顺序对齐一个 {tag}_{split}.npy"""
    v = np.load(f"{OUT}/{tag}_{split}.npy")
    uids = json.load(open(f"{OUT}/{tag}_{split}_uid.json"))
    return v, {u: i for i, u in enumerate(uids)}


class Feats:
    """一路外部特征：tag_{split}.npy + uid 对齐"""

    def __init__(self, tag, split):
        v, m = load_vec(tag, split)
        self.v = v
        self.m = m

    def aligned(self, uid_list):
        return np.stack([self.v[self.m[u]] for u in uid_list])


class UT2(nn.Module):
    def __init__(self, d_in, d=128, dropout=0.3, n_cls=3, sem="none", ppg_d=64,
                 rand_seed=1234, vocab=25020, head="attn_max",
                 d_text=768, dt=128, d_llmnum=0, d_llmtxt=0, d_llm=0):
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
        d_out = 0
        if sem != "textonly":
            d_out += 2 * d
        if sem == "textppg":
            d_out += 2 * d
        if sem in ("text", "textonly", "textppg"):
            self.txt_proj = nn.Sequential(nn.LayerNorm(d_text), nn.Linear(d_text, dt), nn.GELU())
            d_out += dt
        self.use_llmnum = d_llmnum > 0
        if self.use_llmnum:
            self.ln_proj = nn.Sequential(nn.LayerNorm(d_llmnum), nn.Linear(d_llmnum, 32), nn.GELU())
            d_out += 32
        self.use_llmtxt = d_llmtxt > 0
        if self.use_llmtxt:
            self.lt_proj = nn.Sequential(nn.LayerNorm(d_llmtxt), nn.Linear(d_llmtxt, dt), nn.GELU())
            d_out += dt
        self.use_llm = d_llm > 0            # 蒸馏用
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

    def forward(self, memo, ids, lp, mask, tx=None, ln=None, lt=None):
        feats = []
        if self.sem != "textonly":
            m = mask.unsqueeze(-1)
            z = self.proj(memo) * m
            feats.append(self._pool(self.drop(z), mask))
        if self.sem == "textppg":
            p = self._ppg_feat(ids, lp, mask)
            feats.append(self._pool(self.drop(p), mask))
        if self.sem in ("text", "textonly", "textppg"):
            feats.append(self.drop(self.txt_proj(tx)))
        if self.use_llmnum:
            feats.append(self.drop(self.ln_proj(ln)))
        if self.use_llmtxt:
            feats.append(self.drop(self.lt_proj(lt)))
        feat = torch.cat(feats, -1)
        return self.clf(feat), self.val(feat).squeeze(-1)


def collate(batch, layers, sem, tx, ln, lt, maxT=160, train=True, rng=None):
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
    T_ = None if tx is None else torch.from_numpy(np.stack(tx).astype(np.float32))
    LN = None if ln is None else torch.from_numpy(np.stack(ln).astype(np.float32))
    LT = None if lt is None else torch.from_numpy(np.stack(lt).astype(np.float32))
    if sem == "textppg":
        K = I[0].shape[1]
        Ii = np.zeros((len(H), T, K), np.int64)
        Ll = np.full((len(H), T, K), -20.0, np.float32)
        for i, (ids, lp) in enumerate(zip(I, L)):
            Ii[i, :len(ids)] = ids; Ll[i, :len(lp)] = lp
        return (torch.from_numpy(X), torch.from_numpy(Ii), torch.from_numpy(Ll),
                torch.from_numpy(M), T_, LN, LT)
    return (torch.from_numpy(X), None, None, torch.from_numpy(M), T_, LN, LT)


def gather(model, split, args, dev, rng, extras):
    model.eval()
    LG, VP = [], []
    with torch.no_grad():
        for i in range(split.n):
            tx = None if extras["tx"] is None else [extras["tx"][i]]
            ln = None if extras["ln"] is None else [extras["ln"][i]]
            lt = None if extras["lt"] is None else [extras["lt"][i]]
            h, ids, lp, mask, txb, lnb, ltb = collate([split.get(i)], args.layers, args.sem,
                                                      tx, ln, lt, args.maxt, False, rng)
            h, mask = h.to(dev), mask.to(dev)
            if ids is not None:
                ids, lp = ids.to(dev), lp.to(dev)
            for t in (txb, lnb, ltb):
                if t is not None:
                    t.to(dev)
            txb = txb.to(dev) if txb is not None else None
            lnb = lnb.to(dev) if lnb is not None else None
            ltb = ltb.to(dev) if ltb is not None else None
            lg, vp = model(h, ids, lp, mask, txb, lnb, ltb)
            LG.append(lg.cpu().numpy()); VP.append(vp.cpu().numpy())
    return np.concatenate(LG), np.concatenate(VP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--layers", default="36,48")
    ap.add_argument("--sem", default="text", choices=["none", "text", "textonly", "textppg"])
    ap.add_argument("--text", default="bgeb")
    ap.add_argument("--llmnum", default="", help="LLM 数值特征前缀（<tag>_num）")
    ap.add_argument("--llmtxt", default="", help="LLM 线索文本特征前缀（<tag>_txt）")
    ap.add_argument("--distill", type=float, default=0.0, help="蒸馏权重 λ（>0 开启，用 LLM 软标签）")
    ap.add_argument("--head", default="attn_max")
    ap.add_argument("--losses", default="ce,cw")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dt", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--val_w", type=float, default=0.5)
    ap.add_argument("--maxt", type=int, default=160)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--vocab", type=int, default=0)
    ap.add_argument("--out", default="ut2_results.json")
    args = ap.parse_args()

    args.layers = [int(x) for x in args.layers.split(",")]
    tr = E.Split("train", args.frames); va = E.Split("valid", args.frames); te = E.Split("test", args.frames)
    splits = {"train": tr, "valid": va, "test": te}
    ex = {k: {s: None for s in splits} for k in ("tx", "ln", "lt")}
    d_text = d_llmnum = d_llmtxt = 0
    if args.sem in ("text", "textonly", "textppg"):
        f = Feats(args.text, "train")
        d_text = f.v.shape[1]
        for s, sp in splits.items():
            ex["tx"][s] = Feats(args.text, s).aligned(sp.uid)
    if args.llmnum:
        f = Feats(args.llmnum + "_num", "train")
        d_llmnum = f.v.shape[1]
        for s, sp in splits.items():
            ex["ln"][s] = Feats(args.llmnum + "_num", s).aligned(sp.uid)
    if args.llmtxt:
        f = Feats(args.llmtxt + "_txt", "train")
        d_llmtxt = f.v.shape[1]
        for s, sp in splits.items():
            ex["lt"][s] = Feats(args.llmtxt + "_txt", s).aligned(sp.uid)
    print(f"layers={args.layers} sem={args.sem} text={args.text}(d={d_text}) "
          f"llmnum(d={d_llmnum}) llmtxt(d={d_llmtxt}) distill={args.distill} "
          f"train={tr.n} valid={va.n} test={te.n}", flush=True)

    dev = args.device
    d_in = D_HEMO * len(args.layers)
    out = []

    for loss_kind in args.losses.split(","):
        for seed in range(args.seeds):
            rng = random.Random(seed)
            np.random.seed(seed); torch.manual_seed(seed)
            model = UT2(d_in, args.d, args.dropout, 3, args.sem, 64,
                        vocab=args.vocab or 25020, head=args.head, d_text=max(d_text, 1),
                        dt=args.dt, d_llmnum=d_llmnum, d_llmtxt=d_llmtxt,
                        d_llm=1 if args.distill > 0 else 0).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
            steps = max(1, tr.n // args.batch) * args.epochs
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.3)
            cnt = np.bincount(tr.label, minlength=3).astype(np.float32)
            w = (cnt.sum() / (3 * cnt)) if loss_kind == "cw" else np.ones(3, np.float32)
            wc = torch.tensor(w, device=dev, dtype=torch.float32)
            print(f"[{args.sem}|{loss_kind}|s{seed}] w={[round(x,3) for x in w.tolist()]}", flush=True)

            idx = list(range(tr.n))
            best_acc = {"acc": -1}
            best_f1 = {"f1": -1}
            for ep in range(args.epochs):
                model.train()
                rng.shuffle(idx)
                for bi in range(0, tr.n - args.batch + 1, args.batch):
                    b = idx[bi:bi + args.batch]
                    items = [tr.get(int(i)) for i in b]
                    tx = None if ex["tx"]["train"] is None else [ex["tx"]["train"][i] for i in b]
                    ln = None if ex["ln"]["train"] is None else [ex["ln"]["train"][i] for i in b]
                    lt = None if ex["lt"]["train"] is None else [ex["lt"]["train"][i] for i in b]
                    h, ids, lp, mask, txb, lnb, ltb = collate(items, args.layers, args.sem, tx, ln, lt,
                                                             args.maxt, True, rng)
                    h, mask = h.to(dev), mask.to(dev)
                    if ids is not None:
                        ids, lp = ids.to(dev), lp.to(dev)
                    txb = txb.to(dev) if txb is not None else None
                    lnb = lnb.to(dev) if lnb is not None else None
                    ltb = ltb.to(dev) if ltb is not None else None
                    y = torch.tensor(tr.label[b], device=dev, dtype=torch.long)
                    yv = torch.tensor(tr.valence[b], device=dev, dtype=torch.float32)
                    lg, vp = model(h, ids, lp, mask, txb, lnb, ltb)
                    loss = F.cross_entropy(lg, y, weight=wc)
                    if args.distill > 0:
                        pl = torch.tensor(np.stack([ex["ln"]["train"][i] for i in b])[:, :3],
                                          device=dev, dtype=torch.float32)
                        pl = pl / pl.sum(1, keepdim=True).clamp(min=1e-6)
                        logq = F.log_softmax(lg, -1)
                        loss = loss + args.distill * (-(pl * logq).sum(1)).mean()
                    if args.val_w > 0:
                        loss = loss + args.val_w * F.smooth_l1_loss(vp, yv)
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if sch.last_epoch < steps - 1:
                        sch.step()

                vl, vv = gather(model, va, args, dev, rng, {k: ex[k]["valid"] for k in ex})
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

            res = {"layers": args.layers, "sem": args.sem, "text": args.text,
                   "llmnum": args.llmnum, "llmtxt": args.llmtxt, "distill": args.distill,
                   "head": args.head, "loss": loss_kind, "seed": seed,
                   "valid_best_acc": {"acc": best_acc["acc"], "f1": best_acc["f1"], "ep": best_acc["ep"]},
                   "valid_best_f1": {"f1": best_f1["f1"], "acc": best_f1["acc"], "ep": best_f1["ep"]}}

            for tag, best in (("argmax_accsel", best_acc), ("argmax_f1sel", best_f1)):
                model.load_state_dict(best["state"])
                tl, tv = gather(model, te, args, dev, rng, {k: ex[k]["test"] for k in ex})
                res[tag] = E.eval_metrics(tl, tv, te.label, te.valence)

            model.load_state_dict(best_f1["state"])
            vl, vv = gather(model, va, args, dev, rng, {k: ex[k]["valid"] for k in ex})
            tl, tv = gather(model, te, args, dev, rng, {k: ex[k]["test"] for k in ex})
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
