#!/usr/bin/env python3
"""
train_ut3.py —— 扩数据版：主数据集 + 外部数据集联合训练

场景：CH-SIMS（2722 条有标注，对话语音）+ CASIA（1200 条有标注，朗读语音）
      + 未来 CH-SIMS v2(u)（无标注，自训练伪标签）

设计要点：
  · **共享音频分支**，两个分类头：
      - 融合头（音频+文本）：只用主数据集（有文本）
      - 纯音频头（只用音频）：外部数据集没有文本 → 走这个头
    → 外部数据只教音频分支，不会污染文本分支
  · 外部样本按权重重复采样（--extra_weight 控制其在每轮中的占比）
  · 评估始终在主数据集 test 上（不泄漏）
  · 保留 U4 方法论：cw / f1sel / calib 三口径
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
MAIN_META = f"{BASE}/data/u1_dataset.jsonl"
ALL_META = f"{BASE}/data/u1_dataset_all.jsonl"


def load_meta(path):
    return {json.loads(l)["uid"]: json.loads(l) for l in open(path, encoding="utf-8")}


class Split2(E.Split):
    """支持自定义 meta 文件的 Split"""

    def __init__(self, tag, frames_tag, meta_path=None):
        z = np.load(f"{OUT}/{frames_tag}_{tag}.npz")
        uid = json.load(open(f"{OUT}/{frames_tag}_{tag}_uid.json"))
        off = z["off"]
        nframes = int(off[-1])
        self.ids = z["ids"] if "ids" in z.files else np.zeros((nframes, 1), np.int32)
        self.lp = z["lp"] if "lp" in z.files else np.full((nframes, 1), -20.0, np.float16)
        self.hemo = {int(k.replace("hemo_l", "")): z[k] for k in z.files if k.startswith("hemo_l")}
        self.off = off
        self.uid = uid
        meta = load_meta(meta_path or MAIN_META)
        if meta_path:
            keep = [i for i, u in enumerate(uid) if u in meta]
            if len(keep) < len(uid):
                print(f"  [Split2] meta 过滤：{len(uid)} → {len(keep)}", flush=True)
                self.hemo = {k: np.concatenate([v[off[i]:off[i + 1]] for i in keep], 0)
                             for k, v in self.hemo.items()}
                self.ids = np.concatenate([self.ids[off[i]:off[i + 1]] for i in keep], 0)
                self.lp = np.concatenate([self.lp[off[i]:off[i + 1]] for i in keep], 0)
                self.off = np.concatenate([[0], np.cumsum([off[i + 1] - off[i] for i in keep])]).astype(np.int64)
                uid = [uid[i] for i in keep]
                self.uid = uid
        self.label = np.array([meta[u]["label"] for u in uid])
        self.valence = np.array([meta[u]["valence"] for u in uid], dtype=np.float32)
        self.n = len(uid)

    def get(self, i):
        a, b = self.off[i], self.off[i + 1]
        return dict(hemo={k: v[a:b] for k, v in self.hemo.items()},
                    ids=self.ids[a:b], lp=self.lp[a:b])


class Feats:
    def __init__(self, tag, split):
        v = np.load(f"{OUT}/{tag}_{split}.npy")
        uids = json.load(open(f"{OUT}/{tag}_{split}_uid.json"))
        self.v = v
        self.m = {u: i for i, u in enumerate(uids)}

    def aligned(self, uid_list):
        return np.stack([self.v[self.m[u]] for u in uid_list])


class UT3(nn.Module):
    def __init__(self, d_in, d=128, dropout=0.3, n_cls=3, head="attn_max",
                 d_text=768, dt=128):
        super().__init__()
        self.head_kind = head
        self.d = d
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU())
        self.txt_proj = nn.Sequential(nn.LayerNorm(d_text), nn.Linear(d_text, dt), nn.GELU())
        d_aud = 2 * d
        self.clf_fused = nn.Sequential(nn.Linear(d_aud + dt, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, n_cls))
        self.clf_audio = nn.Sequential(nn.Linear(d_aud, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, n_cls))
        self.val = nn.Sequential(nn.Linear(d_aud + dt, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))
        if head == "attn_max":
            self.q = nn.Parameter(torch.randn(1, d) * 0.02)
        self.drop = nn.Dropout(dropout)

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

    def forward(self, memo, tx, mask, has_text=True):
        m = mask.unsqueeze(-1)
        z = self.proj(memo) * m
        aud = self._pool(self.drop(z), mask)
        if has_text:
            t = self.txt_proj(tx)
            feat = torch.cat([aud, t], -1)
            return self.clf_fused(feat), self.val(feat).squeeze(-1), aud
        return self.clf_audio(aud), None, aud


def collate(batch, layers, maxT=160, train=True, rng=None):
    H = []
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
    T = max(x.shape[0] for x in H)
    d = H[0].shape[1]
    X = np.zeros((len(H), T, d), np.float32)
    M = np.zeros((len(H), T), np.float32)
    for i, h in enumerate(H):
        X[i, :len(h)] = h; M[i, :len(h)] = 1.0
    return torch.from_numpy(X), torch.from_numpy(M)


def gather(model, split, args, dev, rng, tx=None, head="fused"):
    model.eval()
    LG, VP = [], []
    with torch.no_grad():
        for i in range(split.n):
            h, mask = collate([split.get(i)], args.layers, args.maxt, False, rng)
            h, mask = h.to(dev), mask.to(dev)
            txb = torch.from_numpy(tx[i: i + 1].astype(np.float32)).to(dev) if tx is not None else None
            lg, vp, _ = model(h, txb, mask, has_text=(head == "fused"))
            LG.append(lg.cpu().numpy())
            VP.append(vp.cpu().numpy() if vp is not None else np.zeros((1,), np.float32))
    return np.concatenate(LG), np.concatenate(VP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--layers", default="36,48")
    ap.add_argument("--text", default="bgeb")
    ap.add_argument("--extra_frames", default="", help="外部数据集的 frames tag（空=不混合）")
    ap.add_argument("--extra_meta", default=ALL_META, help="外部数据集的 meta jsonl")
    ap.add_argument("--extra_weight", type=float, default=0.3, help="外部数据在每轮样本中的占比")
    ap.add_argument("--extra_label_key", default="label", help="外部标签字段")
    ap.add_argument("--extra_text", default="", help="外部数据的文本特征 tag（给了就走融合头）")
    ap.add_argument("--extra_soft", type=int, default=0, help="外部数据用软标签（meta 里的 p 字段）")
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
    ap.add_argument("--out", default="ut3_results.json")
    args = ap.parse_args()

    args.layers = [int(x) for x in args.layers.split(",")]
    tr = Split2("train", args.frames)
    va = Split2("valid", args.frames)
    te = Split2("test", args.frames)
    ftext = Feats(args.text, "train")
    d_text = ftext.v.shape[1]
    tx = {"train": ftext.aligned(tr.uid), "valid": Feats(args.text, "valid").aligned(va.uid),
          "test": Feats(args.text, "test").aligned(te.uid)}

    ex = None
    ex_tx = None
    if args.extra_frames:
        ex = Split2("train", args.extra_frames, meta_path=args.extra_meta)
        print(f"外部数据: n={ex.n} 标签分布={np.bincount(ex.label, minlength=3).tolist()}", flush=True)
        if args.extra_text:
            ex_tx = Feats(args.extra_text, "train").aligned(ex.uid)
    print(f"layers={args.layers} text={args.text}(d={d_text}) 主集 n={tr.n} "
          f"外部={'无' if ex is None else ex.n} extra_weight={args.extra_weight}", flush=True)

    dev = args.device
    d_in = D_HEMO * len(args.layers)
    out = []

    for loss_kind in args.losses.split(","):
        for seed in range(args.seeds):
            rng = random.Random(seed)
            np.random.seed(seed); torch.manual_seed(seed)
            model = UT3(d_in, args.d, args.dropout, 3, args.head, d_text, args.dt).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
            cnt = np.bincount(tr.label, minlength=3).astype(np.float32)
            w = (cnt.sum() / (3 * cnt)) if loss_kind == "cw" else np.ones(3, np.float32)
            wc = torch.tensor(w, device=dev, dtype=torch.float32)
            # 外部数据权重（按 class 频率算）
            if ex is not None:
                ecnt = np.bincount(ex.label, minlength=3).astype(np.float32)
                ew = (ecnt.sum() / (3 * ecnt)) if loss_kind == "cw" else np.ones(3, np.float32)
                ewc = torch.tensor(ew, device=dev, dtype=torch.float32)
            print(f"[{loss_kind}|s{seed}] w={[round(x,3) for x in w.tolist()]}", flush=True)

            # 采样：每个 batch 位置按概率决定来自主集还是外部集（权重连续可调）
            steps = max(1, tr.n // args.batch) * args.epochs
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.3)

            best_acc = {"acc": -1}
            best_f1 = {"f1": -1}
            for ep in range(args.epochs):
                model.train()
                for bi in range(0, tr.n - args.batch + 1, args.batch):
                    main_b, extra_b = [], []
                    for j in range(args.batch):
                        if ex is not None and rng.random() < args.extra_weight:
                            extra_b.append((j, rng.randrange(ex.n)))
                        else:
                            main_b.append((j, rng.randrange(tr.n)))
                    if main_b:
                        items = [tr.get(i) for _, i in main_b]
                        h, mask = collate(items, args.layers, args.maxt, True, rng)
                        h, mask = h.to(dev), mask.to(dev)
                        txb = torch.from_numpy(tx["train"][[i for _, i in main_b]].astype(np.float32)).to(dev)
                        y = torch.tensor(tr.label[[i for _, i in main_b]], device=dev, dtype=torch.long)
                        yv = torch.tensor(tr.valence[[i for _, i in main_b]], device=dev, dtype=torch.float32)
                        lg, vp, _ = model(h, txb, mask, has_text=True)
                        loss = F.cross_entropy(lg, y, weight=wc)
                        if args.val_w > 0:
                            loss = loss + args.val_w * F.smooth_l1_loss(vp, yv)
                    else:
                        loss = torch.zeros((), device=dev)
                    if extra_b and ex is not None:
                        items = [ex.get(i) for _, i in extra_b]
                        h2, mask2 = collate(items, args.layers, args.maxt, True, rng)
                        h2, mask2 = h2.to(dev), mask2.to(dev)
                        ye = torch.tensor(ex.label[[i for _, i in extra_b]], device=dev, dtype=torch.long)
                        if ex_tx is not None:
                            txb2 = torch.from_numpy(ex_tx[[i for _, i in extra_b]].astype(np.float32)).to(dev)
                            lge, _, _ = model(h2, txb2, mask2, has_text=True)
                        else:
                            lge, _, _ = model(h2, None, mask2, has_text=False)
                        if args.extra_soft:
                            pmeta = load_meta(args.extra_meta)
                            P = np.stack([pmeta[ex.uid[i]]["p"] for _, i in extra_b])
                            P = torch.tensor(P, device=dev, dtype=torch.float32)
                            P = P / P.sum(1, keepdim=True).clamp(min=1e-6)
                            loss = loss + F.kl_div(F.log_softmax(lge, -1), P, reduction="batchmean")
                        else:
                            loss = loss + F.cross_entropy(lge, ye, weight=ewc)
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if sch.last_epoch < steps - 1:
                        sch.step()

                vl, vv = gather(model, va, args, dev, rng, tx["valid"])
                vm = E.eval_metrics(vl, vv, va.label, va.valence)
                if vm["acc"] > best_acc["acc"]:
                    best_acc = {"acc": vm["acc"], "f1": vm["macro_f1"], "ep": ep,
                                "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
                if vm["macro_f1"] > best_f1["f1"]:
                    best_f1 = {"f1": vm["macro_f1"], "acc": vm["acc"], "ep": ep,
                               "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
                if ep % 10 == 0 or ep == args.epochs - 1:
                    print(f"  [{loss_kind}|s{seed}] ep{ep} loss={float(loss):.4f} "
                          f"valid_acc={vm['acc']:.4f} valid_f1={vm['macro_f1']:.4f}", flush=True)

            res = {"layers": args.layers, "text": args.text, "extra_frames": args.extra_frames,
                   "extra_weight": args.extra_weight, "loss": loss_kind, "seed": seed,
                   "valid_best_acc": {"acc": best_acc["acc"], "f1": best_acc["f1"], "ep": best_acc["ep"]},
                   "valid_best_f1": {"f1": best_f1["f1"], "acc": best_f1["acc"], "ep": best_f1["ep"]}}
            for tag, best in (("argmax_accsel", best_acc), ("argmax_f1sel", best_f1)):
                model.load_state_dict(best["state"])
                tl, tv = gather(model, te, args, dev, rng, tx["test"])
                res[tag] = E.eval_metrics(tl, tv, te.label, te.valence)
            model.load_state_dict(best_f1["state"])
            vl, vv = gather(model, va, args, dev, rng, tx["valid"])
            tl, tv = gather(model, te, args, dev, rng, tx["test"])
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
            print(f">>> extra={args.extra_frames} w={args.extra_weight}|{loss_kind}|s{seed} "
                  f"accsel acc={res['argmax_accsel']['acc']:.4f} f1={res['argmax_accsel']['macro_f1']:.4f} | "
                  f"f1sel acc={res['argmax_f1sel']['acc']:.4f} f1={res['argmax_f1sel']['macro_f1']:.4f} | "
                  f"calib acc={res['calib']['acc']:.4f} f1={res['calib']['macro_f1']:.4f} "
                  f"cls1={res['calib']['per_class_recall'][1]:.4f}", flush=True)
    print("saved -> " + f"{OUT}/{args.out}", flush=True)


if __name__ == "__main__":
    main()
