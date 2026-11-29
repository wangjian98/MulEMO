#!/usr/bin/env python3
"""
U4：修「中间类」塌陷（U3 暴露的真正瓶颈）

现象（U3 全表）：所有变体 macro_f1 卡在 0.49~0.54，per_class_recall 里 label=1 几乎恒为 0
     → 模型退化成二分类（label 0 / label 2），中间情绪（临界/压抑）几乎从不被预测
数据事实：train 2722 条，label 分布 {0: 1354, 1: 232, 2: 1136} → 中间类只占 8.5%，天然被压

本实验固定「冻结特征 + 读法」不变（SenseVoice-Small L48 + attn_mlp 头，U3 里序数最好的），
只换「目标函数 / 解码方式」：

  ce    : 普通 CE（对照，复现现状）
  cw    : 类别加权 CE（w_c = N/(3 n_c)）—— 直接对冲 8.5% 的中间类
  focal : Focal Loss (gamma=2)
  vreg  : 纯 valence 回归（不学离散类），解码时用 valid 上拟合的两个切点 → 序数化决策

每个变体输出两套解码：
  argmax : logits.argmax（现状解码）
  calib  : 在 valid 上搜 logit 偏置 (b1,b2) 最大化 macro_f1，再套到 test（后验校准，零训练成本）
  valdec : 用 valence 预测 + valid 上拟合的切点解码（只在 vreg 变体有意义，CE 变体也一并报）

选用模型：按 valid macro_f1 选 best epoch（U3 是按 valid acc 选 —— 这是本实验的关键差异）
"""
import os, sys, json, time, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emo_core as T
import emo_core as TH

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"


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


def calib_bias(logits, y, lo=-3.0, hi=3.0, step=0.05):
    """在 valid 上搜 (b1,b2) 加性 logit 偏置，最大化 macro_f1（并列时取 acc 高的）"""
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


def calib_cuts(vpred, y, n=81):
    lo, hi = float(np.min(vpred)), float(np.max(vpred))
    grid = np.linspace(lo, hi, n)
    best = (-1.0, None, None)
    for i in range(n - 1):
        for j in range(i + 1, n):
            c1, c2 = grid[i], grid[j]
            pred = np.where(vpred < c1, 0, np.where(vpred < c2, 1, 2))
            f1 = macro_f1(pred, y)
            if f1 > best[0] + 1e-9:
                best = (f1, float(c1), float(c2))
    return best[1], best[2]


def dec_val(v, c1, c2):
    return np.where(v < c1, 0, np.where(v < c2, 1, 2))


def gather(model, split, args, dev, rng):
    model.eval()
    L, V = [], []
    with torch.no_grad():
        for i in range(0, split.n, 64):
            items = [split.get(j) for j in range(i, min(i + 64, split.n))]
            memo, ids, lp, mask = T.collate(items, args.layer, args.maxt, False, rng)
            memo, ids, lp, mask = memo.to(dev), ids.to(dev), lp.to(dev), mask.to(dev)
            lg, vp = model(memo, ids, lp, mask)
            L.append(lg.cpu())
            V.append(vp.cpu())
    return torch.cat(L).numpy(), torch.cat(V).numpy()


def metrics(pred, valpred, y, yv):
    out = {"acc": float((pred == y).mean()), "macro_f1": macro_f1(pred, y)}
    rec = []
    for c in range(3):
        tp = int(((pred == c) & (y == c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        rec.append(round(tp / (tp + fn), 4) if tp + fn else 0.0)
    out["per_class_recall"] = rec
    if valpred is not None:
        out.update({k: v for k, v in T.eval_metrics(
            np.eye(3)[pred], valpred, y, yv).items() if k in ("mae", "acc2", "acc3", "acc5")})
    return out


def train_one(mode, tr, va, te, args, seed=0):
    rng = random.Random(seed)
    np.random.seed(seed); torch.manual_seed(seed)
    dev = args.device
    head = args.head
    model = TH.Head(head, d=args.d, drop=args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * (tr.n // args.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.2)

    ytr = torch.tensor(tr.label, device=dev)
    vtr = torch.tensor(tr.valence, device=dev, dtype=torch.float32)
    # 类别权重（按 train 分布）
    cnt = np.bincount(tr.label, minlength=3).astype(np.float64)
    w = (cnt.sum() / (3.0 * np.maximum(cnt, 1)))
    wt = torch.tensor(w, dtype=torch.float32, device=dev)
    print(f"[{mode}|s{seed}] class cnt={cnt.tolist()} weights={np.round(w,3).tolist()}", flush=True)

    best = {"macro_f1": -1, "acc": -1, "state": None, "epoch": -1, "acc_state": None, "acc_epoch": -1}
    for ep in range(args.epochs):
        model.train()
        idx = list(range(tr.n))
        rng.shuffle(idx)
        tot, nb = 0.0, 0
        for i in range(0, len(idx), args.batch):
            bidx = idx[i:i + args.batch]
            items = [tr.get(j) for j in bidx]
            memo, ids, lp, mask = T.collate(items, args.layer, args.maxt, True, rng)
            memo, ids, lp, mask = memo.to(dev), ids.to(dev), lp.to(dev), mask.to(dev)
            y = ytr[bidx]; v = vtr[bidx]
            logits, valp = model(memo, ids, lp, mask)
            if mode == "ce":
                loss = F.cross_entropy(logits, y)
                loss = loss + args.val_w * F.smooth_l1_loss(valp, v)
            elif mode == "cw":
                loss = F.cross_entropy(logits, y, weight=wt)
                loss = loss + args.val_w * F.smooth_l1_loss(valp, v)
            elif mode == "focal":
                ce = F.cross_entropy(logits, y, reduction="none")
                pt = torch.exp(-ce)
                loss = ((1 - pt) ** 2.0 * ce).mean()
                loss = loss + args.val_w * F.smooth_l1_loss(valp, v)
            elif mode == "vreg":
                loss = args.val_w * F.smooth_l1_loss(valp, v)
            else:
                raise ValueError(mode)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            try: sched.step()
            except Exception: pass
            tot += float(loss.item()); nb += 1

        vl, vv = gather(model, va, args, dev, rng)
        vpred = vl.argmax(1)
        vf1 = macro_f1(vpred, va.label)
        vacc = float((vpred == va.label).mean())
        if vf1 > best["macro_f1"]:
            best.update(macro_f1=vf1, epoch=ep,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if vacc > best["acc"]:
            best.update(acc=vacc, acc_epoch=ep,
                        acc_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if ep % 5 == 0:
            print(f"  [{mode}|s{seed}] ep{ep} loss={tot/max(nb,1):.4f} valid_acc={vacc:.4f} valid_f1={vf1:.4f}", flush=True)

    # ---- 用 valid macro_f1 选出的模型评 test ----
    model.load_state_dict(best["state"])
    tl, tv = gather(model, te, args, dev, rng)
    vlm, vvm = gather(model, va, args, dev, rng)
    y = te.label; yv = te.valence
    res = {"mode": mode, "head": head, "seed": seed, "best_epoch": best["epoch"],
           "valid_macro_f1": best["macro_f1"], "valid_acc": best["acc"]}
    # 1) argmax 解码
    res["argmax"] = metrics(tl.argmax(1), tv, y, yv)
    # 2) 后验偏置校准（bias 在 valid 上拟合，套到 test）
    b1, b2 = calib_bias(vlm, va.label)
    tl2 = tl.copy(); tl2[:, 1] += b1; tl2[:, 2] += b2
    res["calib"] = metrics(tl2.argmax(1), tv, y, yv)
    res["calib_bias"] = [b1, b2]
    # 3) valence 切点解码
    c1, c2 = calib_cuts(vvm, va.label)
    res["valdec"] = metrics(dec_val(tv, c1, c2), tv, y, yv)
    res["val_cuts"] = [c1, c2]
    # 参照：按 valid acc 选的模型（与 U3 选型口径一致）
    model.load_state_dict(best["acc_state"])
    tl3, tv3 = gather(model, te, args, dev, rng)
    res["argmax_accsel"] = metrics(tl3.argmax(1), tv3, y, yv)
    print(f">>> {mode}|s{seed} best_ep{best['epoch']} "
          f"argmax acc={res['argmax']['acc']:.4f} f1={res['argmax']['macro_f1']:.4f} | "
          f"calib acc={res['calib']['acc']:.4f} f1={res['calib']['macro_f1']:.4f} | "
          f"valdec acc={res['valdec']['acc']:.4f} f1={res['valdec']['macro_f1']:.4f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--layer", type=int, default=48)
    ap.add_argument("--head", default="attn_mlp")
    ap.add_argument("--modes", default="ce,cw,focal,vreg")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--val_w", type=float, default=0.5)
    ap.add_argument("--maxt", type=int, default=160)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--vocab", type=int, default=25055)
    ap.add_argument("--out", default="u4_mid.json")
    args = ap.parse_args()

    tr = T.Split("train", args.frames); va = T.Split("valid", args.frames); te = T.Split("test", args.frames)
    print(f"loaded train={tr.n} valid={va.n} test={te.n} head={args.head}", flush=True)
    out = []
    for mode in args.modes.split(","):
        for s in range(args.seeds):
            out.append(train_one(mode, tr, va, te, args, seed=s))
            json.dump(out, open(f"{OUT}/{args.out}", "w"), indent=2, ensure_ascii=False)
    print("saved -> " + f"{OUT}/{args.out}", flush=True)


if __name__ == "__main__":
    main()
