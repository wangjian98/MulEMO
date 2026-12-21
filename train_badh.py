# train_badh.py — BADH (Boundary-Aware Dual-Head) 边界感知双头解耦模型
# 依据《SoftLabel-Emo_改进模型_BADH_20261208.md》实现（王建 2026-12-08 指令）
# 设计：中性检测头 p_n + 极性判断头 p_p 共享编码器联合训练；
#       BAS 边界带自适应软标签（α(v) 只在 |v|≈v0 边界带软化中性目标）；
#       双阈值决策 + 验证集约束选 θn（max macro-F1 s.t. val neg_recall ≥ 0.80）；
#       checkpoint 用 val macro-F1（同时记录 accsel 作对照，消融 6 零成本）。
# 数据/特征/编码器/训练预算与 train_annogate.py 的 A0 完全一致（变量隔离）。
import os, sys, json, time, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emo_core as E
from train_annogate import (AGSplit, collate, _prf, MODS_CANON, MODS_INDEX, D_HEMO)

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
THN_GRID = np.round(np.arange(0.30, 0.7001, 0.02), 2)   # θn 扫描网格（文档 §2.5）
NEG_RECALL_CONST = 0.80                                  # 验证集消极召回约束（文档 §2.5）
FIXED_MID_TARGETS = [0.50, 0.55, 0.575]                  # 固定工作点（文档 §2.5）


# ---------------- 模型 ----------------
class BADHNet(nn.Module):
    """双头（dual）或单头三分类（single，消融 1）。
    编码器/fuse/val 与 AnnoGateNet plain (A0) 同构；无门控。"""

    def __init__(self, d_audio, d_text, d_vis, mods=("a", "t", "v"),
                 d=128, dt=128, dv=128, dropout=0.3, use_bigru=False,
                 head="dual", n_cls=3):
        super().__init__()
        self.mods = tuple(mods)
        self.use_bigru = use_bigru
        self.head = head
        self.audio_proj = nn.Sequential(nn.LayerNorm(d_audio), nn.Linear(d_audio, d), nn.GELU())
        self.text_proj = nn.Sequential(nn.LayerNorm(d_text), nn.Linear(d_text, dt), nn.GELU())
        if use_bigru:
            self.gru = nn.GRU(177, 128, num_layers=1, batch_first=True, bidirectional=True)
            self.att_W = nn.Linear(256, 64)
            self.att_w = nn.Linear(64, 1, bias=False)
            self.vis_comb = nn.Sequential(nn.LayerNorm(256 + d_vis), nn.Linear(256 + d_vis, dv), nn.GELU())
        else:
            self.vis_proj = nn.Sequential(nn.LayerNorm(d_vis), nn.Linear(d_vis, dv), nn.GELU())
        self.q_audio = nn.Parameter(torch.randn(1, d) * 0.02)
        self.drop = nn.Dropout(dropout)
        dims = {"a": 2 * d, "t": dt, "v": dv}
        d_sum = sum(dims[m] for m in self.mods)
        self.fuse = nn.Sequential(nn.Linear(d_sum, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 256))
        if head == "dual":
            self.head_n = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 1))
            self.head_p = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 1))
        else:
            self.clf = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, n_cls))
        self.val = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))

    def _attn_pool(self, z, mask):
        B, T, dd = z.shape
        q = self.q_audio.expand(B, -1, -1)
        scores = (z * q).sum(-1) / (dd ** 0.5)
        scores = scores.masked_fill(mask < 0.5, -1e4)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return (z * w).sum(1)

    def _encode(self, audio, mask, tx, vs, vr, vl):
        feats = {}
        if "a" in self.mods:
            z = self.audio_proj(audio) * mask.unsqueeze(-1)
            att = self._attn_pool(self.drop(z), mask)
            mx = z.masked_fill(mask.unsqueeze(-1) == 0, -1e4).max(1).values
            feats["a"] = torch.cat([att, mx], -1)
        if "t" in self.mods:
            feats["t"] = self.drop(self.text_proj(tx))
        if "v" in self.mods:
            if self.use_bigru:
                H, _ = self.gru(vr)
                scores = self.att_w(self.att_W(H)).squeeze(-1)
                tmask = (torch.arange(vr.shape[1], device=vr.device)[None]
                         < torch.clamp(vl, min=1)[:, None]).float()
                scores = scores.masked_fill(tmask < 0.5, -1e4)
                att = torch.softmax(scores, -1)
                pooled = (H * att.unsqueeze(-1)).sum(1)
                feats["v"] = self.drop(self.vis_comb(torch.cat([pooled, vs], -1)))
            else:
                feats["v"] = self.drop(self.vis_proj(vs))
        return feats

    def forward(self, audio, mask, tx, vs, vr, vl, train=False, **kw):
        feats = self._encode(audio, mask, tx, vs, vr, vl)
        z = self.fuse(torch.cat([feats[m] for m in self.mods], -1))
        out = {"val": self.val(z).squeeze(-1)}
        if self.head == "dual":
            out["logit_n"] = self.head_n(z).squeeze(-1)
            out["logit_p"] = self.head_p(z).squeeze(-1)
        else:
            out["logits"] = self.clf(z)
        return out


# ---------------- BAS 软化权重 α(v)（文档 §2.3） ----------------
def bas_alpha(v, v0, sigma, mode):
    av = np.abs(v).astype(np.float32)
    if mode == "none":            # 硬标签（消融 2c）
        return np.zeros_like(av)
    if mode == "full":            # 全局软化（消融 2a，对应论文全局软标签思想）
        return np.ones_like(av)
    if mode == "rect":            # 矩形窗（稳健性）
        return ((av >= 0.2) & (av <= 0.5)).astype(np.float32)
    if mode == "linear":          # 线性衰减（稳健性）
        return np.clip(1.0 - np.abs(av - v0) / 0.225, 0.0, 1.0).astype(np.float32)
    # 默认高斯：α(v) = exp(-(|v|-v0)^2 / 2σ²)
    return np.exp(-((av - v0) ** 2) / (2.0 * sigma ** 2)).astype(np.float32)


# ---------------- 决策与指标 ----------------
def decide_dual(pn, pp, th_n):
    """p_n ≥ θn → 中性；否则 p_p ≥ 0.5 → 积极，反之消极。与 argmax 重组概率在 θn=0.5 时等价。"""
    neu = pn >= th_n
    return np.where(neu, 1, np.where(pp >= 0.5, 2, 0))


def decide_single(P, th_n):
    """单头消融：softmax P[:,1] ≥ θn → 中性；否则比较两极概率。"""
    neu = P[:, 1] >= th_n
    rest = np.where(P[:, 2] >= P[:, 0], 2, 0)
    return np.where(neu, 1, rest)


def metrics_from_pred(pred, Y):
    prf = [_prf(pred, Y, c) for c in range(3)]
    return {"acc": round(float((pred == Y).mean()), 4),
            "macro_f1": round(float(np.mean([x[2] for x in prf])), 4),
            "per_class_recall": [x[1] for x in prf],
            "per_class_precision": [x[0] for x in prf],
            "per_class_f1": [x[2] for x in prf],
            "confusion": [[int(((pred == j) & (Y == i)).sum()) for j in range(3)] for i in range(3)],
            "pred_neu_count": int((pred == 1).sum()),
            "pred_neu_ratio": round(float((pred == 1).mean()), 4)}


def official_metrics(vp, YV):
    """MMSA 官方连续口径（与论文 full_metrics 同公式）：Acc-2/3/5、F1_bin、Acc2_weak、MAE、Corr"""
    if vp is None:
        return None
    vp = np.clip(vp, -1, 1); tv = np.clip(YV, -1, 1)
    pb2 = E.to_bin(vp, E.MS2); tb2 = E.to_bin(tv, E.MS2)
    out = {"mae": round(float(np.mean(np.abs(vp - tv))), 4),
           "acc2": round(float((pb2 == tb2).mean()), 4),
           "acc3": round(float((E.to_bin(vp, E.MS3) == E.to_bin(tv, E.MS3)).mean()), 4),
           "acc5": round(float((E.to_bin(vp, E.MS5) == E.to_bin(tv, E.MS5)).mean()), 4)}
    try:
        out["f1_bin"] = round(float(f1_score(tb2, pb2, average="weighted")), 4)
    except Exception:
        out["f1_bin"] = None
    msk = np.abs(tv) <= 0.4
    if int(msk.sum()) > 0:
        out["acc2_weak"] = round(float((pb2[msk] == tb2[msk]).mean()), 4)
    out["corr"] = round(float(np.corrcoef(vp, tv)[0, 1]), 4) if len(set(vp.tolist())) > 1 else None
    return out


def eval_badh(model, sp, args, device, layers):
    """跑一遍 split，返回 p_n/p_p（或 softmax logits）/val 回归/y/yv"""
    model.eval()
    need_a = "a" in args.mods
    need_raw = bool(args.bigru)
    LN, LP, LG, V, Y, YV = [], [], [], [], [], []
    with torch.no_grad():
        for s in range(0, sp.n, 64):
            idx = list(range(s, min(sp.n, s + 64)))
            b = collate(idx, sp, layers, args.maxt, False, None, need_a, need_raw, bool(args.use_lp))
            a = b["a"].to(device) if b["a"] is not None else None
            msk = b["m"].to(device) if b["m"] is not None else None
            out = model(a, msk, b["tx"].to(device), b["vs"].to(device),
                        b["vr"].to(device) if need_raw else None, b["vl"].to(device))
            V.append(out["val"].cpu().numpy())
            Y.append(b["y"].numpy()); YV.append(b["yv"].numpy())
            if args.head == "dual":
                pn = torch.sigmoid(out["logit_n"]).cpu().numpy()
                pp = torch.sigmoid(out["logit_p"]).cpu().numpy()
                LN.append(pn); LP.append(pp)
            else:
                p = F.softmax(out["logits"], -1).cpu().numpy()
                LG.append(p)
    r = {"val": np.concatenate(V), "y": np.concatenate(Y), "yv": np.concatenate(YV)}
    if args.head == "dual":
        r["pn"] = np.concatenate(LN); r["pp"] = np.concatenate(LP)
    else:
        r["P"] = np.concatenate(LG)
    return r


def val_score(m, args):
    """验证集 acc/macro-F1（θn=0.5 口径）"""
    if args.head == "dual":
        pred = decide_dual(m["pn"], m["pp"], 0.5)
    else:
        pred = m["P"].argmax(1)
    acc = float((pred == m["y"]).mean())
    prf = [_prf(pred, m["y"], c) for c in range(3)]
    f1 = float(np.mean([x[2] for x in prf]))
    return acc, f1


def thn_select_and_report(mval, mtest, args):
    """θn 只在验证集上选，测试集一次报告。
    返回：constrained（max val macro-F1 s.t. val neg_recall ≥ 0.80）、
          fixed 工作点（验证集中性召回 ≈ 0.50/0.55/0.575）、pareto 曲线。"""
    grid = THN_GRID
    Yv, Yt = mval["y"], mtest["y"]

    def dec(m, th):
        return decide_dual(m["pn"], m["pp"], th) if args.head == "dual" else decide_single(m["P"], th)

    # 验证集全网格曲线
    val_curve = []
    for th in grid:
        mm = metrics_from_pred(dec(mval, th), Yv)
        val_curve.append({"th_n": round(float(th), 2), "val": mm})

    # constrained：可行集 = val neg_recall ≥ 0.80
    feasible = [c for c in val_curve if c["val"]["per_class_recall"][0] >= NEG_RECALL_CONST]
    if feasible:
        pick = max(feasible, key=lambda c: c["val"]["macro_f1"])
    else:
        # 不可行：取 val neg_recall 最大者（并记录 infeasible 标记，报告 Pareto）
        pick = max(val_curve, key=lambda c: (c["val"]["per_class_recall"][0], c["val"]["macro_f1"]))
    constrained = {"th_n": pick["th_n"], "feasible": bool(feasible), "val": pick["val"],
                   "test": metrics_from_pred(dec(mtest, pick["th_n"]), Yt)}

    # fixed 工作点：验证集中性召回最接近目标
    fixed = []
    for tgt in FIXED_MID_TARGETS:
        pick = min(val_curve, key=lambda c: abs(c["val"]["per_class_recall"][1] - tgt))
        fixed.append({"target_mid_recall": tgt, "th_n": pick["th_n"],
                      "val_mid_recall": pick["val"]["per_class_recall"][1],
                      "test": metrics_from_pred(dec(mtest, pick["th_n"]), Yt)})

    # pareto（测试集曲线，供分析）
    pareto_test = [{"th_n": c["th_n"], "test": metrics_from_pred(dec(mtest, c["th_n"]), Yt)} for c in val_curve]
    return {"constrained": constrained, "fixed": fixed,
            "val_curve": val_curve, "pareto_test": pareto_test}


# ---------------- 训练 ----------------
def run_one(args, seed):
    device = args.device
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed)
    torch.cuda.manual_seed_all(seed)

    layers = [int(x) for x in args.layers.split(",")]
    need_raw = bool(args.bigru)
    need_a = "a" in args.mods
    tr = AGSplit("train", args.frames, args.text, layers, args.tau, need_raw)
    va = AGSplit("valid", args.frames, args.text, layers, args.tau, need_raw)
    te = AGSplit("test", args.frames, args.text, layers, args.tau, need_raw)
    if not tr.text_ok:
        raise RuntimeError(f"文本向量 {args.text} 不可用")

    k_lp = tr.sp.lp.shape[1] if args.use_lp else 0
    model = BADHNet(d_audio=sum(D_HEMO for _ in layers) + k_lp, d_text=tr.text_dim,
                    d_vis=tr.vis.shape[1], mods=tuple(args.mods),
                    d=args.d, dt=args.dt, dv=args.dv, dropout=args.dropout,
                    use_bigru=need_raw, head=args.head).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * max(1, tr.n // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.2)

    # ---- BAS 目标预计算（只用训练集 valence/label，防泄漏） ----
    centers = np.array([float(tr.valence[tr.label == k].mean()) for k in range(3)], np.float32)
    d2 = (tr.valence[:, None].astype(np.float32) - centers[None, :]) ** 2
    q_soft = np.exp(-d2 / (2.0 * args.tau_soft ** 2))
    q_soft = q_soft / q_soft.sum(1, keepdims=True)               # (N,3) 全局高斯软标签
    alpha = bas_alpha(tr.valence, args.v0, args.sigma, args.bas_mode)  # (N,)

    y_neu = (tr.label == 1).astype(np.float32)
    q_n_tilde = (1.0 - alpha) * y_neu + alpha * q_soft[:, 1]     # 中性头软目标（文档 §2.3）
    onehot = np.eye(3, dtype=np.float32)[tr.label]
    q_tilde = (1.0 - alpha[:, None]) * onehot + alpha[:, None] * q_soft  # 单头消融用全类软化

    pol_mask = (tr.label != 1)                                    # 极性头只在非中性样本上训练
    pol_y = (tr.label == 2).astype(np.float32)
    if args.pol_w:
        pol_wv = np.minimum(1.0, np.abs(tr.valence) / 0.5).astype(np.float32)  # w(v)=min(1,|v|/0.5)
    else:
        pol_wv = np.ones(tr.n, np.float32)

    t_qn = torch.from_numpy(q_n_tilde).to(device)
    t_qt = torch.from_numpy(q_tilde).to(device)
    t_polmask = torch.from_numpy(pol_mask).to(device)
    t_poly = torch.from_numpy(pol_y).to(device)
    t_polwv = torch.from_numpy(pol_wv).to(device)

    def batch_forward(b, train):
        a = b["a"].to(device) if b["a"] is not None else None
        msk = b["m"].to(device) if b["m"] is not None else None
        return model(a, msk, b["tx"].to(device), b["vs"].to(device),
                     b["vr"].to(device) if need_raw else None, b["vl"].to(device), train=train)

    best = {"acc": (-1.0, None), "f1": (-1.0, None)}
    hist = []
    for ep in range(args.epochs):
        model.train()
        idxs = list(range(tr.n)); rng.shuffle(idxs)
        for s in range(0, tr.n, args.batch):
            bidx = idxs[s:s + args.batch]
            if len(bidx) < 2:
                continue
            b = collate(bidx, tr, layers, args.maxt, True, rng, need_a, need_raw, bool(args.use_lp))
            y = b["y"].to(device); yv = b["yv"].to(device)
            out = batch_forward(b, True)
            idx_t = torch.as_tensor(bidx, device=device)
            loss = 0.0
            if args.head == "dual":
                # L_n：中性头软目标 BCE（文档 §2.4）
                loss = loss + F.binary_cross_entropy_with_logits(out["logit_n"], t_qn[idx_t])
                # L_p：极性头，非中性样本 + 边界加权
                pm = t_polmask[idx_t]
                if bool(pm.any()):
                    lp = F.binary_cross_entropy_with_logits(
                        out["logit_p"][pm], t_poly[idx_t][pm], weight=t_polwv[idx_t][pm])
                    loss = loss + args.lam_p * lp
            else:
                # 单头消融：全类 BAS 软化软交叉熵
                logp = F.log_softmax(out["logits"], -1)
                lsm = -(t_qt[idx_t] * logp).sum(-1)
                loss = loss + lsm.mean()
            if args.lam_val > 0:
                loss = loss + args.lam_val * F.smooth_l1_loss(out["val"], yv)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < steps - 1:
                sched.step()
        vm = eval_badh(model, va, args, device, layers)
        vacc, vf1 = val_score(vm, args)
        hist.append({"ep": ep, "v_acc": round(vacc, 4), "v_f1": round(vf1, 4)})
        if vacc > best["acc"][0]:
            best["acc"] = (vacc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if vf1 > best["f1"][0]:
            best["f1"] = (vf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    # ============ 测试（f1sel 主口径 + accsel 对照） ============
    results = {}
    for sel, tag in (("f1", "f1sel"), ("acc", "accsel")):
        model.load_state_dict(best[sel][1]); model.to(device)
        mte = eval_badh(model, te, args, device, layers)
        if args.head == "dual":
            pred0 = decide_dual(mte["pn"], mte["pp"], 0.5)
        else:
            pred0 = mte["P"].argmax(1)
        r = metrics_from_pred(pred0, mte["y"])
        try:
            r["neutral_auroc"] = round(float(roc_auc_score(mte["y"] == 1, mte["pn"])), 4) \
                if args.head == "dual" else round(float(roc_auc_score(mte["y"] == 1, mte["P"][:, 1])), 4)
        except Exception:
            r["neutral_auroc"] = None
        off = official_metrics(mte["val"], mte["yv"])
        if off:
            r["official"] = off
        if tag == "f1sel":
            # θn 选择/固定工作点/Pareto（主口径：f1 checkpoint）
            mva = eval_badh(model, va, args, device, layers)
            r["thn"] = thn_select_and_report(mva, mte, args)
            # 5 seeds 对齐论文口径：dump pn/pp 供跨配置聚合分析
            dump_dir = f"{OUT}/badh_dump"
            os.makedirs(dump_dir, exist_ok=True)
            np.savez_compressed(f"{dump_dir}/{args.name}_{seed}.npz",
                                y=mte["y"], yv=mte["yv"], val=mte["val"],
                                pred=pred0,
                                **({"pn": mte["pn"], "pp": mte["pp"]} if args.head == "dual"
                                   else {"P": mte["P"]}))
        results[tag] = r
        results[f"{tag}_valid_{sel}"] = round(best[sel][0], 4)

    return {"seed": seed, "name": args.name, "head": args.head,
            "bas_mode": args.bas_mode, "v0": args.v0, "sigma": args.sigma,
            "tau_soft": args.tau_soft, "lam_p": args.lam_p, "lam_val": args.lam_val,
            "pol_w": bool(args.pol_w), "bigru": bool(args.bigru), "mods": args.mods,
            "use_lp": bool(args.use_lp), "text": args.text,
            "epochs": args.epochs, "batch": args.batch, "lr": args.lr, "wd": args.wd,
            "soft_centers": centers.tolist(), "n_params": n_params,
            "f1sel": results["f1sel"], "accsel": results["accsel"],
            "hist": hist[-5:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="badh_smoke")
    ap.add_argument("--head", default="dual", choices=["dual", "single"])
    ap.add_argument("--bas_mode", default="gauss",
                    choices=["gauss", "none", "full", "rect", "linear"])
    ap.add_argument("--v0", type=float, default=0.275)
    ap.add_argument("--sigma", type=float, default=0.12)
    ap.add_argument("--tau_soft", type=float, default=0.3)
    ap.add_argument("--lam_p", type=float, default=1.0)
    ap.add_argument("--lam_val", type=float, default=0.5)
    ap.add_argument("--pol_w", type=int, default=1)
    ap.add_argument("--bigru", type=int, default=0)
    ap.add_argument("--use_lp", type=int, default=0,
                    help="1=音频帧特征尾部拼接 CTC 后验 top-K 概率（语音概率注入）")
    ap.add_argument("--mods", default="atv")
    ap.add_argument("--text", default="bgeb")
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--layers", default="36,48")
    ap.add_argument("--seeds", default="42,123,777,2024,31415")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dt", type=int, default=128)
    ap.add_argument("--dv", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--maxt", type=int, default=160)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    assert set(args.mods) <= set(MODS_CANON) and args.mods, "mods 必须是 a/t/v 的非空子集"
    assert not args.use_lp or "a" in args.mods, "use_lp 需要音频分支 (a)"
    out_path = f"{OUT}/badh_{args.name}.json"
    res = []
    for sd in [int(x) for x in args.seeds.split(",")]:
        t0 = time.time()
        r = run_one(args, sd)
        r["secs"] = round(time.time() - t0, 1)
        res.append(r)
        ra = r["f1sel"]
        print(f"[{args.name} seed {sd}] f1sel acc={ra['acc']:.4f} f1={ra['macro_f1']:.4f} "
              f"mid={ra['per_class_recall'][1]} neg={ra['per_class_recall'][0]} "
              f"neu_n={ra['pred_neu_count']} | thn={r['f1sel'].get('thn', {}).get('constrained', {}).get('th_n')} "
              f"| {r['secs']}s", flush=True)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    print("done ->", out_path, flush=True)


if __name__ == "__main__":
    main()
