#!/usr/bin/env python3
"""
train_gatefuse.py —— GateFuse-Emo：双门控多模态情绪感知模型

设计（对齐 mulEMO 已有结论：瓶颈在「可靠性/中间类」而非模型规模）
────────────────────────────────────────────────────────────
三路模态
  音频 : frames_*.npz（SenseVoice-Small L36+L48 帧级 hidden states）→ 拼接→投影→注意力+max 池化
  文本 : bge-base-zh-v1.5 句向量（oracle 转写 或 ASR 转写）
  视频 : CH-SIMS v2.0 pkl 里的 vision(232×177) → mean+std 池化（此前项目从未用过视频模态）

门 1 · 可靠性门 Reliability Gate（逐模态、逐样本）
  q_m = 模态质量代理（音频有效帧占比 / 文本向量范数 / 视频有效帧占比）
  r_m = σ( MLP([h_m ; q_m]) ) ∈ (0,1)
  h'_m = r_m ⊙ h_m；训练时按 0.15 概率对某个模态整体置 0（modality dropout），防止单模态依赖

门 2 · 一致性门 Consistency Gate（跨模态、逐样本）
  p_m = softmax(各模态自己的分类头 h'_m) → 三个分布
  一致性特征 = 3 组表征余弦 + 3 组分布 JS 散度 + 融合分布熵
  c = σ( MLP(cons) ) ∈ (0,1)
  feat = c · fuse([h'_a,h'_t,h'_v]) + (1-c) · consensus([p_a,p_t,p_v])
  → 模态互相打架时自动退回「单模态共识」分支（对应产品的降级/转人工语义）

输出头
  clf 3 分类（主）· val 连续价量回归（辅助）· ord 5 档序数（辅助）
  各模态还有独立分类头（辅助 CE + 提供单模态预测用于分析）

评估口径与项目其余实验完全一致：argmax_accsel / argmax_f1sel / calib(valid 拟合 logit 偏置)
指标：acc / macro_f1 / per-class recall / acc3 / acc5 / MAE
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
GF_DATA = f"{BASE}/data/gatefuse"
D_HEMO = E.D_HEMO


# ============================ 数据 ============================
class GFSplit:
    """把音频帧（frames npz）+ 文本向量（bge）+ 视频池化特征（pkl）按 uid 对齐到同一顺序"""

    def __init__(self, split, frames_tag="frames", text_tag="bgeb", layers=(36, 48), maxt=160):
        self.sp = E.Split(split, frames_tag)          # 帧级音频 + label + valence + uid
        self.uid = list(self.sp.uid)
        self.layers = list(layers)
        self.maxt = maxt
        n = len(self.uid)

        # ---- 文本（按 uid 对齐）----
        tp = f"{OUT}/{text_tag}_{split}.npy"
        tu = f"{OUT}/{text_tag}_{split}_uid.json"
        self.text = np.zeros((n, 768), np.float32)
        self.text_ok = False
        if os.path.exists(tp):
            v = np.load(tp)
            m = {u: i for i, u in enumerate(json.load(open(tu)))}
            idx = np.array([m.get(u, -1) for u in self.uid])
            ok = idx >= 0
            self.text[ok] = v[idx[ok]]
            self.text_ok = bool(ok.all())
            self.text_dim = v.shape[1]
        else:
            self.text_dim = 768

        # ---- 视频（按 uid 对齐）----
        vp = f"{GF_DATA}/{split}.npz"
        self.vis = np.zeros((n, 354), np.float32)
        self.vlen = np.zeros(n, np.float32)
        self.reg_M = np.zeros(n, np.float32)
        self.vis_ok = False
        if os.path.exists(vp):
            z = np.load(vp)
            m = {u: i for i, u in enumerate(list(z["uid"]))}
            idx = np.array([m.get(u, -1) for u in self.uid])
            ok = idx >= 0
            self.vis[ok] = np.concatenate([z["vis_mean"][idx[ok]], z["vis_std"][idx[ok]]], 1)
            self.vlen[ok] = z["vlen"][idx[ok]]
            self.reg_M[ok] = z["reg_M"][idx[ok]]
            self.vis_ok = bool(ok.all())

        self.n = n
        self.label = self.sp.label
        self.valence = self.sp.valence

    def frames(self, i):
        return self.sp.get(i)


def collate(idx_list, sp, layers, maxt, train, rng, need_audio=True):
    """返回 audio 帧张量 (B,T,sum_d)、mask、label、valence、以及文本/视频/质量代理"""
    if need_audio:
        H, T = [], []
        for i in idx_list:
            it = sp.frames(i)
            hs = [it["hemo"][l] for l in layers]
            t = min(hs[0].shape[0], maxt)
            if train and t > 32:
                st = rng.randint(0, max(1, t - 32))
                t = min(t, st + rng.randint(48, maxt)) if t > 48 else t
            h = np.concatenate([x[:t].astype(np.float32) for x in hs], axis=1)
            if train and t > 10:
                nm = max(1, int(t * 0.08))
                for p in rng.sample(range(t), nm):
                    h[p] = 0.0
            H.append(h)
        T = max(x.shape[0] for x in H)
        D = H[0].shape[1]
        Hh = np.zeros((len(H), T, D), np.float32)
        M = np.zeros((len(H), T), np.float32)
        for i, h in enumerate(H):
            Hh[i, :h.shape[0]] = h
            M[i, :h.shape[0]] = 1.0
    else:
        Hh = M = None
    y = sp.label[idx_list]
    yv = sp.valence[idx_list]
    tx = sp.text[idx_list]
    vs = sp.vis[idx_list]
    vl = sp.vlen[idx_list]
    return (torch.from_numpy(Hh) if Hh is not None else None,
            torch.from_numpy(M) if M is not None else None,
            torch.from_numpy(y), torch.from_numpy(yv),
            torch.from_numpy(tx), torch.from_numpy(vs), torch.from_numpy(vl))


# ============================ 模型 ============================
def js_div(p, q, eps=1e-8):
    m = 0.5 * (p + q)
    return 0.5 * (p * (torch.log(p + eps) - torch.log(m + eps))).sum(-1) \
         + 0.5 * (q * (torch.log(q + eps) - torch.log(m + eps))).sum(-1)


class GateFuse(nn.Module):
    def __init__(self, d_audio, d_text, d_vis, mods=("a", "t", "v"), gate="both",
                 d=128, dt=128, dv=128, dropout=0.3, n_cls=3, p_mod=0.15):
        super().__init__()
        self.mods = tuple(mods)
        self.gate = gate
        self.d, self.dt, self.dv = d, dt, dv
        self.d_text, self.d_vis = d_text, d_vis
        self.p_mod = p_mod
        self.use_rel = gate in ("rel", "both")
        self.use_cons = gate in ("cons", "both")

        self.audio_proj = nn.Sequential(nn.LayerNorm(d_audio), nn.Linear(d_audio, d), nn.GELU())
        self.text_proj = nn.Sequential(nn.LayerNorm(d_text), nn.Linear(d_text, dt), nn.GELU())
        self.vis_proj = nn.Sequential(nn.LayerNorm(d_vis), nn.Linear(d_vis, dv), nn.GELU())
        self.q_audio = nn.Parameter(torch.randn(1, d) * 0.02)
        self.drop = nn.Dropout(dropout)

        dims = {"a": 2 * d, "t": dt, "v": dv}

        # 门 1：可靠性门（逐模态样本级）
        if self.use_rel:
            self.rel = nn.ModuleDict({
                m: nn.Sequential(nn.Linear(dims[m] + 2, 64), nn.GELU(), nn.Linear(64, 1))
                for m in self.mods})

        # 各模态独立分类头（辅助 CE + 一致性计算 + 单模态分析）
        self.mod_head = nn.ModuleDict({m: nn.Linear(dims[m], n_cls) for m in self.mods})
        # 一致性比较用的统一投影空间（各模态维度不同）
        self.cons_proj = nn.ModuleDict({m: nn.Linear(dims[m], d) for m in self.mods})

        # 门 2：一致性门
        n_pairs = len(self.mods) * (len(self.mods) - 1) // 2
        self.n_pairs = n_pairs
        cons_dim = n_pairs + n_pairs + 1
        if self.use_cons:
            self.cons = nn.Sequential(nn.Linear(cons_dim, 64), nn.GELU(), nn.Linear(64, 1))

        d_sum = sum(dims[m] for m in self.mods)
        self.fuse = nn.Sequential(nn.Linear(d_sum, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 256))
        self.consensus = nn.Sequential(nn.Linear(n_cls * len(self.mods), 128), nn.GELU(),
                                       nn.Linear(128, 256))
        self.clf = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, n_cls))
        self.val = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))
        self.ord = nn.Linear(256, 5)

    # ---- 音频注意力池化 ----
    def _attn_pool(self, z, mask):
        B, T, d = z.shape
        q = self.q_audio.expand(B, -1, -1)
        scores = (z * q).sum(-1) / (d ** 0.5)
        scores = scores.masked_fill(mask < 0.5, -1e4)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return (z * w).sum(1)

    def forward(self, audio, mask, tx, vs, vl, train=False):
        feats, qualities, logits_m = {}, {}, {}

        if "a" in self.mods:
            z = self.audio_proj(audio) * mask.unsqueeze(-1)
            att = self._attn_pool(self.drop(z), mask)
            mx = z.masked_fill(mask.unsqueeze(-1) == 0, -1e4).max(1).values
            feats["a"] = torch.cat([att, mx], -1)
            nvalid = mask.sum(1) / max(1, mask.shape[1])
            qualities["a"] = torch.stack([nvalid, torch.ones_like(nvalid)], -1)
        if "t" in self.mods:
            feats["t"] = self.drop(self.text_proj(tx))
            nrm = tx.norm(dim=1) / (np.sqrt(self.d_text) + 1e-6)
            qualities["t"] = torch.stack([nrm, torch.ones_like(nrm)], -1)
        if "v" in self.mods:
            feats["v"] = self.drop(self.vis_proj(vs))
            r = vl / 232.0
            qualities["v"] = torch.stack([r, (vl >= 32).float()], -1)

        # 门 1：可靠性门
        rel = {}
        for m in self.mods:
            if self.use_rel:
                r = torch.sigmoid(self.rel[m](torch.cat([feats[m], qualities[m]], -1))).squeeze(-1)
            else:
                r = torch.ones(feats[m].shape[0], device=feats[m].device)
            if train and self.use_rel and len(self.mods) > 1 and self.p_mod > 0:
                drop_m = (torch.rand(feats[m].shape[0], device=feats[m].device) < self.p_mod)
                r = r * (~drop_m).float()
            rel[m] = r
            feats[m] = feats[m] * r.unsqueeze(-1)

        # 各模态分布
        for m in self.mods:
            logits_m[m] = self.mod_head[m](feats[m])

        # 门 2：一致性门
        cons_vec, c = None, None
        if self.use_cons:
            keys = list(self.mods)
            zc = {m: F.normalize(self.cons_proj[m](feats[m]), dim=-1) for m in keys}
            cos_list, js_list = [], []
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    mi, mj = keys[i], keys[j]
                    cos_list.append((zc[mi] * zc[mj]).sum(-1))
                    pi = torch.softmax(logits_m[mi], -1)
                    pj = torch.softmax(logits_m[mj], -1)
                    js_list.append(js_div(pi, pj))
            pm = torch.stack([torch.softmax(logits_m[m], -1) for m in keys], 0)   # (M,B,C)
            ent = -(pm.mean(0) * torch.log(pm.mean(0) + 1e-8)).sum(-1, keepdim=True)
            cons_vec = torch.cat([torch.stack(cos_list, -1) if cos_list else torch.zeros(feats[keys[0]].shape[0], 0, device=feats[keys[0]].device),
                                  torch.stack(js_list, -1) if js_list else torch.zeros(feats[keys[0]].shape[0], 0, device=feats[keys[0]].device),
                                  ent], -1)
            c = torch.sigmoid(self.cons(cons_vec)).squeeze(-1)

        fused = self.fuse(torch.cat([feats[m] for m in self.mods], -1))
        cons_feat = self.consensus(torch.cat([torch.softmax(logits_m[m], -1) for m in self.mods], -1))
        if self.use_cons:
            feat = c.unsqueeze(-1) * fused + (1 - c).unsqueeze(-1) * cons_feat
        else:
            feat = fused
        out = {"logits": self.clf(feat), "val": self.val(feat).squeeze(-1), "ord": self.ord(feat)}
        out["mod_logits"] = logits_m
        out["rel"] = rel
        out["c"] = c
        return out


# ============================ 训练 ============================
def eval_all(model, sp, args, device, need_audio, layers, maxT):
    model.eval()
    n = sp.n
    L, V, Y, YV, RL, CV = [], [], [], [], [], []
    with torch.no_grad():
        for s in range(0, n, 64):
            idx = list(range(s, min(n, s + 64)))
            a, m, y, yv, tx, vs, vl = collate(idx, sp, layers, maxT, False, None, need_audio)
            a = a.to(device) if a is not None else None
            m = m.to(device) if m is not None else None
            out = model(a, m, tx.to(device), vs.to(device), vl.to(device), train=False)
            L.append(out["logits"].cpu().numpy())
            V.append(out["val"].cpu().numpy())
            Y.append(y.numpy())
            YV.append(yv.numpy())
    L = np.concatenate(L); V = np.concatenate(V); Y = np.concatenate(Y); YV = np.concatenate(YV)
    acc, f1 = acc_f1(L, Y)
    mae = float(np.mean(np.abs(np.clip(V, -1, 1) - np.clip(YV, -1, 1))))
    return {"acc": acc, "macro_f1": f1, "mae": mae,
            "acc3": float((E.to_bin(np.clip(V, -1, 1), E.MS3) == E.to_bin(np.clip(YV, -1, 1), E.MS3)).mean()),
            "acc5": float((E.to_bin(np.clip(V, -1, 1), E.MS5) == E.to_bin(np.clip(YV, -1, 1), E.MS5)).mean())}


def acc_f1(logits, y):
    pred = logits.argmax(1)
    acc = float((pred == y).mean())
    f1s = []
    for c in range(3):
        tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum()); fn = int(((pred != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return acc, float(np.mean(f1s))


def fit_bias(valid_logits, valid_y, iters=200, lr=0.05):
    """在 valid 上拟合两个 logit 偏置（类别 1 vs 0/2），用于 calib 口径"""
    L = torch.tensor(valid_logits, dtype=torch.float32)
    y = torch.tensor(valid_y, dtype=torch.long)
    b = torch.zeros(2, requires_grad=True)
    opt = torch.optim.Adam([b], lr=lr)
    for _ in range(iters):
        lg = L.clone()
        lg[:, 1] = lg[:, 1] + b[0]
        lg[:, 2] = lg[:, 2] + b[1]
        loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); opt.step()
    return b.detach().numpy()


def run_one(args, seed):
    device = args.device
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed)
    torch.cuda.manual_seed_all(seed)

    layers = [int(x) for x in args.layers.split(",")]
    mods = tuple(args.mods)
    need_audio = "a" in mods
    tr = GFSplit("train", args.frames, args.text, layers)
    va = GFSplit("valid", args.frames, args.text, layers)
    te = GFSplit("test", args.frames, args.text, layers)
    if "t" in mods and not tr.text_ok:
        raise RuntimeError(f"文本向量 {args.text} 不可用")
    if "v" in mods and not tr.vis_ok:
        raise RuntimeError("视频特征不可用（先跑 prep_gatefuse.py）")

    d_audio = sum(D_HEMO for _ in layers)
    model = GateFuse(d_audio=d_audio, d_text=tr.text_dim, d_vis=tr.vis.shape[1],
                     mods=mods, gate=args.gate, d=args.d, dt=args.dt, dv=args.dv,
                     dropout=args.dropout, p_mod=args.p_mod).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * max(1, tr.n // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.2)

    # 类别权重（cw 口径）
    cnt = np.bincount(tr.label, minlength=3).astype(np.float32)
    w_ce = torch.tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), dtype=torch.float32, device=device)
    w_cw = torch.tensor(cnt.sum() / np.maximum(cnt, 1), dtype=torch.float32, device=device)

    def ordinal_target(v):
        b = E.to_bin(np.clip(v, -1, 1), E.MS5).astype(int)
        t = np.zeros((len(b), 5), np.float32)
        t[np.arange(len(b)), b] = 1.0
        return torch.tensor(t, device=device)

    best = {"acc": (-1, None, None), "f1": (-1, None, None)}
    hist = []
    for ep in range(args.epochs):
        model.train()
        idxs = list(range(tr.n)); rng.shuffle(idxs)
        for s in range(0, tr.n, args.batch):
            bidx = idxs[s:s + args.batch]
            if len(bidx) < 2:
                continue
            a, m, y, yv, tx, vs, vl = collate(bidx, tr, layers, args.maxt, True, rng, need_audio)
            a = a.to(device) if a is not None else None
            m = m.to(device) if m is not None else None
            y = y.to(device); yv = yv.to(device)
            out = model(a, m, tx.to(device), vs.to(device), vl.to(device), train=True)
            loss = 0.0
            for lname in args.losses.split(","):
                w = w_ce if lname == "ce" else w_cw
                loss = loss + F.cross_entropy(out["logits"], y, weight=w)
            for mo, lg in out["mod_logits"].items():
                loss = loss + args.lam_mod * F.cross_entropy(lg, y)
            loss = loss + args.lam_val * F.smooth_l1_loss(out["val"], yv)
            loss = loss + args.lam_ord * F.binary_cross_entropy_with_logits(out["ord"], ordinal_target(yv.cpu().numpy()))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < steps - 1:
                sched.step()
        # valid 评估
        vm = eval_all(model, va, args, device, need_audio, layers, args.maxt)
        hist.append({"ep": ep, "v_acc": vm["acc"], "v_f1": vm["macro_f1"]})
        if vm["acc"] > best["acc"][0]:
            best["acc"] = (vm["acc"], ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if vm["macro_f1"] > best["f1"][0]:
            best["f1"] = (vm["macro_f1"], ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    def test_with(state, sel):
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        n = te.n
        L, V, Y, YV = [], [], [], []
        with torch.no_grad():
            for s in range(0, n, 64):
                idx = list(range(s, min(n, s + 64)))
                a, m, y, yv, tx, vs, vl = collate(idx, te, layers, args.maxt, False, None, need_audio)
                a = a.to(device) if a is not None else None
                m = m.to(device) if m is not None else None
                out = model(a, m, tx.to(device), vs.to(device), vl.to(device), train=False)
                L.append(out["logits"].cpu().numpy()); V.append(out["val"].cpu().numpy())
                Y.append(y.numpy()); YV.append(yv.numpy())
        L = np.concatenate(L); V = np.concatenate(V); Y = np.concatenate(Y); YV = np.concatenate(YV)
        return L, V, Y, YV

    # argmax_accsel
    L, V, Y, YV = test_with(best["acc"][2], "acc")
    acc_a, f1_a = acc_f1(L, Y)
    pred = L.argmax(1)
    rec = [round(float(((pred == c) & (Y == c)).sum() / max(1, ((Y == c)).sum())), 4) for c in range(3)]
    cm = [[int(((pred == j) & (Y == i)).sum()) for j in range(3)] for i in range(3)]
    r_acc = {"acc": acc_a, "macro_f1": f1_a, "per_class_recall": rec,
             "mae": float(np.mean(np.abs(np.clip(V, -1, 1) - np.clip(YV, -1, 1)))),
             "acc3": float((E.to_bin(np.clip(V, -1, 1), E.MS3) == E.to_bin(np.clip(YV, -1, 1), E.MS3)).mean()),
             "acc5": float((E.to_bin(np.clip(V, -1, 1), E.MS5) == E.to_bin(np.clip(YV, -1, 1), E.MS5)).mean()),
             "epoch": best["acc"][1], "valid_acc": best["acc"][0], "confusion": cm}

    # argmax_f1sel
    L2, V2, Y2, YV2 = test_with(best["f1"][2], "f1")
    acc_f, f1_f = acc_f1(L2, Y2)
    r_f1 = {"acc": acc_f, "macro_f1": f1_f, "epoch": best["f1"][1], "valid_f1": best["f1"][0]}

    # calib（在 valid 上拟合偏置，用 accsel 模型）
    vl_logits, vl_y = [], []
    model.load_state_dict(best["acc"][2]); model.to(device); model.eval()
    with torch.no_grad():
        for s in range(0, va.n, 64):
            idx = list(range(s, min(va.n, s + 64)))
            a, m, y, yv, tx, vs, vl = collate(idx, va, layers, args.maxt, False, None, need_audio)
            a = a.to(device) if a is not None else None
            m = m.to(device) if m is not None else None
            out = model(a, m, tx.to(device), vs.to(device), vl.to(device), train=False)
            vl_logits.append(out["logits"].cpu().numpy()); vl_y.append(y.numpy())
    b = fit_bias(np.concatenate(vl_logits), np.concatenate(vl_y))
    Lc = L.copy(); Lc[:, 1] += b[0]; Lc[:, 2] += b[1]
    acc_c, f1_c = acc_f1(Lc, Y)
    predc = Lc.argmax(1)
    recc = [round(float(((predc == c) & (Y == c)).sum() / max(1, ((Y == c)).sum())), 4) for c in range(3)]
    r_cal = {"acc": acc_c, "macro_f1": f1_c, "per_class_recall": recc, "bias": b.tolist()}

    return {"seed": seed, "mods": "".join(mods), "gate": args.gate, "text": args.text,
            "layers": layers, "argmax_accsel": r_acc, "argmax_f1sel": r_f1, "calib": r_cal,
            "hist": hist[-5:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mods", default="atv", help="使用的模态：a/t/v 任意组合")
    ap.add_argument("--gate", default="both", choices=["none", "rel", "cons", "both"])
    ap.add_argument("--text", default="bgeb")
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--layers", default="36,48")
    ap.add_argument("--seeds", default="42,123,777")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dt", type=int, default=128)
    ap.add_argument("--dv", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--maxt", type=int, default=160)
    ap.add_argument("--lam_mod", type=float, default=0.3)
    ap.add_argument("--lam_val", type=float, default=0.5)
    ap.add_argument("--lam_ord", type=float, default=0.2)
    ap.add_argument("--p_mod", type=float, default=0.15)
    ap.add_argument("--losses", default="ce,cw")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="gatefuse_results.json")
    args = ap.parse_args()

    res = []
    for sd in [int(x) for x in args.seeds.split(",")]:
        t0 = time.time()
        r = run_one(args, sd)
        r["secs"] = round(time.time() - t0, 1)
        res.append(r)
        print(f"[seed {sd}] accsel acc={r['argmax_accsel']['acc']:.4f} f1={r['argmax_accsel']['macro_f1']:.4f} "
              f"mid={r['argmax_accsel']['per_class_recall'][1]} | calib f1={r['calib']['macro_f1']:.4f} "
              f"mid={r['calib']['per_class_recall'][1]} | {r['secs']}s", flush=True)
        with open(f"{OUT}/{args.out}", "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    print("done ->", f"{OUT}/{args.out}", flush=True)


if __name__ == "__main__":
    main()
