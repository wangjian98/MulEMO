#!/usr/bin/env python3
"""
emo_core：当前主线（U4）自包含的基础库
  - 数据读取：冻结帧级特征 npz（SenseVoice-Small L48）+ 标签/valence
  - 读出模块：注意力池化 / MLP / self-attention 等若干变体（U3 结论沉淀下来的那部分）
  - 评估：acc / macro_f1 / per-class recall / acc2,3,5 / MAE（按 metricsTop 口径）

⚠️ 本文件不依赖任何已废弃的旧版方法代码，可独立运行。
标签口径：CH-SIMS 三分类 Positive(0) / Negative(2) / Neutral(1)
"""
import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = "/home/ubuntu/mulEMO"
OUT_DIR = f"{BASE}/emo_out"
DATA = f"{BASE}/data/u1_dataset.jsonl"
VOCAB = 25055
D_HEMO = 512

MS2 = [-1.01, 0.0, 1.01]
MS3 = [-1.01, -0.1, 0.1, 1.01]
MS5 = [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]


def to_bin(v, ms):
    out = np.zeros_like(v)
    for i in range(len(ms) - 1):
        out[(v > ms[i]) & (v <= ms[i + 1])] = i
    return out


# ---------------- 数据 ----------------
class Split:
    """读冻结特征 npz：{frames_tag}_{split}.npz + 同名 _uid.json"""

    def __init__(self, tag, frames_tag):
        z = np.load(f"{OUT_DIR}/{frames_tag}_{tag}.npz")
        uid = json.load(open(f"{OUT_DIR}/{frames_tag}_{tag}_uid.json"))
        off = z["off"]
        nframes = int(off[-1])
        self.ids = z["ids"] if "ids" in z.files else np.zeros((nframes, 1), np.int32)
        self.lp = z["lp"] if "lp" in z.files else np.full((nframes, 1), -20.0, np.float16)
        self.hemo = {int(k.replace("hemo_l", "")): z[k] for k in z.files if k.startswith("hemo_l")}
        self.off = off
        self.uid = uid
        meta = {json.loads(l)["uid"]: json.loads(l)
                for l in open(DATA, encoding="utf-8")}
        self.label = np.array([meta[u]["label"] for u in uid])
        self.valence = np.array([meta[u]["valence"] for u in uid], dtype=np.float32)
        self.n = len(uid)

    def get(self, i):
        a, b = self.off[i], self.off[i + 1]
        return dict(hemo={k: v[a:b] for k, v in self.hemo.items()},
                    ids=self.ids[a:b], lp=self.lp[a:b])


def collate(batch, emo_layer, maxT=160, train=True, rng=None):
    H, I, L = [], [], []
    for it in batch:
        h = it["hemo"][emo_layer]
        ids, lp = it["ids"], it["lp"]
        T = min(h.shape[0], maxT)
        if train and T > 32:
            st = rng.randint(0, max(1, T - 32))
            T = min(T, st + rng.randint(48, maxT)) if T > 48 else T
        h = h[:T].astype(np.float32)
        ids = ids[:T].astype(np.int64)
        lp = lp[:T].astype(np.float32)
        if train and T > 10:      # 帧级 masking 增广
            nm = max(1, int(T * 0.08))
            mpos = rng.sample(range(T), nm)
            h[mpos] = 0.0
            lp[mpos] = -20.0
        H.append(h); I.append(ids); L.append(lp)
    T = max(x.shape[0] for x in H)
    K = I[0].shape[1]
    Hh = np.zeros((len(H), T, D_HEMO), np.float32)
    Ii = np.zeros((len(H), T, K), np.int64)
    Ll = np.full((len(H), T, K), -20.0, np.float32)
    M = np.zeros((len(H), T), np.float32)
    for i, (h, ids, lp) in enumerate(zip(H, I, L)):
        t = h.shape[0]
        Hh[i, :t] = h; Ii[i, :t] = ids; Ll[i, :t] = lp; M[i, :t] = 1.0
    return (torch.from_numpy(Hh), torch.from_numpy(Ii), torch.from_numpy(Ll),
            torch.from_numpy(M))


# ---------------- 评估 ----------------
def eval_metrics(logits, val_pred, y, yv):
    pred = logits.argmax(1)
    acc = float((pred == y).mean())
    f1s = []
    for c in range(3):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    out = {"acc": acc, "macro_f1": float(np.mean(f1s)),
           "per_class_f1": [round(x, 4) for x in f1s]}
    rec = []
    for c in range(3):
        tp = int(((pred == c) & (y == c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        rec.append(round(tp / (tp + fn), 4) if tp + fn else 0.0)
    out["per_class_recall"] = rec
    if val_pred is not None:
        p = np.clip(val_pred, -1, 1)
        t = np.clip(yv, -1, 1)
        out["mae"] = float(np.mean(np.abs(p - t)))
        out["acc2"] = float((to_bin(p, MS2) == to_bin(t, MS2)).mean())
        out["acc3"] = float((to_bin(p, MS3) == to_bin(t, MS3)).mean())
        out["acc5"] = float((to_bin(p, MS5) == to_bin(t, MS5)).mean())
    return out


# ---------------- 读出模块 ----------------
class Head(nn.Module):
    """
    变体：
      base     : mean+max 池化 → Linear
      mlp      : mean+max 池化 → 2 层 MLP
      attn     : 帧级注意力池化（1 个可学习 query）→ Linear
      attn_mlp : 注意力池化 → MLP
      attn_max : 注意力池化 ⊕ max-pool → MLP
      sa1/sa2  : 帧级 1/2 层 self-attention → mean+max → MLP
    """

    def __init__(self, variant, d=128, drop=0.2, heads=4):
        super().__init__()
        self.variant = variant
        self.d = d
        self.hemo_proj = nn.Sequential(nn.LayerNorm(D_HEMO), nn.Linear(D_HEMO, d), nn.GELU())
        if variant in ("sa1", "sa2"):
            nl = 1 if variant == "sa1" else 2
            self.sa = nn.ModuleList()
            for _ in range(nl):
                self.sa.append(nn.ModuleDict({
                    "ln": nn.LayerNorm(d),
                    "attn": nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True),
                }))
        # 池化 / 分类头
        if variant == "base":
            self.pool = "meanmax"
            clf_in = 2 * d
        elif variant == "mlp":
            self.pool = "meanmax"
            clf_in = 2 * d
        elif variant in ("sa1", "sa2"):
            self.pool = "meanmax"
            clf_in = 2 * d
        elif variant == "attn":
            self.pool = "attn"
            self.q = nn.Parameter(torch.randn(1, d) * 0.02)
            clf_in = d
        elif variant in ("attn_mlp", "attn_max"):
            self.pool = "attn_max" if variant == "attn_max" else "attn"
            self.q = nn.Parameter(torch.randn(1, d) * 0.02)
            clf_in = 2 * d if self.pool == "attn_max" else d
        else:
            raise ValueError(variant)
        self.drop = nn.Dropout(drop)
        if variant in ("mlp", "attn_mlp", "attn_max", "sa1", "sa2"):
            self.clf = nn.Sequential(nn.Linear(clf_in, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 3))
            self.val = nn.Sequential(nn.Linear(clf_in, 128), nn.GELU(), nn.Dropout(drop), nn.Linear(128, 1))
        else:
            self.clf = nn.Linear(clf_in, 3)
            self.val = nn.Linear(clf_in, 1)

    def _attn_pool(self, z, mask):
        B, T, d = z.shape
        q = self.q.expand(B, -1, -1)
        scores = (z * q).sum(-1) / (d ** 0.5)
        scores = scores.masked_fill(mask < 0.5, -1e4)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return (z * w).sum(1)

    def _meanmax(self, z, mask):
        m = mask.unsqueeze(-1)
        denom = mask.sum(1, keepdim=True).clamp(min=1.0)
        mean = (z * m).sum(1) / denom
        mx = z.masked_fill(m == 0, -1e4).max(1).values
        return torch.cat([mean, mx], -1)

    def forward(self, memo, ids, lp, mask):
        m = mask.unsqueeze(-1)
        h = self.hemo_proj(memo) * m
        if self.variant in ("sa1", "sa2"):
            z = h
            for blk in self.sa:
                zz = blk["ln"](z)
                a, _ = blk["attn"](zz, zz, zz, key_padding_mask=(mask < 0.5))
                z = (z + a) * m
        else:
            z = h
        z = self.drop(z)
        if self.pool == "meanmax":
            feat = self._meanmax(z, mask)
        elif self.pool == "attn":
            feat = self._attn_pool(z, mask)
        else:
            feat = torch.cat([self._attn_pool(z, mask), z.masked_fill(m == 0, -1e4).max(1).values], -1)
        return self.clf(feat), self.val(feat).squeeze(-1)
