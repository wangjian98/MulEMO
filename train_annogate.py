#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_annogate.py —— AnnoGate-Emo：标注一致性监督的门控多模态情绪识别

实现《AnnoGate-Emo_改进模型与实验设计_20261202》：
  L1 外生标注一致性：κ_m=1-|v_m-v|/2, δ_m=|v_m-v|, spread, ctype(τ_δ)
  L2 通道可信度门：g_m=σ(MLP[h_m;κ_m;δ_m])，BCE(g_m,κ_m) 有监督，h̃=g⊙h（单分支软掩码）
  L3 单分支融合：z=fuse([h̃_a;h̃_t;h̃_v])，无 consensus 弱分支
  L4 头：主分类 / 序数（分段：两侧 bin5(v) + 中性 spread 三档）/ 模态独立分类
        / 模态价量回归（推理模式 A 自产 κ̂）/ 冲突类型头（ctype 4 类）
  L5 视频编码：Bi-GRU + 帧级加性注意力 + mean/std 残差（--bigru 1）
  决策：代价敏感风险最小化（§2.7，替代 calib；calib 仅保留作 legacy 对照口径）

配置链（--name，均 mods=atv）：
  A0  原 GateFuse 无门             --arch gf --gate none
  A1  原 atv_cons（自监督一致性门） --arch gf --gate cons
  A2  A1 + 外生监督门（仍双分支）   --arch gf --gate cons --exo_gate 1
  A3  单分支 + 外生门               --arch ag --ord_spread 0 --lam_conf 0 --bigru 0
  A4  A3 + 中性 spread 序数         --arch ag --ord_spread 1 --lam_conf 0 --bigru 0
  A5  A4 + 冲突类型头               --arch ag --ord_spread 1 --bigru 0
  A6  A5 + 视频 Bi-GRU（=A7 完整 AnnoGate） --arch ag --ord_spread 1 --bigru 1
  B1  A6 --lam_ord 0        B2  A6 --lam_mod 0 --lam_mval 0
  B3  A6 --lam_conf 0       B4  A6 --lam_g 0（门结构在、无监督）
  MB  A6 --gate_h_only 1（方案 B：门只看 h_m，仍用 κ 监督）
  L3* 简单基线（H5）：--plain 1 --bigru 1 --neutral_w {2,3,5} / --focal {1,2}
  C*  敏感性：A6 ± tau / lam_g / p_mod

推理模式（§7）：TF（真 κ 输入，上界）/ 模式 A（κ̂ 自产，需门+mval 头）/ 模式 B（MB 独立训练）

评估口径：argmax_accsel（主口径）/ argmax_f1sel / 代价敏感（base+ρ 扫描 1~10）/
  legacy calib（仅对照旧表）。指标全集见 §4.3。
"""
import os, sys, json, time, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emo_core as E

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
GF_DATA = f"{BASE}/data/gatefuse"
AG_DATA = f"{BASE}/data/annogate"
DUMP_DIR = f"{OUT}/annogate_dump"
D_HEMO = E.D_HEMO
MODS_CANON = ("a", "t", "v")
MODS_INDEX = {"a": 0, "t": 1, "v": 2}   # κ/δ/ravt 列序（对 atv 与枚举序一致）

# 代价矩阵 C[true, pred]（§2.7，显式业务假设，不从数据学）
COST_BASE = np.array([[0.0, 2.0, 5.0],
                      [1.0, 0.0, 1.0],
                      [3.0, 1.0, 0.0]])
RHO_GRID = np.round(np.arange(1.0, 10.01, 0.5), 2)   # ρ = C[Neg→P]/C[Neg→N]


# ============================ 数据 ============================
class AGSplit:
    """音频帧 + 文本向量 + 视频池化/原始帧 + 外生一致性量，全部按 frames uid 顺序对齐"""

    def __init__(self, split, frames_tag="frames", text_tag="bgeb", layers=(36, 48),
                 tau=0.2, need_raw_vis=False):
        self.sp = E.Split(split, frames_tag)
        self.uid = list(self.sp.uid)
        self.layers = list(layers)
        n = len(self.uid)

        # ---- 文本（bge 句向量，按 uid 对齐）----
        tp = f"{OUT}/{text_tag}_{split}.npy"
        tu = f"{OUT}/{text_tag}_{split}_uid.json"
        self.text = np.zeros((n, 768), np.float32)
        self.text_ok = False
        if os.path.exists(tp):
            v = np.load(tp)
            self.text = np.zeros((n, v.shape[1]), np.float32)   # 维度随 npy（bgebcat=1536）
            m = {u: i for i, u in enumerate(json.load(open(tu)))}
            idx = np.array([m.get(u, -1) for u in self.uid])
            ok = idx >= 0
            self.text[ok] = v[idx[ok]]
            self.text_ok = bool(ok.all())
            self.text_dim = v.shape[1]
        else:
            self.text_dim = 768

        # ---- gatefuse npz：视频池化 + vlen + reg_M/A/V/T ----
        z = np.load(f"{GF_DATA}/{split}.npz")
        m = {u: i for i, u in enumerate(list(z["uid"]))}
        idx = np.array([m.get(u, -1) for u in self.uid])
        assert (idx >= 0).all(), f"{split}: gatefuse npz 缺 uid"
        self.vis = np.concatenate([z["vis_mean"][idx], z["vis_std"][idx]], 1).astype(np.float32)
        self.vlen = z["vlen"][idx].astype(np.float32)
        self.reg_M = z["reg_M"][idx].astype(np.float32)
        # 列顺序转成 MODS_CANON (a,t,v)：pkl 里是 A / V / T
        self.reg_AVT = np.stack([z["reg_A"][idx], z["reg_T"][idx], z["reg_V"][idx]], 1).astype(np.float32)

        # ---- 外生一致性量（κ/δ 列序 = MODS_CANON）----
        d = np.abs(self.reg_AVT - self.reg_M[:, None])          # (N,3)
        self.kappa = (1 - d / 2).astype(np.float32)
        self.delta = d.astype(np.float32)
        self.spread = (self.reg_AVT.max(1) - self.reg_AVT.min(1)).astype(np.float32)
        self.maxd = self.delta.max(1).astype(np.float32)
        self.ctype = (self.delta > tau).sum(1).astype(np.int64)

        # ---- 原始视频帧（Bi-GRU 用）----
        self.vis_raw = None
        if need_raw_vis:
            zr = np.load(f"{AG_DATA}/{split}_vis.npz")
            mr = {u: i for i, u in enumerate(list(zr["uid"]))}
            ir = np.array([mr.get(u, -1) for u in self.uid])
            assert (ir >= 0).all(), f"{split}: annogate vis npz 缺 uid"
            self.vis_raw = zr["vis"][ir]                          # fp16 (N,232,177)
            assert np.allclose(zr["vlen"][ir], self.vlen, atol=1e-3), f"{split}: vlen 不一致"

        self.n = n
        self.label = self.sp.label
        self.valence = self.sp.valence

    def frames(self, i):
        return self.sp.get(i)


def collate(idx_list, sp, layers, maxt, train, rng, need_audio=True, need_raw_vis=False,
            use_lp=False):
    """audio 帧路径与 train_gatefuse.py 完全一致（随机裁剪/帧 dropout 增强）；
    额外返回外生一致性量与原始视频帧。
    use_lp=True：每帧 CTC 后验 top-K (lp, log-prob) 经 exp 转概率后拼接到 hemo 帧特征尾部（语音概率注入）。"""
    if need_audio:
        H = []
        for i in idx_list:
            it = sp.frames(i)
            hs = [it["hemo"][l] for l in layers]
            t = min(hs[0].shape[0], maxt)
            if train and t > 32:
                st = rng.randint(0, max(1, t - 32))
                t = min(t, st + rng.randint(48, maxt)) if t > 48 else t
            h = np.concatenate([x[:t].astype(np.float32) for x in hs], axis=1)
            if use_lp:
                h = np.concatenate([h, np.exp(it["lp"][:t].astype(np.float32))], axis=1)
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
        Hh, M = torch.from_numpy(Hh), torch.from_numpy(M)
    else:
        Hh = M = None
    b = dict(
        a=Hh, m=M,
        y=torch.from_numpy(sp.label[idx_list]),
        yv=torch.from_numpy(sp.valence[idx_list]),
        tx=torch.from_numpy(sp.text[idx_list]),
        vs=torch.from_numpy(sp.vis[idx_list]),
        vl=torch.from_numpy(sp.vlen[idx_list]),
        kap=torch.from_numpy(sp.kappa[idx_list]),
        dlt=torch.from_numpy(sp.delta[idx_list]),
        spread=torch.from_numpy(sp.spread[idx_list]),
        ctype=torch.from_numpy(sp.ctype[idx_list]),
        ravt=torch.from_numpy(sp.reg_AVT[idx_list]),
        maxd=torch.from_numpy(sp.maxd[idx_list]),
    )
    if need_raw_vis:
        b["vr"] = torch.from_numpy(sp.vis_raw[idx_list].astype(np.float32))
    return b


# ============================ 模型 ============================
def js_div(p, q, eps=1e-8):
    m = 0.5 * (p + q)
    return 0.5 * (p * (torch.log(p + eps) - torch.log(m + eps))).sum(-1) \
         + 0.5 * (q * (torch.log(q + eps) - torch.log(m + eps))).sum(-1)


class GateFuseExo(nn.Module):
    """原 GateFuse（逐字复刻，A0/A1 可复现）+ 可选外生监督门（A2）。
    exo 门在模态特征计算后、模态头/一致性门/融合之前生效：h̃_m = g_m ⊙ h_m"""

    def __init__(self, d_audio, d_text, d_vis, mods=("a", "t", "v"), gate="both",
                 d=128, dt=128, dv=128, dropout=0.3, n_cls=3, p_mod=0.15, exo_gate=False):
        super().__init__()
        self.mods = tuple(mods)
        self.gate = gate
        self.d, self.dt, self.dv = d, dt, dv
        self.d_text, self.d_vis = d_text, d_vis
        self.p_mod = p_mod
        self.use_rel = gate in ("rel", "both")
        self.use_cons = gate in ("cons", "both")
        self.exo_gate = exo_gate

        self.audio_proj = nn.Sequential(nn.LayerNorm(d_audio), nn.Linear(d_audio, d), nn.GELU())
        self.text_proj = nn.Sequential(nn.LayerNorm(d_text), nn.Linear(d_text, dt), nn.GELU())
        self.vis_proj = nn.Sequential(nn.LayerNorm(d_vis), nn.Linear(d_vis, dv), nn.GELU())
        self.q_audio = nn.Parameter(torch.randn(1, d) * 0.02)
        self.drop = nn.Dropout(dropout)

        dims = {"a": 2 * d, "t": dt, "v": dv}

        if self.use_rel:
            self.rel = nn.ModuleDict({
                m: nn.Sequential(nn.Linear(dims[m] + 2, 64), nn.GELU(), nn.Linear(64, 1))
                for m in self.mods})

        if self.exo_gate:
            self.exo = nn.ModuleDict({
                m: nn.Sequential(nn.Linear(dims[m] + 2, 64), nn.GELU(), nn.Linear(64, 1))
                for m in self.mods})

        self.mod_head = nn.ModuleDict({m: nn.Linear(dims[m], n_cls) for m in self.mods})
        self.cons_proj = nn.ModuleDict({m: nn.Linear(dims[m], d) for m in self.mods})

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

    def _attn_pool(self, z, mask):
        B, T, d = z.shape
        q = self.q_audio.expand(B, -1, -1)
        scores = (z * q).sum(-1) / (d ** 0.5)
        scores = scores.masked_fill(mask < 0.5, -1e4)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return (z * w).sum(1)

    def forward(self, audio, mask, tx, vs, vr, vl, train=False, kap=None, dlt=None, mode_a=False):
        # mode_a 仅对 AnnoGateNet 有意义；此处为签名兼容，忽略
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

        # ---- 外生监督门（A2 新增；在模态头/JS 门/融合之前）----
        g_exo = None
        if self.exo_gate:
            g_exo = {}
            for m in self.mods:
                ki = MODS_INDEX[m]
                gm = torch.sigmoid(self.exo[m](
                    torch.cat([feats[m], kap[:, ki:ki + 1], dlt[:, ki:ki + 1]], -1))).squeeze(-1)
                if train and self.p_mod > 0 and len(self.mods) > 1:
                    drop_m = (torch.rand(feats[m].shape[0], device=feats[m].device) < self.p_mod)
                    feats[m] = feats[m] * (~drop_m).float().unsqueeze(-1)
                g_exo[m] = gm
                feats[m] = feats[m] * gm.unsqueeze(-1)

        # 门 1：可靠性门（原样）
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

        # 门 2：一致性门（原样）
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
            pm = torch.stack([torch.softmax(logits_m[m], -1) for m in keys], 0)
            ent = -(pm.mean(0) * torch.log(pm.mean(0) + 1e-8)).sum(-1, keepdim=True)
            cons_vec = torch.cat([torch.stack(cos_list, -1), torch.stack(js_list, -1), ent], -1)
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
        out["g"] = torch.stack([g_exo[m] for m in self.mods], -1) if g_exo else None
        return out


class AnnoGateNet(nn.Module):
    """AnnoGate-Emo 主结构：单分支软掩码 + 外生监督门 + 可配头。
    plain=True 时为 L3 简单基线骨架（无门，仅 clf+val）。"""

    def __init__(self, d_audio, d_text, d_vis, mods=("a", "t", "v"),
                 d=128, dt=128, dv=128, dropout=0.3, n_cls=3,
                 use_gate=True, gate_h_only=False, p_mod=0.15,
                 use_ord=True, use_conf=True, use_mod_heads=True, use_mval=True,
                 use_bigru=False):
        super().__init__()
        self.mods = tuple(mods)
        assert set(self.mods) <= set(MODS_CANON) and self.mods, "mods 必须是 a/t/v 的非空子集"
        self.use_gate = use_gate
        self.gate_h_only = gate_h_only
        self.p_mod = p_mod if use_gate else 0.0
        self.use_ord, self.use_conf = use_ord, use_conf
        self.use_mod_heads, self.use_mval = use_mod_heads, use_mval
        self.use_bigru = use_bigru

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
        self.dims = dims
        if use_gate:
            gin = {m: dims[m] + (0 if gate_h_only else 2) for m in self.mods}
            self.gate_mlp = nn.ModuleDict({
                m: nn.Sequential(nn.Linear(gin[m], 64), nn.GELU(), nn.Linear(64, 1))
                for m in self.mods})

        d_sum = sum(dims[m] for m in self.mods)
        self.fuse = nn.Sequential(nn.Linear(d_sum, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 256))
        self.clf = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, n_cls))
        self.val = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))
        if use_ord:
            self.ord = nn.Linear(256, 5)
        if use_conf:
            self.conf = nn.Linear(256, 4)
        if use_mod_heads:
            self.mod_head = nn.ModuleDict({m: nn.Linear(dims[m], n_cls) for m in self.mods})
        if use_mval:
            self.mod_val = nn.ModuleDict({
                m: nn.Sequential(nn.Linear(dims[m], 64), nn.GELU(), nn.Linear(64, 1))
                for m in self.mods})

    def _attn_pool(self, z, mask):
        B, T, d = z.shape
        q = self.q_audio.expand(B, -1, -1)
        scores = (z * q).sum(-1) / (d ** 0.5)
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
                H, _ = self.gru(vr)                                   # (B,232,256)
                scores = self.att_w(self.att_W(H)).squeeze(-1)         # (B,232)
                tmask = (torch.arange(vr.shape[1], device=vr.device)[None]
                         < torch.clamp(vl, min=1)[:, None]).float()
                scores = scores.masked_fill(tmask < 0.5, -1e4)
                att = torch.softmax(scores, -1)
                pooled = (H * att.unsqueeze(-1)).sum(1)                # (B,256)
                feats["v"] = self.drop(self.vis_comb(torch.cat([pooled, vs], -1)))
            else:
                feats["v"] = self.drop(self.vis_proj(vs))
        return feats

    def forward(self, audio, mask, tx, vs, vr, vl, train=False, kap=None, dlt=None, mode_a=False):
        """kap/dlt: (B,3) 真值（teacher forcing）。mode_a=True 时门输入改用自产 κ̂。"""
        feats = self._encode(audio, mask, tx, vs, vr, vl)

        # ---- 模态价量回归（无门特征上；推理模式 A 的 κ̂ 来源）----
        vhat_m, vhat0 = None, None
        if self.use_mval:
            vhat_m = torch.stack([self.mod_val[m](feats[m]).squeeze(-1) for m in self.mods], -1)  # (B,3)
            z0 = self.fuse(torch.cat([feats[m] for m in self.mods], -1))
            vhat0 = self.val(z0).squeeze(-1)

        # ---- 通道可信度门 ----
        g, khat = None, None
        if self.use_gate:
            kap_in, dlt_in = kap, dlt
            if mode_a:
                assert self.use_mval, "mode A 需要模态价量回归头"
                dv = (vhat_m - vhat0[:, None]).abs().clamp(0, 2)
                dlt_in = dv
                kap_in = 1 - dv / 2
                khat = kap_in
            gs = []
            for m in self.mods:
                ki = MODS_INDEX[m]
                if self.gate_h_only:
                    inp = feats[m]
                else:
                    inp = torch.cat([feats[m], kap_in[:, ki:ki + 1], dlt_in[:, ki:ki + 1]], -1)
                gs.append(torch.sigmoid(self.gate_mlp[m](inp)).squeeze(-1))
            g = torch.stack(gs, -1)                                    # (B, len(mods))，与 mods 同序

        # ---- 软掩码 + 模态 dropout（drop 施加在 h̃ 上，不污染 g 的监督信号）----
        ftil = {}
        for i, m in enumerate(self.mods):
            h = feats[m]
            if g is not None:
                h = h * g[:, i:i + 1]
            if train and self.p_mod > 0 and len(self.mods) > 1:
                drop_m = (torch.rand(h.shape[0], device=h.device) < self.p_mod)
                h = h * (~drop_m).float().unsqueeze(-1)
            ftil[m] = h

        z = self.fuse(torch.cat([ftil[m] for m in self.mods], -1))
        out = {"logits": self.clf(z), "val": self.val(z).squeeze(-1)}
        if self.use_ord:
            out["ord"] = self.ord(z)
        if self.use_conf:
            out["conf"] = self.conf(z)
        if self.use_mod_heads:
            out["mod_logits"] = {m: self.mod_head[m](ftil[m]) for m in self.mods}
        out["g"] = g
        out["khat"] = khat
        out["vhat_m"], out["vhat0"] = vhat_m, vhat0
        return out


# ============================ 指标 ============================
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


def _prf(pred, y, c):
    tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum()); fn = int(((pred != c) & (y == c)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def cost_decide(probs, C):
    """probs (N,3) → 最小期望代价预测。exp_cost[n,j] = Σ_i C[i,j] p[n,i] = (probs @ C)[n,j]"""
    return (probs @ C).argmin(1)


def cost_report(probs, Y, C):
    pred = cost_decide(probs, C)
    prf = [_prf(pred, Y, c) for c in range(3)]
    cm = [[int(((pred == j) & (Y == i)).sum()) for j in range(3)] for i in range(3)]
    return {"acc": round(float((pred == Y).mean()), 4),
            "macro_f1": round(float(np.mean([x[2] for x in prf])), 4),
            "per_class_recall": [x[1] for x in prf],
            "per_class_precision": [x[0] for x in prf],
            "confusion": cm}


# ---- θn 部署口径（D1 补实验 2026-12-12，审稿 Major Revision）----
# 协议与 train_badh.py 完全一致：θn 只在验证集上选，测试集一次报告。
# 消除口径混用指控：A0/软标签基线与 BADH 同样具备 argmax 与 θn 两种部署口径。
THN_GRID = np.round(np.arange(0.30, 0.7001, 0.02), 2)   # θn 扫描网格（badh §2.5 同款）
NEG_RECALL_CONST = 0.80                                  # 验证集消极召回约束
FIXED_MID_TARGETS = [0.50, 0.55, 0.575]                  # 固定工作点（val 中性召回目标）


def decide_single_thn(P, th_n):
    """单头三分类的 θn 双阈值决策（与 train_badh.decide_single 同规则）：
    P[:,1] ≥ θn → 中性；否则比较两极概率。"""
    neu = P[:, 1] >= th_n
    rest = np.where(P[:, 2] >= P[:, 0], 2, 0)
    return np.where(neu, 1, rest)


def thn_metrics(pred, Y):
    prf = [_prf(pred, Y, c) for c in range(3)]
    return {"acc": round(float((pred == Y).mean()), 4),
            "macro_f1": round(float(np.mean([x[2] for x in prf])), 4),
            "per_class_recall": [x[1] for x in prf],
            "per_class_precision": [x[0] for x in prf],
            "per_class_f1": [x[2] for x in prf],
            "confusion": [[int(((pred == j) & (Y == i)).sum()) for j in range(3)] for i in range(3)],
            "pred_neu_count": int((pred == 1).sum()),
            "pred_neu_ratio": round(float((pred == 1).mean()), 4)}


def thn_report_single(P_val, P_test, Yv, Yt):
    """θn 只在验证集上选、测试集一次报告（train_badh.thn_select_and_report 同协议）。
    返回 constrained（max val macro-F1 s.t. val neg_recall ≥ 0.80）/ fixed 工作点 /
    val_curve / pareto_test。"""
    val_curve = []
    for th in THN_GRID:
        val_curve.append({"th_n": round(float(th), 2),
                          "val": thn_metrics(decide_single_thn(P_val, th), Yv)})
    feasible = [c for c in val_curve if c["val"]["per_class_recall"][0] >= NEG_RECALL_CONST]
    if feasible:
        pick = max(feasible, key=lambda c: c["val"]["macro_f1"])
    else:
        pick = max(val_curve, key=lambda c: (c["val"]["per_class_recall"][0], c["val"]["macro_f1"]))
    constrained = {"th_n": pick["th_n"], "feasible": bool(feasible), "val": pick["val"],
                   "test": thn_metrics(decide_single_thn(P_test, pick["th_n"]), Yt)}
    fixed = []
    for tgt in FIXED_MID_TARGETS:
        pk = min(val_curve, key=lambda c: abs(c["val"]["per_class_recall"][1] - tgt))
        fixed.append({"target_mid_recall": tgt, "th_n": pk["th_n"],
                      "val_mid_recall": pk["val"]["per_class_recall"][1],
                      "test": thn_metrics(decide_single_thn(P_test, pk["th_n"]), Yt)})
    pareto_test = [{"th_n": c["th_n"],
                    "test": thn_metrics(decide_single_thn(P_test, c["th_n"]), Yt)}
                   for c in val_curve]
    return {"constrained": constrained, "fixed": fixed,
            "val_curve": val_curve, "pareto_test": pareto_test}


def full_metrics(probs, Y, YV, Vpred, g=None, kap=None, maxd=None, ctype=None):
    """§4.3 指标全集（代价敏感单独算）"""
    pred = probs.argmax(1)
    prf = [_prf(pred, Y, c) for c in range(3)]
    r = {"acc": round(float((pred == Y).mean()), 4),
         "macro_f1": round(float(np.mean([x[2] for x in prf])), 4),
         "per_class_recall": [x[1] for x in prf],
         "per_class_precision": [x[0] for x in prf],
         "per_class_f1": [x[2] for x in prf],
         "confusion": [[int(((pred == j) & (Y == i)).sum()) for j in range(3)] for i in range(3)]}
    try:
        r["neutral_auroc"] = round(float(roc_auc_score(Y == 1, probs[:, 1])), 4)
        r["neutral_auprc"] = round(float(average_precision_score(Y == 1, probs[:, 1])), 4)
    except Exception:
        r["neutral_auroc"] = None
        r["neutral_auprc"] = None
    if Vpred is not None:
        vp = np.clip(Vpred, -1, 1); tv = np.clip(YV, -1, 1)
        r["mae"] = round(float(np.mean(np.abs(vp - tv))), 4)
        r["acc3"] = round(float((E.to_bin(vp, E.MS3) == E.to_bin(tv, E.MS3)).mean()), 4)
        r["acc5"] = round(float((E.to_bin(vp, E.MS5) == E.to_bin(tv, E.MS5)).mean()), 4)
        r["corr"] = round(float(np.corrcoef(vp, tv)[0, 1]), 4) if len(set(vp.tolist())) > 1 else None
        # MMSA/AV-MC 官方口径补齐(2026-12-05): Mult_acc_2 / F1(weighted, MS2 bins) / Acc2_weak(|v|<=0.4)
        pb2 = E.to_bin(vp, E.MS2); tb2 = E.to_bin(tv, E.MS2)
        r["acc2"] = round(float((pb2 == tb2).mean()), 4)
        try:
            r["f1_bin"] = round(float(f1_score(tb2, pb2, average="weighted")), 4)
        except Exception:
            r["f1_bin"] = None
        msk = np.abs(tv) <= 0.4
        if int(msk.sum()) > 0:
            r["acc2_weak"] = round(float((pb2[msk] == tb2[msk]).mean()), 4)
    if maxd is not None:
        conf = {}
        for nm, msk in (("benign", (maxd > 0) & (maxd <= 0.6)), ("severe", maxd > 0.6)):
            if msk.sum() > 0:
                sub = {"n": int(msk.sum()), "acc": round(float((pred[msk] == Y[msk]).mean()), 4)}
                nmid = int((Y[msk] == 1).sum())
                sub["mid_n"] = nmid
                if nmid:
                    sub["mid_recall"] = round(float((pred[msk][Y[msk] == 1] == 1).mean()), 4)
                conf[nm] = sub
        for c in range(4):
            msk = ctype == c
            if msk.sum() > 0:
                conf[f"ctype{c}"] = {"n": int(msk.sum()), "acc": round(float((pred[msk] == Y[msk]).mean()), 4)}
        r["conflict"] = conf
    if g is not None and kap is not None:
        gd = {}
        try:
            gd["g_mean_by_class"] = {c: [round(float(g[Y == c][:, i].mean()), 4) for i in range(3)]
                                     for c in (0, 1, 2)}
        except Exception:
            gd["g_mean_by_class"] = None
        gd["corr_g_kappa"] = [round(float(np.corrcoef(g[:, i], kap[:, i])[0, 1]), 4)
                              if g[:, i].std() > 1e-6 else None for i in range(3)]
        ent = -(probs * np.log(probs + 1e-9)).sum(1)
        gd["corr_g_entropy"] = [round(float(np.corrcoef(g[:, i], ent)[0, 1]), 4)
                                if g[:, i].std() > 1e-6 else None for i in range(3)]
        r["gate"] = gd
    return r


def fit_bias(valid_logits, valid_y, iters=200, lr=0.05):
    """legacy calib：valid 拟合两个 logit 偏置（仅用于与旧表对照）"""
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


# ============================ 训练 ============================
def eval_logits(model, sp, args, device, layers, mode_a=False):
    """跑一遍 split，返回 logits/probs/val/g 等预测量"""
    model.eval()
    n = sp.n
    need_a = "a" in args.mods
    L, V, G, K, VH, KH, Y, YV, KAP, DLT, MAXD, CT, SPR = [], [], [], [], [], [], [], [], [], [], [], [], []
    need_raw = bool(args.bigru)
    with torch.no_grad():
        for s in range(0, n, 64):
            idx = list(range(s, min(n, s + 64)))
            b = collate(idx, sp, layers, args.maxt, False, None, need_a, need_raw)
            a = b["a"].to(device) if b["a"] is not None else None
            msk = b["m"].to(device) if b["m"] is not None else None
            out = model(a, msk, b["tx"].to(device), b["vs"].to(device),
                        b["vr"].to(device) if need_raw else None, b["vl"].to(device),
                        train=False, kap=b["kap"].to(device), dlt=b["dlt"].to(device), mode_a=mode_a)
            L.append(out["logits"].cpu().numpy())
            V.append(out["val"].cpu().numpy())
            Y.append(b["y"].numpy()); YV.append(b["yv"].numpy())
            KAP.append(b["kap"].numpy()); DLT.append(b["dlt"].numpy())
            MAXD.append(b["maxd"].numpy()); CT.append(b["ctype"].numpy()); SPR.append(b["spread"].numpy())
            if out.get("g") is not None:
                G.append(out["g"].cpu().numpy())
            if out.get("vhat_m") is not None:
                VH.append(out["vhat_m"].cpu().numpy())
            if out.get("khat") is not None:
                KH.append(out["khat"].cpu().numpy())
    return dict(logits=np.concatenate(L), val=np.concatenate(V), y=np.concatenate(Y),
                yv=np.concatenate(YV), kappa=np.concatenate(KAP), delta=np.concatenate(DLT),
                maxd=np.concatenate(MAXD), ctype=np.concatenate(CT), spread=np.concatenate(SPR),
                g=np.concatenate(G) if G else None, vhat_m=np.concatenate(VH) if VH else None,
                khat=np.concatenate(KH) if KH else None)


def softmax_np(L):
    p = np.exp(L - L.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def build_model(args, tr):
    d_audio = sum(D_HEMO for _ in args.layers.split(","))
    mods = tuple(args.mods)
    if args.arch == "gf":
        model = GateFuseExo(d_audio=d_audio, d_text=tr.text_dim, d_vis=tr.vis.shape[1],
                            mods=mods, gate=args.gate, d=args.d, dt=args.dt, dv=args.dv,
                            dropout=args.dropout, p_mod=args.p_mod, exo_gate=bool(args.exo_gate))
    else:
        model = AnnoGateNet(
            d_audio=d_audio, d_text=tr.text_dim, d_vis=tr.vis.shape[1], mods=mods,
            d=args.d, dt=args.dt, dv=args.dv, dropout=args.dropout,
            use_gate=not bool(args.plain), gate_h_only=bool(args.gate_h_only), p_mod=args.p_mod,
            use_ord=bool(args.lam_ord > 0 and not args.plain),
            use_conf=bool(args.lam_conf > 0 and not args.plain),
            use_mod_heads=bool(args.lam_mod > 0 and not args.plain),
            use_mval=bool(args.lam_mval > 0 and not args.plain),
            use_bigru=bool(args.bigru))
    return model


def ord_target_np(yv, y, spread, lo, hi, use_spread):
    b = E.to_bin(np.clip(yv, -1, 1), E.MS5).astype(int)
    if use_spread:
        b = b.copy()
        mid = y == 1
        b[mid] = np.digitize(spread[mid], [lo, hi])
    t = np.zeros((len(b), 5), np.float32)
    t[np.arange(len(b)), b] = 1.0
    return t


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

    # 中性 spread 三档阈值（只用训练集，防泄漏）
    mid_mask = tr.label == 1
    q33, q67 = (float(x) for x in np.quantile(tr.spread[mid_mask], [1 / 3, 2 / 3]))
    # spread 分档仅对 arch=ag 且 ord_spread 开启时生效（A0/A1/A2 保持原 bin5(v) 目标）
    use_spread_ord = bool(args.ord_spread) and args.arch == "ag"

    model = build_model(args, tr).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * max(1, tr.n // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.2)

    cnt = np.bincount(tr.label, minlength=3).astype(np.float32)
    w_ce = torch.tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), dtype=torch.float32, device=device)
    w_cw = torch.tensor(cnt.sum() / np.maximum(cnt, 1), dtype=torch.float32, device=device)
    w_neu = None
    if args.plain and args.neutral_w:
        w_neu = torch.tensor([1.0, float(args.neutral_w), 1.0], device=device)

    # 连续 valence 软标签（τ>0 时启用；q_k ∝ exp(-(v-c_k)^2 / 2τ^2)，c_k=各硬类 valence 均值）
    soft_q = None
    soft_centers = None
    if args.plain and args.soft_tau > 0:
        soft_centers = np.array([float(tr.valence[tr.label == k].mean()) for k in range(3)],
                                dtype=np.float32)
        d2 = (tr.valence[:, None].astype(np.float32) - soft_centers[None, :]) ** 2
        q = np.exp(-d2 / (2.0 * args.soft_tau ** 2))
        q = q / q.sum(1, keepdims=True)
        soft_q = torch.from_numpy(q).to(device)

    def batch_forward(b, train):
        a = b["a"].to(device) if b["a"] is not None else None
        msk = b["m"].to(device) if b["m"] is not None else None
        return model(a, msk, b["tx"].to(device), b["vs"].to(device),
                     b["vr"].to(device) if need_raw else None, b["vl"].to(device),
                     train=train, kap=b["kap"].to(device), dlt=b["dlt"].to(device))

    best = {"acc": (-1, None), "f1": (-1, None)}
    hist = []
    for ep in range(args.epochs):
        model.train()
        idxs = list(range(tr.n)); rng.shuffle(idxs)
        for s in range(0, tr.n, args.batch):
            bidx = idxs[s:s + args.batch]
            if len(bidx) < 2:
                continue
            b = collate(bidx, tr, layers, args.maxt, True, rng, need_a, need_raw)
            y = b["y"].to(device); yv = b["yv"].to(device)
            out = batch_forward(b, True)
            loss = 0.0
            if args.plain:
                if soft_q is not None:
                    logp = F.log_softmax(out["logits"], -1)
                    q = soft_q[torch.as_tensor(bidx, device=device)]
                    lsm = -(q * logp).sum(-1)
                    if w_neu is not None:
                        lsm = lsm * w_neu[y]
                    loss = loss + lsm.mean()
                elif args.focal:
                    logp = F.log_softmax(out["logits"], -1)
                    p_y = logp.gather(1, y[:, None]).squeeze(1)
                    fl = ((1 - p_y.exp()) ** args.focal) * p_y
                    if w_neu is not None:
                        fl = fl * w_neu[y]
                    loss = loss - fl.mean()
                else:
                    loss = loss + F.cross_entropy(out["logits"], y, weight=w_neu)
            else:
                for lname in args.losses.split(","):
                    w = w_ce if lname == "ce" else w_cw
                    loss = loss + F.cross_entropy(out["logits"], y, weight=w)
            # 外生门监督（目标取各 present 模态对应的 κ 列）
            if out.get("g") is not None and args.lam_g > 0:
                kap_t = torch.stack([b["kap"][:, MODS_INDEX[m]] for m in args.mods], -1).to(device)
                loss = loss + args.lam_g * F.binary_cross_entropy(out["g"], kap_t)
            # 序数头（分段目标）
            if args.lam_ord > 0 and not args.plain and "ord" in out:
                ot = ord_target_np(b["yv"].numpy(), b["y"].numpy(), b["spread"].numpy(),
                                   q33, q67, use_spread_ord)
                loss = loss + args.lam_ord * F.binary_cross_entropy_with_logits(
                    out["ord"], torch.tensor(ot, device=device))
            # 模态独立分类头
            if args.lam_mod > 0 and not args.plain and "mod_logits" in out:
                for lg in out["mod_logits"].values():
                    loss = loss + args.lam_mod * F.cross_entropy(lg, y)
            # 冲突类型头
            if args.lam_conf > 0 and not args.plain and "conf" in out:
                loss = loss + args.lam_conf * F.cross_entropy(out["conf"], b["ctype"].to(device))
            # 价量回归（融合头）
            loss = loss + args.lam_val * F.smooth_l1_loss(out["val"], yv)
            # 模态价量回归（模式 A 的 κ̂ 来源）+ 无门融合价量头（目标取 present 模态列）
            if args.lam_mval > 0 and not args.plain and out.get("vhat_m") is not None:
                ravt_t = torch.stack([b["ravt"][:, MODS_INDEX[m]] for m in args.mods], -1).to(device)
                loss = loss + args.lam_mval * F.smooth_l1_loss(out["vhat_m"], ravt_t)
                loss = loss + args.lam_mval * F.smooth_l1_loss(out["vhat0"], yv)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < steps - 1:
                sched.step()
        # valid 评估（TF 口径）
        vm = eval_logits(model, va, args, device, layers)
        vacc, vf1 = acc_f1(vm["logits"], vm["y"])
        hist.append({"ep": ep, "v_acc": round(vacc, 4), "v_f1": round(vf1, 4)})
        if vacc > best["acc"][0]:
            best["acc"] = (vacc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if vf1 > best["f1"][0]:
            best["f1"] = (vf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    # ================= 测试（accsel 主口径，best-acc 权重）=================
    model.load_state_dict(best["acc"][1]); model.to(device)
    tm = eval_logits(model, te, args, device, layers)                    # TF
    probs = softmax_np(tm["logits"])
    r_acc = full_metrics(probs, tm["y"], tm["yv"], tm["val"], tm["g"], tm["kappa"], tm["maxd"], tm["ctype"])
    r_acc["epoch"] = int(np.argmax([h["v_acc"] for h in hist]))
    r_acc["valid_acc"] = best["acc"][0]

    # 代价敏感决策（base + ρ 扫描，§2.7/分析五）
    cost = {"base": cost_report(probs, tm["y"], COST_BASE)}
    rho_mid, rho_acc, rho_mp = [], [], []
    for rho in RHO_GRID:
        C2 = COST_BASE.copy(); C2[0, 2] = 2.0 * float(rho)
        cr = cost_report(probs, tm["y"], C2)
        rho_mid.append(cr["per_class_recall"][1]); rho_acc.append(cr["acc"])
        rho_mp.append(cr["per_class_precision"][1])
    cost["rho_grid"] = RHO_GRID.tolist()
    cost["rho_mid_recall"] = rho_mid
    cost["rho_acc"] = rho_acc
    cost["rho_mid_precision"] = rho_mp

    # 模式 A（推理时 κ̂ 自产；需门 + mval 头）
    modeA, probs_a, tma = None, None, None
    if args.arch == "ag" and not args.plain and not args.gate_h_only and args.lam_mval > 0:
        tma = eval_logits(model, te, args, device, layers, mode_a=True)
        probs_a = softmax_np(tma["logits"])
        modeA = full_metrics(probs_a, tma["y"], tma["yv"], tma["val"],
                             tma["g"], tma["kappa"], tma["maxd"], tma["ctype"])
        if tma["khat"] is not None:
            modeA["khat_kappa_corr"] = [round(float(np.corrcoef(tma["khat"][:, i], tm["kappa"][:, i])[0, 1]), 4)
                                        for i in range(3)]

    # legacy calib（仅对照旧表；best-acc 权重下 valid 拟合）
    vm2 = eval_logits(model, va, args, device, layers)
    bs = fit_bias(vm2["logits"], vm2["y"])
    Lc = tm["logits"].copy(); Lc[:, 1] += bs[0]; Lc[:, 2] += bs[1]
    acc_c, f1_c = acc_f1(Lc, tm["y"])
    predc = Lc.argmax(1)
    r_cal = {"acc": round(acc_c, 4), "macro_f1": round(f1_c, 4),
             "per_class_recall": [round(float(((predc == c) & (tm["y"] == c)).sum() / max(1, (tm["y"] == c).sum())), 4)
                                  for c in range(3)], "bias": bs.tolist()}

    # θn 部署口径（accsel，best-acc 权重；D1 2026-12-12）
    probs_val_acc = softmax_np(vm2["logits"])
    r_acc["thn"] = thn_report_single(probs_val_acc, probs, vm2["y"], tm["y"])

    # ---- f1sel（D1 2026-12-12 扩展：全量指标 + θn 部署口径）----
    model.load_state_dict(best["f1"][1]); model.to(device)
    tf1 = eval_logits(model, te, args, device, layers)
    vf1m = eval_logits(model, va, args, device, layers)
    probs_f1 = softmax_np(tf1["logits"])
    r_f1 = full_metrics(probs_f1, tf1["y"], tf1["yv"], tf1["val"],
                        tf1["g"], tf1["kappa"], tf1["maxd"], tf1["ctype"])
    r_f1["epoch"] = int(np.argmax([h["v_f1"] for h in hist]))
    r_f1["valid_f1"] = round(float(best["f1"][0]), 4)
    r_f1["thn"] = thn_report_single(softmax_np(vf1m["logits"]), probs_f1, vf1m["y"], tf1["y"])

    # ---- per-sample dump（供五项分析）----
    os.makedirs(DUMP_DIR, exist_ok=True)
    dump = dict(probs=probs, pred=probs.argmax(1), y=tm["y"], yv=tm["yv"], val=tm["val"],
                kappa=tm["kappa"], delta=tm["delta"], spread=tm["spread"],
                ctype=tm["ctype"], maxd=tm["maxd"],
                probs_val=probs_val_acc, y_val=vm2["y"])
    if tm["g"] is not None:
        dump["g"] = tm["g"]
    if tm.get("vhat_m") is not None:
        dump["vhat_m"] = tm["vhat_m"]
    if probs_a is not None:
        dump["probs_modeA"] = probs_a
        dump["pred_modeA"] = probs_a.argmax(1)
    if tma is not None and tma["khat"] is not None:
        dump["khat"] = tma["khat"]
    np.savez_compressed(f"{DUMP_DIR}/{args.name}_{seed}.npz", **dump)

    return {"seed": seed, "name": args.name, "arch": args.arch, "gate": args.gate,
            "plain": bool(args.plain), "bigru": bool(args.bigru),
            "soft_tau": args.soft_tau, "soft_centers": None if soft_centers is None else soft_centers.tolist(),
            "ord_spread": use_spread_ord, "gate_h_only": bool(args.gate_h_only),
            "exo_gate": bool(args.exo_gate), "tau": args.tau,
            "lam": {"g": args.lam_g, "ord": args.lam_ord, "mod": args.lam_mod,
                    "mval": args.lam_mval, "conf": args.lam_conf, "val": args.lam_val},
            "n_params": n_params,
            "spread_q": [round(q33, 3), round(q67, 3)],
            "argmax_accsel": r_acc, "argmax_f1sel": r_f1, "cost": cost,
            "modeA": modeA, "calib": r_cal, "hist": hist[-5:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="smoke")
    ap.add_argument("--arch", default="ag", choices=["gf", "ag"])
    ap.add_argument("--gate", default="cons", choices=["none", "rel", "cons", "both"])
    ap.add_argument("--exo_gate", type=int, default=0)
    ap.add_argument("--plain", type=int, default=0)
    ap.add_argument("--neutral_w", type=float, default=0)
    ap.add_argument("--focal", type=float, default=0)
    ap.add_argument("--soft_tau", type=float, default=0)
    ap.add_argument("--gate_h_only", type=int, default=0)
    ap.add_argument("--ord_spread", type=int, default=1)
    ap.add_argument("--bigru", type=int, default=1)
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
    ap.add_argument("--lam_g", type=float, default=0.5)
    ap.add_argument("--lam_ord", type=float, default=0.2)
    ap.add_argument("--lam_mod", type=float, default=0.3)
    ap.add_argument("--lam_mval", type=float, default=0.3)
    ap.add_argument("--lam_conf", type=float, default=0.2)
    ap.add_argument("--lam_val", type=float, default=0.5)
    ap.add_argument("--p_mod", type=float, default=0.15)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--losses", default="ce,cw")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    assert set(args.mods) <= set(MODS_CANON) and args.mods, "mods 必须是 a/t/v 的非空子集"
    out_path = f"{OUT}/ag_{args.name}.json"
    res = []
    for sd in [int(x) for x in args.seeds.split(",")]:
        t0 = time.time()
        r = run_one(args, sd)
        r["secs"] = round(time.time() - t0, 1)
        res.append(r)
        ra = r["argmax_accsel"]
        print(f"[{args.name} seed {sd}] accsel acc={ra['acc']:.4f} f1={ra['macro_f1']:.4f} "
              f"mid={ra['per_class_recall'][1]} | cost acc={r['cost']['base']['acc']:.4f} "
              f"mid={r['cost']['base']['per_class_recall'][1]} | {r['secs']}s", flush=True)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    print("done ->", out_path, flush=True)


if __name__ == "__main__":
    main()
