#!/usr/bin/env python3
"""
pseudo_label.py —— 自训练伪标签生成器（扩数据核心件）

思路：
  1. 用 CH-SIMS 的有标注数据训练两个轻量分类器：
       · 文本模型：bge 句向量(768) → MLP → 3 类
       · 音频模型：SenseVoice L48 帧特征（attn+max 池化）→ MLP → 3 类
  2. 在 valid 上报告各自准确率（作为伪标签可信度的参照）
  3. 对无标注语料（CH-SIMS v2(u)）两路推理 → 概率平均 → 软标签 + 置信度
  4. 只保留两路一致且置信度高的样本（--min_conf）→ 高质量伪标签集

输出：emo_out/{out}_{split}.jsonl  {uid, wav, text, p:[3], label, conf, agree}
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


def load_feats(tag, split):
    v = np.load(f"{OUT}/{tag}_{split}.npy")
    uids = json.load(open(f"{OUT}/{tag}_{split}_uid.json"))
    return v, uids


class MLP(nn.Module):
    def __init__(self, d, h=256, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(),
                                 nn.Dropout(p), nn.Linear(h, 3))

    def forward(self, x):
        return self.net(x)


def train_head(X, y, Xv, yv, epochs=200, lr=1e-3, bs=64, seed=0, dev="cuda:0"):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-6
    X = (X - mu) / sd; Xv = (Xv - mu) / sd
    m = MLP(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    Xt = torch.tensor(X, device=dev); yt = torch.tensor(y, device=dev)
    steps = max(1, len(yt) // bs) * epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.3)
    best = (-1, None)
    for ep in range(epochs):
        m.train()
        idx = torch.randperm(len(yt), device=dev)
        for bi in range(0, len(yt) - bs + 1, bs):
            b = idx[bi:bi + bs]
            loss = F.cross_entropy(m(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
            if sch.last_epoch < steps - 1:
                sch.step()
        m.eval()
        with torch.no_grad():
            p = m(torch.tensor(Xv, device=dev)).argmax(1).cpu().numpy()
        acc = float((p == yv).mean())
        if acc > best[0]:
            best = (acc, {k: v.detach().clone() for k, v in m.state_dict().items()})
    return best[0], best[1], (mu, sd)


def predict(state, mu, sd, X, dev="cuda:0"):
    m = MLP(X.shape[1]).to(dev)
    m.load_state_dict(state); m.eval()
    Xn = (X - mu) / sd
    with torch.no_grad():
        lg = m(torch.tensor(Xn, device=dev))
        return torch.softmax(lg, -1).cpu().numpy()


def audio_pool(frames_tag, split, uid_list):
    """L48 帧特征 → attn+max 池化（简化版：mean+max）"""
    z = np.load(f"{OUT}/{frames_tag}_{split}.npz")
    uid = json.load(open(f"{OUT}/{frames_tag}_{split}_uid.json"))
    off = z["off"]
    h = z["hemo_l48"]
    pos = {u: i for i, u in enumerate(uid)}
    feats = []
    for u in uid_list:
        i = pos[u]
        a, b = off[i], off[i + 1]
        v = h[a:b].astype(np.float32)
        if len(v) == 0:
            feats.append(np.zeros(h.shape[1] * 2, np.float32))
        else:
            feats.append(np.concatenate([v.mean(0), v.max(0)]))
    return np.stack(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="bgeb")
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--extra_frames", default="u")
    ap.add_argument("--corpus", default=f"{OUT}/u_corpus.jsonl")
    ap.add_argument("--min_conf", type=float, default=0.6)
    ap.add_argument("--require_agree", type=int, default=1)
    ap.add_argument("--out", default="u_pseudo")
    args = ap.parse_args()
    dev = "cuda:0"

    meta = {json.loads(l)["uid"]: json.loads(l) for l in open(f"{BASE}/data/u1_dataset.jsonl", encoding="utf-8")}

    # ---------- 训练文本头 ----------
    Xtr, uid_tr = load_feats(args.text, "train")
    Xva, uid_va = load_feats(args.text, "valid")
    ytr = np.array([meta[u]["label"] for u in uid_tr])
    yva = np.array([meta[u]["label"] for u in uid_va])
    acc_t, st_t, norm_t = train_head(Xtr, ytr, Xva, yva, seed=0, dev=dev)
    mu_t, sd_t = norm_t
    print(f"文本头 valid acc = {acc_t:.4f}", flush=True)

    # ---------- 训练音频头 ----------
    Atr = audio_pool(args.frames, "train", uid_tr)
    Ava = audio_pool(args.frames, "valid", uid_va)
    acc_a, st_a, norm_a = train_head(Atr, ytr, Ava, yva, seed=0, dev=dev)
    mu_a, sd_a = norm_a
    print(f"音频头 valid acc = {acc_a:.4f}", flush=True)

    # ---------- 对无标注语料推理 ----------
    rows = [json.loads(l) for l in open(args.corpus, encoding="utf-8")]
    print(f"无标注语料 {len(rows)} 条", flush=True)
    uids = [r["uid"] for r in rows]
    Xt_u, _ = load_feats(args.text + "_u", "train") if os.path.exists(f"{OUT}/{args.text}_u_train.npy") else (None, None)
    if Xt_u is None:
        print("缺少 u 语料的文本特征，先跑 dump_text", flush=True)
        return
    p_text = predict(st_t, mu_t, sd_t, Xt_u, dev)
    A_u = audio_pool(args.extra_frames, "train", uids)
    p_aud = predict(st_a, mu_a, sd_a, A_u, dev)
    p = (p_text + p_aud) / 2
    lab = p.argmax(1)
    conf = p.max(1)
    agree = (p_text.argmax(1) == p_aud.argmax(1))

    kept = 0
    with open(f"{OUT}/{args.out}_train.jsonl", "w", encoding="utf-8") as fo:
        for i, r in enumerate(rows):
            if conf[i] < args.min_conf:
                continue
            if args.require_agree and not agree[i]:
                continue
            rec = dict(r)
            rec["p"] = [float(x) for x in p[i]]
            rec["label"] = int(lab[i])
            rec["conf"] = float(conf[i])
            rec["agree"] = bool(agree[i])
            rec["valence"] = float([-0.6, 0.0, 0.6][lab[i]])
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"伪标签保留 {kept}/{len(rows)} (min_conf={args.min_conf}, agree={args.require_agree})", flush=True)
    print(f"标签分布 {np.bincount(lab[:], minlength=3).tolist()} → 保留集 {np.bincount([json.loads(l)['label'] for l in open(f'{OUT}/{args.out}_train.jsonl')], minlength=3).tolist()}", flush=True)


if __name__ == "__main__":
    main()
