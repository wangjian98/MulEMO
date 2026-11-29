#!/usr/bin/env python3
"""
dump_text.py —— 外部语义（文本）特征抽取  [U-T 线 · 阶段 A]

背景：CH-SIMS 数据集自带 `text` 字段（人工标注的转写文本）。
用它 = oracle ASR（转写零错误），代表「外接骨干之外的语义」能带来的**增益上限**。
阶段 B 会用 SenseVoice 真实 ASR 转写重跑，量化 ASR 误差的影响。

输出：emo_out/{tag}_{split}.npy  (n, d) float32 + {tag}_{split}_uid.json（uid 对齐）
"""
import os, sys, json, argparse
import numpy as np
import torch

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
DATA = f"{BASE}/data/u1_dataset.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF 模型名或本地路径")
    ap.add_argument("--tag", required=True, help="输出标签，如 bges / bgeb / erl")
    ap.add_argument("--src", default="", help="文本来源：空=数据集自带 text；asr=ASR 解码 json (emo_out/asr_{split}.json)")
    ap.add_argument("--pool", default="cls", choices=["cls", "mean"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--maxlen", type=int, default=64)
    ap.add_argument("--data", default="", help="自定义 jsonl（默认 data/u1_dataset.jsonl）")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HOME", f"{BASE}/models/hf")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from transformers import AutoTokenizer, AutoModel

    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModel.from_pretrained(args.model).cuda().eval()
    if hasattr(mdl, "half"):
        mdl = mdl.half()

    rows = [json.loads(l) for l in open(args.data or DATA, encoding="utf-8")]
    bysplit = {}
    for r in rows:
        bysplit.setdefault(r["split"], []).append(r)
    asr = {}
    if args.src:
        for sp in bysplit:
            asr[sp] = json.load(open(f"{OUT}/{args.src}_{sp}.json"))
        print(f"使用 ASR 文本来源: {args.src}", flush=True)

    for sp, rs in bysplit.items():
        if args.src:
            texts = [(asr[sp].get(r["uid"]) or "").strip() or "空" for r in rs]
        else:
            texts = [(r.get("text") or "").strip() or "空" for r in rs]
        embs = []
        for i in range(0, len(texts), args.batch):
            b = texts[i:i + args.batch]
            enc = tok(b, padding=True, truncation=True, max_length=args.maxlen, return_tensors="pt")
            enc = {k: v.cuda() for k, v in enc.items()}
            with torch.no_grad():
                out = mdl(**enc).last_hidden_state
            if args.pool == "cls":
                e = out[:, 0]
            else:
                m = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
                e = (out * m).sum(1) / m.sum(1).clamp(min=1)
            embs.append(e.float().cpu().numpy())
        E = np.concatenate(embs, 0).astype(np.float32)
        # L2 归一化（句向量标准做法；下游有 LayerNorm 兜底）
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
        np.save(f"{OUT}/{args.tag}_{sp}.npy", E)
        json.dump([r["uid"] for r in rs], open(f"{OUT}/{args.tag}_{sp}_uid.json", "w"))
        print(f"saved {args.tag} {sp}: {E.shape}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
