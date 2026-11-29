#!/usr/bin/env python3
"""
dump_llm_feat.py —— 把 LLM 情绪推理输出转成可用的特征

输出：
  llm_num_{split}.npy  (n, 5)  = [p_neg, p_neu, p_pos, strength, hidden]
  llm_txt_{split}.npy  (n, 768) = 线索文本的 bge-base 句向量
"""
import os, json, argparse
import numpy as np
import torch

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
DATA = f"{BASE}/data/u1_dataset.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="llm", help="llm_{split}.json 前缀")
    ap.add_argument("--emb", default="BAAI/bge-base-zh-v1.5")
    ap.add_argument("--tag", default="llm")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HOME", f"{BASE}/models/hf")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from transformers import AutoTokenizer, AutoModel

    tok = AutoTokenizer.from_pretrained(args.emb)
    mdl = AutoModel.from_pretrained(args.emb).cuda().eval().half()
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    bysplit = {}
    for r in rows:
        bysplit.setdefault(r["split"], []).append(r)

    for sp, rs in bysplit.items():
        d = json.load(open(f"{OUT}/{args.src}_{sp}.json"))
        num = np.array([[d[r["uid"]]["p_neg"], d[r["uid"]]["p_neu"], d[r["uid"]]["p_pos"],
                         d[r["uid"]]["strength"] if d[r["uid"]]["strength"] is not None else 0.0,
                         d[r["uid"]]["hidden"]] for r in rs], dtype=np.float32)
        cues = [d[r["uid"]].get("cues") or "无明显情绪线索" for r in rs]
        embs = []
        for i in range(0, len(cues), 64):
            enc = tok(cues[i:i + 64], padding=True, truncation=True, max_length=64, return_tensors="pt")
            enc = {k: v.cuda() for k, v in enc.items()}
            with torch.no_grad():
                e = mdl(**enc).last_hidden_state[:, 0].float().cpu().numpy()
            embs.append(e)
        E = np.concatenate(embs, 0).astype(np.float32)
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
        np.save(f"{OUT}/{args.tag}_num_{sp}.npy", num)
        np.save(f"{OUT}/{args.tag}_txt_{sp}.npy", E)
        json.dump([r["uid"] for r in rs], open(f"{OUT}/{args.tag}_num_{sp}_uid.json", "w"))
        json.dump([r["uid"] for r in rs], open(f"{OUT}/{args.tag}_txt_{sp}_uid.json", "w"))
        print(f"{sp}: num={num.shape} txt={E.shape}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
