#!/usr/bin/env python3
"""
decode_ppg.py —— 从已落盘的 CTC 后验离线解码 SenseVoice ASR 文本  [U-T 阶段 B]

为什么这么做：frames_*.npz 里已经存了 SenseVoice 末层 CTC 后验的 top-32 id，
它就是模型自己的 ASR 输出 → 无需再跑 4403 次前向，直接贪心解码得到真实转写，
并顺带算出「SenseVoice ASR vs 数据集人工转写」的 CER（= 真实 ASR 错误率）。

输出：emo_out/asr_{split}.json  {uid: text}
"""
import os, sys, json, argparse
import numpy as np

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
DATA = f"{BASE}/data/u1_dataset.jsonl"
MDL = f"{BASE}/models/models/iic--SenseVoiceSmall/snapshots/master"
TOKJSON = f"{MDL}/tokens.json"
SPM = f"{MDL}/chn_jpn_yue_eng_ko_spectok.bpe.model"
BLANK = 0


def levenshtein(a, b):
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--out", default="asr")
    args = ap.parse_args()

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=SPM)
    tokens = json.load(open(TOKJSON))
    print(f"vocab={len(tokens)} spm_ok", flush=True)

    meta = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA, encoding="utf-8")}
    all_stats = []
    for split in ("train", "valid", "test"):
        z = np.load(f"{OUT}/{args.frames}_{split}.npz")
        uid = json.load(open(f"{OUT}/{args.frames}_{split}_uid.json"))
        ids, off = z["ids"], z["off"]
        res = {}
        n_chars = n_err = n_empty = 0
        nc2 = ne2 = 0
        PUNCT = set("，。！？；：、,.!?;:\"'（）()《》【】…—～·「」『』 ")
        for i, u in enumerate(uid):
            seg = ids[off[i]:off[i + 1]]
            if seg.size == 0:
                res[u] = ""
                n_empty += 1
                continue
            best = seg[:, 0].astype(np.int64)          # top-1 = 贪心 CTC 路径
            # unique_consecutive（与 svext.py 一致）后去 blank
            keep = [int(t) for j, t in enumerate(best) if j == 0 or t != best[j - 1]]
            toks = [t for t in keep if t != BLANK]
            pieces = [tokens[t] for t in toks if 0 <= t < len(tokens)]
            txt = sp.decode(pieces) if pieces else ""
            txt = "".join(txt.split()) if any("\u4e00" <= c <= "\u9fff" for c in txt) else txt
            res[u] = txt
            ref = (meta[u].get("text") or "").strip()
            n_chars += len(ref)
            n_err += levenshtein(list(ref), list(txt))
            r2 = "".join(c for c in ref if c not in PUNCT)
            t2 = "".join(c for c in txt if c not in PUNCT)
            nc2 += len(r2); ne2 += levenshtein(list(r2), list(t2))
        json.dump(res, open(f"{OUT}/{args.out}_{split}.json", "w"), ensure_ascii=False)
        cer = n_err / max(n_chars, 1)
        cer2 = ne2 / max(nc2, 1)
        all_stats.append((split, len(uid), cer, n_empty))
        print(f"{split}: n={len(uid)} CER={cer:.4f} CER(去标点)={cer2:.4f} empty={n_empty}", flush=True)
        # 抽样
        for u in uid[:3]:
            print(f"   ref={meta[u]['text']!r}\n   asr={res[u]!r}", flush=True)
    print("SUMMARY " + " | ".join(f"{s}: n={n} CER={c:.4f}" for s, n, c, e in all_stats), flush=True)


if __name__ == "__main__":
    main()
