#!/usr/bin/env python3
"""
dump_textfeat.py —— 中间类专项：文本侧轻量特征

假设：CH-SIMS 的「中性/临界」类，难点在于**语义与语调的矛盾**
（表面中性但暗含不满 / 反讽 / 压抑），而不是"这句话没情绪"。
如果这个假设成立，那么「否定词 / 程度词 / 转折词 / 长度 / 标点」这类
**显式的语义-语气标记**应该能提升中间类召回。

输出：{tag}_num_{split}.npy（n, F）float32，特征维度见 FEATS
"""
import os, json, re, argparse
import numpy as np

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
DATA = f"{BASE}/data/u1_dataset.jsonl"

# 词表（中文口语，校园/日常对话场景）
NEG_WORDS = ["不", "没", "别", "无", "非", "未", "莫", "甭", "毫不", "并不", "从来", "从不",
             "没有", "不是", "不能", "不会", "不用", "不必", "不用了"]
DEG_WORDS = ["很", "太", "非常", "特别", "超级", "极其", "十分", "挺", "好", "真", "真的",
             "有点", "有些", "稍微", "略", "最", "更", "太不", "极了"]
TURN_WORDS = ["但是", "但", "不过", "然而", "其实", "倒是", "可是", "只是", "就是", "反而",
              "居然", "竟然", "原来", "算了", "唉", "哎"]
HEDGE_WORDS = ["也许", "可能", "大概", "好像", "似乎", "差不多", "应该", "估计", "差不多吧"]
INTENSIFY = ["完全", "根本", "彻底", "一直", "总是", "从来", "特别特别"]
PUNCT_STRONG = ["！", "!", "？", "?", "……", "…", "。。"]
PUNCT_SOFT = ["，", ",", "。", "、", "；", ";", "：", ":"]


def feats(text):
    t = text or ""
    n = max(len(t), 1)
    f = []
    f.append(len(t) / 20.0)                       # 长度
    f.append(len(t) / 20.0 > 1.0)                 # 长句标记
    for words in (NEG_WORDS, DEG_WORDS, TURN_WORDS, HEDGE_WORDS, INTENSIFY):
        c = sum(t.count(w) for w in words)
        f.append(c)                                # 命中次数
        f.append(c / n * 10.0)                     # 密度
    np_ = sum(t.count(p) for p in PUNCT_STRONG)
    sp_ = sum(t.count(p) for p in PUNCT_SOFT)
    f.append(np_); f.append(sp_)
    f.append(np_ / max(np_ + sp_, 1))              # 强标点占比
    f.append(t.count("？") + t.count("?"))          # 疑问
    f.append(t.count("！") + t.count("!"))          # 感叹
    f.append(1.0 if re.search(r"[不没别](是|会|想|用|要)?[好喜欢开心]", t) else 0.0)  # 否定+正面词（口是心非）
    f.append(1.0 if re.search(r"(其实|不过|但是|然而|反而)", t) else 0.0)              # 转折
    f.append(t.count("我") / n * 10.0)
    f.append(t.count("你") / n * 10.0)
    f.append(t.count("他") / n * 10.0 + t.count("她") / n * 10.0)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="", help="空=数据集 text；asr=ASR 解码")
    ap.add_argument("--tag", default="txfeat")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    bysplit = {}
    for r in rows:
        bysplit.setdefault(r["split"], []).append(r)
    for sp, rs in bysplit.items():
        if args.src:
            d = json.load(open(f"{OUT}/{args.src}_{sp}.json"))
            texts = [d[r["uid"]] for r in rs]
        else:
            texts = [r.get("text") or "" for r in rs]
        X = np.array([feats(t) for t in texts], dtype=np.float32)
        np.save(f"{OUT}/{args.tag}_num_{sp}.npy", X)
        json.dump([r["uid"] for r in rs], open(f"{OUT}/{args.tag}_num_{sp}_uid.json", "w"))
        print(f"{sp}: {X.shape}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
