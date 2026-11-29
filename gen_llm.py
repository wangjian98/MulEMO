#!/usr/bin/env python3
"""
gen_llm.py —— 阶段 C：LLM 情绪推理  [U-T 线 · 阶段 C]

思路：用小 LLM（Qwen2.5-1.5B-Instruct）对每条**转写文本**做情绪推理，产出两样东西：
  1. 三类（正/中/负）**软分布** —— 取生成首 token 在「负/中/正」上的 logit 做 softmax
  2. **结构化情绪描述**（强度 / 是否压抑反讽 / 关键线索）→ 再用 bge 编码成特征

关键防泄漏设计：few-shot 示例**从 train 集里检索**（用已算好的 bge 句向量做 kNN 检索），
标签是 train 的真人工标注；valid/test 的标签从头到尾没被 LLM 看到过。

输出：emo_out/llm_{split}.json  {uid: {p_neg,p_neu,p_pos, desc, strength, hidden, cues}}
"""
import os, sys, json, re, argparse, math
import numpy as np
import torch

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
DATA = f"{BASE}/data/u1_dataset.jsonl"

INSTR = """你是中文语音情绪标注助手。任务：判断一句话的情绪倾向。
标签定义：
- 正面：开心、满意、感激、兴奋、真诚的褒义
- 中性：平静、陈述、疑问、或情绪被压抑/反讽/轻描淡写（表面中性但暗含不满也算中性）
- 负面：生气、失望、抱怨、嘲讽、悲伤、明显负面
标注口径（重要）：本数据集里负面约一半、正面约四成、中性不到一成。
不要因为句子看起来"淡淡的"就判中性；反过来，疑问句、反问句、抽象抱怨往往在标注里是负面。
输出四行，第一行必须是单个字（正/中/负），不要有多余解释。
标签:
强度:0到10的整数
压抑或反讽:是/否
线索:不超过15个字
"""


def build_prompt(tok, query, examples):
    lines = [INSTR, "历史人工标注样例："]
    for t, lab in examples:
        lines.append(f"- {t} → {lab}")
    lines.append(f"\n待标注句子：{query}")
    user = "\n".join(lines)
    msgs = [{"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text + "标签:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--emb", default="bgeb")
    ap.add_argument("--src", default="", help="文本来源：空=数据集 text；asr=ASR 解码")
    ap.add_argument("--k", type=int, default=4, help="检索邻居数")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--maxnew", type=int, default=40)
    ap.add_argument("--out", default="llm")
    ap.add_argument("--exclude_self", type=int, default=1,
                    help="排除自身检索（train 必须开，否则 few-shot 泄漏）")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HOME", f"{BASE}/models/hf")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    from transformers import AutoTokenizer, AutoModelForCausalLM

    mpath = args.model
    if not mpath:
        import glob
        cands = glob.glob(f"{BASE}/models/ms/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/*")
        if not cands:
            print("找不到本地 Qwen 权重", flush=True)
            return
        mpath = cands[0]
    print(f"model path: {mpath}", flush=True)

    rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    meta = {r["uid"]: r for r in rows}
    bysplit = {}
    for r in rows:
        bysplit.setdefault(r["split"], []).append(r)

    asr = {}
    if args.src:
        for sp in bysplit:
            asr[sp] = json.load(open(f"{OUT}/{args.src}_{sp}.json"))

    def text_of(r):
        if args.src:
            return (asr[r["split"]].get(r["uid"]) or "").strip()
        return (r.get("text") or "").strip()

    # ---- 检索池：train 集（bge 句向量 + 人工标签）----
    E_tr = np.load(f"{OUT}/{args.emb}_train.npy")
    tr_rows = bysplit["train"]
    tr_texts = [text_of(r) for r in tr_rows]
    tr_lab = ["负面" if r["label"] == 0 else ("中性" if r["label"] == 1 else "正面") for r in tr_rows]

    tok = AutoTokenizer.from_pretrained(mpath)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.float16).cuda().eval()

    # 三个标签的首 token id
    lab_ids = {}
    for c in ["负", "中", "正"]:
        ids = tok.encode(c, add_special_tokens=False)
        lab_ids[c] = ids[0]
        assert len(ids) == 1, (c, ids)
    print(f"label token ids: {lab_ids}", flush=True)

    for sp in ("train", "valid", "test"):
        rs = bysplit[sp]
        E = np.load(f"{OUT}/{args.emb}_{sp}.npy")
        # kNN 检索：query 与 train 句向量余弦
        sim = E @ E_tr.T
        prompts = []
        for i, r in enumerate(rs):
            if args.exclude_self:
                sim[i].__setitem__(i, -2.0)   # 避免 train 集检索到自身造成泄漏
            order = np.argsort(-sim[i])[:args.k]
            ex = [(tr_texts[j], tr_lab[j]) for j in order]
            prompts.append(build_prompt(tok, text_of(r), ex))
        res = {}
        t0 = __import__("time").time()
        for bi in range(0, len(prompts), args.batch):
            b = prompts[bi:bi + args.batch]
            enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=args.maxnew, do_sample=False,
                                     output_scores=True, return_dict_in_generate=True,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            first = out.scores[0].float()                       # (B, V)
            sel = torch.stack([first[:, lab_ids["负"]], first[:, lab_ids["中"]], first[:, lab_ids["正"]]], -1)
            p = torch.softmax(sel, -1).cpu().numpy()            # (B, 3) 负/中/正
            gen = tok.batch_decode(out.sequences[:, enc["input_ids"].shape[1]:],
                                   skip_special_tokens=True)
            for j, g in enumerate(gen):
                u = rs[bi + j]["uid"]
                d = {"p_neg": float(p[j, 0]), "p_neu": float(p[j, 1]), "p_pos": float(p[j, 2]),
                     "raw": g.strip()}
                m = re.search(r"强度[:：]?\s*(\d+)", g)
                d["strength"] = int(m.group(1)) / 10.0 if m else None
                m = re.search(r"(?:压抑或反讽|压抑|反讽)[:：]?\s*(\S)", g)
                d["hidden"] = 1.0 if (m and m.group(1) in ("是", "有", "true", "True")) else 0.0
                m = re.search(r"线索[:：]\s*(.+)", g)
                d["cues"] = m.group(1).strip() if m else ""
                res[u] = d
            if (bi // args.batch) % 10 == 0:
                el = __import__("time").time() - t0
                done = bi + len(b)
                print(f"[{sp}] {done}/{len(prompts)} {el:.0f}s eta={(len(prompts)-done)/max(done/el,1e-9):.0f}s",
                      flush=True)
        json.dump(res, open(f"{OUT}/{args.out}_{sp}.json", "w"), ensure_ascii=False, indent=1)
        print(f"saved {sp}: {len(res)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
