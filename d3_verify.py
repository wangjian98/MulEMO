# d3_verify.py — 重算论文中引用的全部统计量（D3 级联校验核心）
# 逐项核对论文表 12 / 摘要 / §6.5 / §6.8 / §6.9 的每一个 p 值与增量
import json
import numpy as np
from scipy import stats

OUT = "/home/ubuntu/mulEMO/emo_out"
SEEDS = [42, 123, 777, 2024, 31415, 7, 13, 99, 2025, 888]


def load(fn):
    j = json.load(open(f"{OUT}/{fn}"))
    by = {r["seed"]: r for r in j}
    return [by.get(s) for s in SEEDS]


def pv(a, b, tag):
    av = np.array([x for x in a if x is not None], float)
    bv = np.array([x for x in b if x is not None], float)
    n = min(len(av), len(bv))
    av, bv = av[:n], bv[:n]
    d = av - bv
    t_p = float(stats.ttest_rel(av, bv).pvalue) if not np.allclose(d.std(ddof=0), 0) else None
    try:
        w_p = float(stats.wilcoxon(av, bv, zero_method="pratt").pvalue)
    except Exception:
        w_p = None
    print(f"  {tag:58s} Δ={d.mean():+.4f}  t_p={t_p:.2e}  wil_p={w_p}")
    return d.mean(), t_p, w_p


A0 = load("ag_A0r10.json")
ST = load("ag_st10w3r10.json")
A0L = load("ag_A0lr4r10.json")
DOC = load("badh10_badh_doc.json")
RP3 = load("badh10_rp_025_0.10_0.3o.json")
RP6 = load("badh10_rp_025_0.15_0.6o.json")
DUAL = load("badh10_badh_main.json")
SINGLE = load("badh10_badh_single.json")

V = lambda r, k: [x for x in r if x is not None]
g = lambda recs, sel, key, idx=None: [r[sel][key] if r else None for r in recs] if idx is None else \
    [r[sel][key][idx] if r else None for r in recs]
th = lambda recs, sel, key, idx=None: [r[sel]["thn"]["constrained"]["test"][key] if r else None for r in recs] if idx is None else \
    [r[sel]["thn"]["constrained"]["test"][key][idx] if r else None for r in recs]

print("== 表 12：accsel vs f1sel 中性R（5 行） ==")
pv(g(A0, "argmax_f1sel", "per_class_recall", 1), g(A0, "argmax_accsel", "per_class_recall", 1), "A0 f1sel vs accsel midR")
pv(g(ST, "argmax_f1sel", "per_class_recall", 1), g(ST, "argmax_accsel", "per_class_recall", 1), "软标签 f1sel vs accsel midR")
pv(g(A0L, "argmax_f1sel", "per_class_recall", 1), g(A0L, "argmax_accsel", "per_class_recall", 1), "A0lr4 f1sel vs accsel midR")
pv(g(DOC, "f1sel", "per_class_recall", 1), g(DOC, "accsel", "per_class_recall", 1), "BADH doc f1sel vs accsel midR")
pv(g(RP6, "f1sel", "per_class_recall", 1), g(RP6, "accsel", "per_class_recall", 1), "BADH rp6o f1sel vs accsel midR")

print("\n== 表 12：acc 代价（f1sel−accsel） ==")
for recs, sel_a, sel_b, nm in [(A0, "argmax_f1sel", "argmax_accsel", "A0"), (ST, "argmax_f1sel", "argmax_accsel", "软标签"),
                               (A0L, "argmax_f1sel", "argmax_accsel", "A0lr4"), (DOC, "f1sel", "accsel", "doc"), (RP6, "f1sel", "accsel", "rp6o")]:
    va = [x for x in g(recs, sel_a, "acc") if x is not None]; vb = [x for x in g(recs, sel_b, "acc") if x is not None]
    d = (np.array(va, float)[:len(vb)] - np.array(vb, float)).mean()
    print(f"  {nm:10s} acc 代价 {d*100:+.1f}pt")

print("\n== §6.9 机制③：软标签 f1sel vs A0 f1sel midR（+19.4pt, p=0.004?） ==")
pv(g(ST, "argmax_f1sel", "per_class_recall", 1), g(A0, "argmax_f1sel", "per_class_recall", 1), "软标签 f1sel vs A0 f1sel midR")

print("\n== §6.5 复验：软标签 accsel vs A0 accsel midR（+30.1pt, t 1.4e-4, wil 0.0020?） ==")
pv(g(ST, "argmax_accsel", "per_class_recall", 1), g(A0, "argmax_accsel", "per_class_recall", 1), "软标签 accsel vs A0 accsel midR (10 seeds)")
print("\n== §6.5 复验：macro_f1 差（−0.7pt 不显著?） ==")
pv(g(ST, "argmax_accsel", "macro_f1"), g(A0, "argmax_accsel", "macro_f1"), "软标签 accsel vs A0 accsel macro_f1")

print("\n== 摘要/§6.8/§7：BADH vs 基线（f1sel 口径） ==")
pv(g(DOC, "f1sel", "macro_f1"), g(A0, "argmax_f1sel", "macro_f1"), "doc f1sel vs A0 f1sel macro_f1 (+1.87?)")
pv(g(A0L, "argmax_f1sel", "macro_f1"), g(A0, "argmax_f1sel", "macro_f1"), "A0lr4 f1sel vs A0 f1sel macro_f1 (超参 +1.67/1.68?)")
pv(g(DOC, "f1sel", "macro_f1"), g(A0L, "argmax_f1sel", "macro_f1"), "doc f1sel vs A0lr4 f1sel macro_f1 (结构 +0.19/0.20?)")

print("\n== 摘要：θn 口径 acc 显著性（p<0.05?） ==")
pv(th(DOC, "f1sel", "acc"), th(A0L, "argmax_accsel", "acc"), "doc+θn vs A0lr4+θn acc")
pv(th(RP6, "f1sel", "acc"), th(A0L, "argmax_accsel", "acc"), "rp6o+θn vs A0lr4+θn acc")
pv(th(DOC, "f1sel", "acc"), th(A0, "argmax_f1sel", "acc"), "doc+θn vs A0+θn acc")
pv(th(RP6, "f1sel", "acc"), th(A0, "argmax_f1sel", "acc"), "rp6o+θn vs A0+θn acc")

print("\n== 摘要/§7：rp6o+θn vs A0lr4+θn 中性P（+5.0pt, p=0.037?） ==")
pv(th(RP6, "f1sel", "per_class_precision", 1), th(A0L, "argmax_accsel", "per_class_precision", 1), "rp6o+θn vs A0lr4+θn midP")

print("\n== §7/摘要：doc vs A0lr4 官方口径（MAE −0.024 p=0.0020? Corr +0.018?） ==")
pv(g(DOC, "f1sel", "mae") if "mae" in DOC[0]["f1sel"] else [r["f1sel"]["official"]["mae"] for r in DOC if r],
   g(A0L, "argmax_f1sel", "mae"), "doc f1sel vs A0lr4 f1sel MAE")
pv([r["f1sel"]["official"]["corr"] for r in DOC if r], g(A0L, "argmax_f1sel", "corr"), "doc f1sel vs A0lr4 f1sel Corr")
pv([r["f1sel"]["official"]["mae"] for r in DOC if r], g(A0, "argmax_f1sel", "mae"), "doc vs A0 f1sel MAE (vs 原口径)")

print("\n== 摘要：doc MAE/Corr/Acc-5 增量（vs A0lr4 f1sel） ==")
pv([r["f1sel"]["official"]["acc5"] for r in DOC if r], g(A0L, "argmax_f1sel", "acc5"), "doc vs A0lr4 f1sel Acc-5")

print("\n== 表 10b 千条复核数（pred_neu_ratio×1000, θn 行 f1sel） ==")
for nm, recs, sel in [("A0+θn(f1sel)", A0, "argmax_f1sel"), ("软标签+θn(f1sel)", ST, "argmax_f1sel"),
                      ("A0lr4+θn(f1sel)", A0L, "argmax_f1sel"), ("doc+θn", DOC, "f1sel"),
                      ("rp3o+θn", RP3, "f1sel"), ("rp6o+θn", RP6, "f1sel")]:
    nr = [r[sel]["thn"]["constrained"]["test"]["pred_neu_ratio"] for r in recs if r]
    print(f"  {nm:18s} 千条复核 {float(np.mean(nr))*1000:6.1f} 条")

print("\n== 表 12 配对 p 值补：A0lr4/doc/rp6o 已在上面；双头 vs 单头复核 ==")
pv(g(DUAL, "f1sel", "per_class_precision", 1), g(SINGLE, "f1sel", "per_class_precision", 1), "双头 vs 单头 midP (+3.81, p=0.037?)")

print("\n== 摘要：argmax macro-F1 65.38 vs A0 63.51 wil_p=0.0020? ==")
pv(g(DOC, "f1sel", "macro_f1"), g(A0, "argmax_f1sel", "macro_f1"), "(同上 doc vs A0 f1sel macro_f1)")
print("DONE")
