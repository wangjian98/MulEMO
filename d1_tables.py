# d1_tables.py — 程序化生成论文表格 markdown 行（D3 防誊抄：数字直接从 JSON 生成）
import json
import numpy as np

OUT = "/home/ubuntu/mulEMO/emo_out"
SEEDS = [42, 123, 777, 2024, 31415, 7, 13, 99, 2025, 888]


def load(fn):
    j = json.load(open(f"{OUT}/{fn}"))
    by = {r["seed"]: r for r in j}
    return [by.get(s) for s in SEEDS]


def M(v, pct=True, nd=2):
    v = [x for x in v if x is not None]
    if not v:
        return "—"
    m = float(np.mean(v)) * (100 if pct else 1)
    s = float(np.std(v)) * (100 if pct else 1)
    return f"{m:.{nd}f}±{s:.{nd}f}"


def cells(recs, sel, thn=False):
    """返回 dict of markdown cells"""
    if thn:
        get = lambda r, k=None: None
        base = lambda r: r[sel]["thn"]["constrained"]["test"]
        th = [r[sel]["thn"]["constrained"]["th_n"] for r in recs if r]
    else:
        base = lambda r: r[sel]
    off = lambda r: r[sel]
    d = {
        "acc": M([base(r)["acc"] if r else None for r in recs]),
        "f1": M([base(r)["macro_f1"] if r else None for r in recs]),
        "midR": M([base(r)["per_class_recall"][1] if r else None for r in recs], nd=1),
        "midP": M([base(r)["per_class_precision"][1] if r else None for r in recs], nd=1),
        "negR": M([base(r)["per_class_recall"][0] if r else None for r in recs], nd=1),
        "acc2": M([off(r).get("acc2") if r else None for r in recs]),
        "acc3": M([off(r).get("acc3") if r else None for r in recs]),
        "acc5": M([off(r).get("acc5") if r else None for r in recs]),
        "mae": M([off(r).get("mae") if r else None for r in recs], pct=False, nd=4),
        "corr": M([off(r).get("corr") if r else None for r in recs]),
    }
    if thn:
        d["thn"] = M(th, pct=False, nd=2)
    return d


def boff(r, sel, k):
    return r[sel].get("official", {}).get(k)


def bcells(recs, sel="f1sel", thn=False):
    if thn:
        base = lambda r: r[sel]["thn"]["constrained"]["test"]
        th = [r[sel]["thn"]["constrained"]["th_n"] for r in recs if r]
    else:
        base = lambda r: r[sel]
    d = {
        "acc": M([base(r)["acc"] if r else None for r in recs]),
        "f1": M([base(r)["macro_f1"] if r else None for r in recs]),
        "midR": M([base(r)["per_class_recall"][1] if r else None for r in recs], nd=1),
        "midP": M([base(r)["per_class_precision"][1] if r else None for r in recs], nd=1),
        "negR": M([base(r)["per_class_recall"][0] if r else None for r in recs], nd=1),
        "acc2": M([boff(r, sel, "acc2") if r else None for r in recs]),
        "acc3": M([boff(r, sel, "acc3") if r else None for r in recs]),
        "acc5": M([boff(r, sel, "acc5") if r else None for r in recs]),
        "mae": M([boff(r, sel, "mae") if r else None for r in recs], pct=False, nd=4),
        "corr": M([boff(r, sel, "corr") if r else None for r in recs]),
    }
    if thn:
        d["thn"] = M(th, pct=False, nd=2)
    return d


def row(name, c, thn_col=False):
    if thn_col:
        return f"| {name} | {c['thn']} | {c['acc']} | {c['f1']} | {c['midR']} | {c['midP']} | {c['negR']} | {c['acc2']} | {c['acc3']} | {c['acc5']} | {c['mae']} | {c['corr']} |"
    return f"| {name} | {c['acc']} | {c['f1']} | {c['midR']} | {c['midP']} | {c['negR']} | {c['acc2']} | {c['acc3']} | {c['acc5']} | {c['mae']} | {c['corr']} |"


A0 = load("ag_A0r10.json")
ST = load("ag_st10w3r10.json")
A0L = load("ag_A0lr4r10.json")
DOC = load("badh10_badh_doc.json")
RP3 = load("badh10_rp_025_0.10_0.3o.json")
RP6 = load("badh10_rp_025_0.15_0.6o.json")

print("== 表 10a argmax 口径（10 seeds 均值±std，均×100） ==")
print(row("A0（accsel）", cells(A0, "argmax_accsel")))
print(row("A0（f1sel）", cells(A0, "argmax_f1sel")))
print(row("软标签 τ=1.0,w=3（accsel）", cells(ST, "argmax_accsel")))
print(row("软标签 τ=1.0,w=3（f1sel）", cells(ST, "argmax_f1sel")))
print(row("A0 30ep/32/lr1e-4（accsel）", cells(A0L, "argmax_accsel")))
print(row("A0 30ep/32/lr1e-4（f1sel）", cells(A0L, "argmax_f1sel")))
print(row("BADH doc（f1sel）", bcells(DOC)))
print(row("BADH rp3o（f1sel）", bcells(RP3)))
print(row("BADH rp6o（f1sel）", bcells(RP6)))

print()
print("== 表 10b θn 部署口径（10 seeds；约束: val negR≥0.80 下 max val macro-F1） ==")
print(row("A0+θn（accsel ckpt）", cells(A0, "argmax_accsel", thn=True), thn_col=True))
print(row("A0+θn（f1sel ckpt）", cells(A0, "argmax_f1sel", thn=True), thn_col=True))
print(row("软标签+θn（accsel ckpt）", cells(ST, "argmax_accsel", thn=True), thn_col=True))
print(row("A0 30ep/32/lr1e-4+θn（accsel）", cells(A0L, "argmax_accsel", thn=True), thn_col=True))
print(row("BADH doc+θn（f1sel）", bcells(DOC, thn=True), thn_col=True))
print(row("BADH rp3o+θn（f1sel）", bcells(RP3, thn=True), thn_col=True))
print(row("BADH rp6o+θn（f1sel）", bcells(RP6, thn=True), thn_col=True))

print()
print("== 表 9 更新行（官方口径 10 seeds） ==")
for nm, recs, sel in [("A0 基线", A0, "argmax_accsel"), ("软标签 st τ=1.0 w=3", ST, "argmax_accsel"),
                      ("软标签 st τ=1.0 w=3（f1sel）", ST, "argmax_f1sel"), ("A0 30ep/32/lr1e-4", A0L, "argmax_accsel")]:
    c = cells(recs, sel)
    print(f"| {nm} | {c['acc2']} | {c['acc3']} | {c['acc5']} | {M([r[sel].get('f1_bin') if r else None for r in recs])} | {M([r[sel].get('acc2_weak') if r else None for r in recs])} | {c['mae']} | {c['corr']} |")

print()
print("== 每千条复核 / 命中率 / 漏报（单配置 θn） ==")
for nm, recs, sel in [("A0+θn", A0, "argmax_accsel"), ("A0lr4+θn", A0L, "argmax_accsel"),
                      ("BADH doc+θn", DOC, "f1sel"), ("BADH rp3o+θn", RP3, "f1sel"), ("BADH rp6o+θn", RP6, "f1sel")]:
    if sel == "f1sel":
        nr = [r[sel]["thn"]["constrained"]["test"]["pred_neu_ratio"] for r in recs if r]
        midP = [r[sel]["thn"]["constrained"]["test"]["per_class_precision"][1] for r in recs if r]
        negR = [r[sel]["thn"]["constrained"]["test"]["per_class_recall"][0] for r in recs if r]
    else:
        nr = [r[sel]["thn"]["constrained"]["test"]["pred_neu_ratio"] for r in recs if r]
        midP = [r[sel]["thn"]["constrained"]["test"]["per_class_precision"][1] for r in recs if r]
        negR = [r[sel]["thn"]["constrained"]["test"]["per_class_recall"][0] for r in recs if r]
    print(f"  {nm:16s} 每千条复核 {float(np.mean(nr))*1000:6.1f} 条 | 命中率 {float(np.mean(midP))*100:4.1f}% | 消极漏报 {100-float(np.mean(negR))*100:4.1f}%")

print()
print("== 摘要候选：BADH doc / rp3o / rp6o 单配置完整行（θn 口径） ==")
for nm, recs in [("doc", DOC), ("rp3o", RP3), ("rp6o", RP6)]:
    c = bcells(recs, "f1sel", thn=True)
    print(f"  {nm}: acc {c['acc']} | macro-F1 {c['f1']} | 中性R {c['midR']} | 中性P {c['midP']} | 消极R {c['negR']} | Acc-2 {c['acc2']} | Acc-3 {c['acc3']} | Acc-5 {c['acc5']} | MAE {c['mae']} | Corr {c['corr']}")
print("DONE")
