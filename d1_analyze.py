# d1_analyze.py — D1 补实验聚合分析（2026-12-12 审稿 Major Revision）
# 输入: emo_out/ag_{A0r10,st10w3r10,A0lr4r10}.json (train_annogate.py 新口径)
#       emo_out/badh10_*.json (BADH 侧 10 seeds)
# 输出: 论文表 10a/10b/11 所需全部数字 + 结构/阈值/超参三因子分解 + 部署代价口径
import json, sys
import numpy as np
from scipy import stats

OUT = "/home/ubuntu/mulEMO/emo_out"
SEEDS = [42, 123, 777, 2024, 31415, 7, 13, 99, 2025, 888]

AG = {"A0r10": "A0 原口径", "st10w3r10": "软标签 原口径", "A0lr4r10": "A0 低LR大batch(30ep/32/1e-4)"}
BADH = {"badh10_badh_doc.json": "BADH doc", "badh10_rp_025_0.10_0.3o.json": "BADH rp3o",
        "badh10_rp_025_0.15_0.6o.json": "BADH rp6o", "badh10_badh_main.json": "BADH main",
        "badh10_badh_single.json": "BADH single"}


def mstd(v):
    v = [x for x in v if x is not None]
    return (round(float(np.mean(v)), 4), round(float(np.std(v)), 4), len(v))


def load(fn):
    j = json.load(open(f"{OUT}/{fn}"))
    by = {r["seed"]: r for r in j}
    return [by.get(s) for s in SEEDS]  # 按统一种子序排列


def ag_row(recs, sel="argmax_accsel", thn=False):
    """train_annogate 新口径记录 → 关键指标列表（按 SEEDS 序）。
    注意：官方口径(acc2/acc3/acc5/f1_bin/mae/corr)来自价量回归头，与 θn 决策无关，
    θn 行的官方列取自原行（与 argmax 行相同）。"""
    out = {}
    if thn:
        base = lambda r: r[sel]["thn"]["constrained"]["test"]
        off = lambda r: r[sel]
        out["th_n"] = [r[sel]["thn"]["constrained"]["th_n"] for r in recs if r]
    else:
        base = lambda r: r[sel]
        off = lambda r: r[sel]
    for k in ["acc", "macro_f1"]:
        out[k] = [base(r).get(k) if r else None for r in recs]
    out["midR"] = [base(r)["per_class_recall"][1] if r else None for r in recs]
    out["midP"] = [base(r)["per_class_precision"][1] if r else None for r in recs]
    out["negR"] = [base(r)["per_class_recall"][0] if r else None for r in recs]
    for k in ["acc2", "acc3", "acc5", "f1_bin", "mae", "corr"]:
        out[k] = [off(r).get(k) if r else None for r in recs]
    return out


def badh_row(recs, sel="f1sel", thn=False):
    """badh10 记录 → 同结构（official 挂在 sel 下; θn 只在 f1sel 下）。
    官方口径与 θn 无关，θn 行官方列取自原行。"""
    out = {}
    if thn:
        if recs and "thn" not in recs[0].get(sel, {}):
            return None
        base = lambda r: r[sel]["thn"]["constrained"]["test"]
        out["th_n"] = [r[sel]["thn"]["constrained"]["th_n"] for r in recs if r]
    else:
        base = lambda r: r[sel]
    out["acc"] = [base(r).get("acc") if r else None for r in recs]
    out["macro_f1"] = [base(r).get("macro_f1") if r else None for r in recs]
    out["midR"] = [base(r)["per_class_recall"][1] if r else None for r in recs]
    out["midP"] = [base(r)["per_class_precision"][1] if r else None for r in recs]
    out["negR"] = [base(r)["per_class_recall"][0] if r else None for r in recs]
    for k in ["acc2", "acc3", "acc5", "f1_bin", "mae", "corr"]:
        out[k] = [r[sel].get("official", {}).get(k) if r else None for r in recs]
    return out


def paired(a, b):
    """同种子配对 t / Wilcoxon（a-b 差）"""
    av = np.array([x for x in a if x is not None], float)
    bv = np.array([x for x in b if x is not None], float)
    n = min(len(av), len(bv))
    av, bv = av[:n], bv[:n]
    d = av - bv
    if n < 2 or np.allclose(d, 0):
        return {"n": n, "mean_d": round(float(d.mean()), 4) if n else None,
                "t_p": None, "wil_p": None}
    t_p = float(stats.ttest_rel(av, bv).pvalue) if not np.allclose(d.std(ddof=0), 0) else None
    try:
        w_p = float(stats.wilcoxon(av, bv, zero_method="pratt").pvalue)
    except Exception:
        w_p = None
    return {"n": n, "mean_d": round(float(d.mean()), 4),
            "t_p": round(t_p, 6) if t_p is not None else None,
            "wil_p": round(w_p, 6) if w_p is not None else None}


def show(name, row):
    print(f"\n### {name}{' [θn]' if 'th_n' in row else ''}")
    for k in ["acc", "macro_f1", "midR", "midP", "negR", "acc2", "acc3", "acc5", "f1_bin", "mae", "corr"]:
        if k in row:
            m, s, n = mstd(row[k])
            print(f"  {k:9s} {m*100 if k not in ('mae',) else m:7.2f} ± {s*100 if k not in ('mae',) else s:5.2f}  (n={n})" if k not in ("macro_f1",) else
                  f"  {k:9s} {m*100:7.2f} ± {s*100:5.2f}  (n={n})")
    if "th_n" in row:
        m, s, n = mstd(row["th_n"])
        print(f"  th_n      {m:7.2f} ± {s:5.2f}")
        mr = mstd(row["midP"])[0] * 100
        print(f"  → 部署代价: 中性命中率(=中性P) {mr:.1f}% | 误报 {100-mr:.1f}%")


def main():
    R = {}

    print("=" * 72)
    print("一、基线侧 D1 新数据（10 seeds，同种子同口径）")
    print("=" * 72)
    for fn in AG:
        recs = load(f"ag_{fn}.json")
        for sel in ["argmax_accsel", "argmax_f1sel"]:
            for thn in [False, True]:
                row = ag_row(recs, sel=sel, thn=thn)
                tag = f"{fn} {sel.replace('argmax_','')}{' +θn' if thn else ''}"
                show(tag, row)
                R[tag] = row

    print("\n" + "=" * 72)
    print("二、BADH 侧（10 seeds）")
    print("=" * 72)
    for fn, nm in BADH.items():
        recs = load(fn)
        for sel in ["f1sel", "accsel"]:
            for thn in [False, True]:
                row = badh_row(recs, sel=sel, thn=thn)
                if row is None:
                    continue
                if row["acc"][0] is None:
                    continue
                tag = f"{nm} {sel}{' +θn' if thn else ''}"
                show(tag, row)
                R[tag] = row

    print("\n" + "=" * 72)
    print("三、配对检验（表 11 重算，全部 10 seeds 同种子）")
    print("=" * 72)
    a0 = load("ag_A0r10.json")
    st = load("ag_st10w3r10.json")
    a0l = load("ag_A0lr4r10.json")
    rp6 = load("badh10_rp_025_0.15_0.6o.json")
    rp3 = load("badh10_rp_025_0.10_0.3o.json")
    doc = load("badh10_badh_doc.json")
    dual = load("badh10_badh_main.json")
    single = load("badh10_badh_single.json")

    def g(recs, key, sel="argmax_accsel", thn=False, off=None):
        if thn:
            return [r[sel]["thn"]["constrained"]["test"][key] if r else None for r in recs]
        return [r[sel][key] if r else None for r in recs]

    def gb(recs, key, sel="f1sel", thn=False):
        if thn:
            return [r[sel]["thn"]["constrained"]["test"][key] if r else None for r in recs]
        return [r[sel][key] if r else None for r in recs]

    # 关键配对（argmax f1sel 口径 vs 基线 accsel+f1sel 都给）
    for label, a, b in [
        ("BADH rp6o vs A0(argmax-accsel) macro_f1", gb(rp6, "macro_f1"), g(a0, "macro_f1")),
        ("BADH rp6o vs A0(argmax-accsel) midR", [r["f1sel"]["per_class_recall"][1] for r in rp6 if r], [r["argmax_accsel"]["per_class_recall"][1] for r in a0 if r]),
        ("BADH rp6o vs A0(argmax-accsel) negR", [r["f1sel"]["per_class_recall"][0] for r in rp6 if r], [r["argmax_accsel"]["per_class_recall"][0] for r in a0 if r]),
        ("BADH rp6o vs A0(argmax-f1sel) macro_f1", [r["f1sel"]["macro_f1"] for r in rp6 if r], [r["argmax_f1sel"]["macro_f1"] for r in a0 if r]),
        ("BADH rp6o vs 软标签(argmax-accsel) acc", [r["f1sel"]["acc"] for r in rp6 if r], [r["argmax_accsel"]["acc"] for r in st if r]),
        ("BADH rp6o vs 软标签(argmax-accsel) midP", [r["f1sel"]["per_class_precision"][1] for r in rp6 if r], [r["argmax_accsel"]["per_class_precision"][1] for r in st if r]),
        ("BADH rp6o vs 软标签(argmax-accsel) macro_f1", [r["f1sel"]["macro_f1"] for r in rp6 if r], [r["argmax_accsel"]["macro_f1"] for r in st if r]),
        ("双头(main) vs 单头 argmax midP", [r["f1sel"]["per_class_precision"][1] for r in dual if r], [r["f1sel"]["per_class_precision"][1] for r in single if r]),
        ("A0 accsel vs f1sel midR（选择规则诊断）", [r["argmax_accsel"]["per_class_recall"][1] for r in a0 if r], [r["argmax_f1sel"]["per_class_recall"][1] for r in a0 if r]),
        ("软标签 accsel vs f1sel midR", [r["argmax_accsel"]["per_class_recall"][1] for r in st if r], [r["argmax_f1sel"]["per_class_recall"][1] for r in st if r]),
    ]:
        t = paired(a, b)
        print(f"  {label:48s} Δ={t['mean_d']:+.4f} t_p={t['t_p']} wil_p={t['wil_p']} n={t['n']}")

    print("\n" + "=" * 72)
    print("四、三因子分解：阈值 / 超参 / 结构（各口径 acc 与 macro_f1）")
    print("=" * 72)
    def m(v):
        v = [x for x in v if x is not None]
        return round(float(np.mean(v)), 4)
    # 阈值增益: A0+θn vs A0 argmax（同 A0r10）
    a0_th = ag_row(a0, "argmax_accsel", thn=True)
    a0_am = ag_row(a0, "argmax_accsel")
    a0f_am = ag_row(a0, "argmax_f1sel")
    a0f_th = ag_row(a0, "argmax_f1sel", thn=True)
    st_am = ag_row(st, "argmax_accsel")
    st_th = ag_row(st, "argmax_accsel", thn=True)
    a0l_am = ag_row(a0l, "argmax_accsel")
    a0l_th = ag_row(a0l, "argmax_accsel", thn=True)
    rp6_th = badh_row(rp6, "f1sel", thn=True)
    rp6_am = badh_row(rp6, "f1sel")
    print("  [阈值自由度] A0: argmax→θn  acc %.4f→%.4f (%+.2fpt)  macro_f1 %.4f→%.4f  midR %.4f→%.4f  midP %.4f→%.4f" % (
        m(a0_am["acc"]), m(a0_th["acc"]), (m(a0_th["acc"]) - m(a0_am["acc"])) * 100,
        m(a0_am["macro_f1"]), m(a0_th["macro_f1"]), m(a0_am["midR"]), m(a0_th["midR"]), m(a0_am["midP"]), m(a0_th["midP"])))
    print("  [阈值自由度] 软标签: argmax→θn  acc %.4f→%.4f (%+.2fpt)  midR %.4f→%.4f  midP %.4f→%.4f" % (
        m(st_am["acc"]), m(st_th["acc"]), (m(st_th["acc"]) - m(st_am["acc"])) * 100,
        m(st_am["midR"]), m(st_th["midR"]), m(st_am["midP"]), m(st_th["midP"])))
    print("  [训练超参] A0: 50ep/16/1e-3 → 30ep/32/1e-4 (argmax)  acc %.4f→%.4f (%+.2fpt)  macro_f1 %.4f→%.4f  midR %.4f→%.4f" % (
        m(a0_am["acc"]), m(a0l_am["acc"]), (m(a0l_am["acc"]) - m(a0_am["acc"])) * 100,
        m(a0_am["macro_f1"]), m(a0l_am["macro_f1"]), m(a0_am["midR"]), m(a0l_am["midR"])))
    print("  [结构+BAS] θn 口径同超参(30/32/1e-4): A0lr4+θn → BADH rp6o+θn  acc %.4f→%.4f (%+.2fpt)  macro_f1 %.4f→%.4f  midP %.4f→%.4f  midR %.4f→%.4f" % (
        m(a0l_th["acc"]), m(rp6_th["acc"]), (m(rp6_th["acc"]) - m(a0l_th["acc"])) * 100,
        m(a0l_th["macro_f1"]), m(rp6_th["macro_f1"]), m(a0l_th["midP"]), m(rp6_th["midP"]),
        m(a0l_th["midR"]), m(rp6_th["midR"])))
    print("  [总增益] A0 argmax → BADH rp6o θn:  acc %.4f→%.4f (%+.2fpt)  macro_f1 %.4f→%.4f" % (
        m(a0_am["acc"]), m(rp6_th["acc"]), (m(rp6_th["acc"]) - m(a0_am["acc"])) * 100,
        m(a0_am["macro_f1"]), m(rp6_th["macro_f1"])))

    print("\n" + "=" * 72)
    print("五、部署代价口径（单配置，θn 口径）")
    print("=" * 72)
    for nm, row in [("A0+θn", a0_th), ("软标签+θn", st_th), ("A0lr4+θn", a0l_th), ("BADH rp6o+θn", rp6_th)]:
        mp, mr, nr = m(row["midP"]), m(row["midR"]), m(row["negR"])
        print(f"  {nm:16s} 中性命中率 {mp*100:.1f}%（误报 {100-mp*100:.1f}%）| 消极漏报 {100-nr*100:.1f}% | 中性R {mr*100:.1f}%")

    # 混淆矩阵聚合（10 seeds，用于表 8 类分析：积极→中性比例）
    print("\n" + "=" * 72)
    print("六、混淆矩阵（10 seeds 累计）")
    print("=" * 72)
    for fn, nm in [("ag_A0r10.json", "A0"), ("ag_st10w3r10.json", "软标签 st10w3")]:
        recs = load(fn)
        cm = np.zeros((3, 3), int)
        for r in recs:
            if r:
                cm += np.array(r["argmax_accsel"]["confusion"], int)
        pos_tot = cm[2].sum()
        print(f"  {nm}: 积极→中性 {cm[2][1]}/{pos_tot} = {cm[2][1]/max(1,pos_tot)*100:.2f}%  | A0 基线 6.09% 对照")
        print(f"    cm = {cm.tolist()}  (行=真实 消极/中性/积极)")

    print("\nDONE")


if __name__ == "__main__":
    main()
