# merge_10seeds.py — 合并原 5 seeds + 新 5 seeds 成 10 seeds 文件，并做显著性检验
# 用法: python3 merge_10seeds.py   （10s 实验跑完后执行）
# 合并: badh_<n>.json + badh_<n>_x5.json -> badh10_<n>.json
#       ag_A0.json + ag_A0_x5.json -> ag10_A0.json ; st10w3 同理
# 检验: 配对 t + Wilcoxon（10 seeds，Wilcoxon 精确 p 下限 0.002）
import os, json
import numpy as np
from scipy import stats

OUT = "/home/ubuntu/mulEMO/emo_out"
DOCS = "/home/ubuntu/mulEMO/docs"

BADH_PAIRS = {
    "rp_025_0.15_0.6o": ("badh_rp_025_0.15_0.6o.json", "badh_rp_025_0.15_0.6o_x5.json"),
    "rp_025_0.10_0.3o": ("badh_rp_025_0.10_0.3o.json", "badh_rp_025_0.10_0.3o_x5.json"),
    "badh_doc": ("badh_badh_doc.json", "badh_badh_doc_x5.json"),
    "badh_main": ("badh_badh_main.json", "badh_badh_main_x5.json"),
    "badh_single": ("badh_badh_single.json", "badh_badh_single_x5.json"),
}
AG_PAIRS = {
    "A0": ("ag_A0.json", "ag_A0_x5.json"),
    "st10w3": ("ag_st10w3.json", "ag_st10w3_x5.json"),
}


def loadj(fn):
    p = f"{OUT}/{fn}"
    return json.load(open(p)) if os.path.exists(p) else None


def agg(v):
    v = [x for x in v if x is not None]
    return (round(float(np.mean(v)), 4), round(float(np.std(v)), 4), len(v)) if v else None


def tests(a, b):
    a = np.array([x for x in a if x is not None], float)
    b = np.array([x for x in b if x is not None], float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if n < 5:
        return None
    try:
        t, pt = stats.ttest_rel(a, b)
    except Exception:
        pt = None
    try:
        w = stats.wilcoxon(a, b)
        pw = float(w.pvalue)
    except Exception:
        pw = None
    return {"n": int(n), "mean_a": round(float(a.mean()), 4), "mean_b": round(float(b.mean()), 4),
            "delta": round(float(a.mean() - b.mean()), 4),
            "t_p": round(float(pt), 6) if pt is not None and np.isfinite(pt) else None,
            "wilcoxon_p": round(pw, 6) if pw is not None and np.isfinite(pw) else None}


def badh_vals(runs, path):
    out = []
    for r in runs or []:
        v = r
        for k in path:
            if v is None:
                break
            if isinstance(v, dict):
                v = v.get(k)
            elif isinstance(v, list) and isinstance(k, int):
                v = v[k] if len(v) > k else None
            else:
                v = None
        out.append(v)
    return out


def ag_vals(runs, field, idx=None, sub="argmax_accsel"):
    out = []
    for r in runs or []:
        v = (r.get(sub) or {}).get(field)
        if idx is not None and isinstance(v, list):
            v = v[idx] if len(v) > idx else None
        out.append(v)
    return out


def main():
    merged = {}
    # ---- 合并 BADH ----
    for nm, (f1, f2) in BADH_PAIRS.items():
        d1, d2 = loadj(f1), loadj(f2)
        if d1 and d2:
            runs = d1 + d2
            with open(f"{OUT}/badh10_{nm}.json", "w") as f:
                json.dump(runs, f, indent=2, ensure_ascii=False)
            merged[f"badh10_{nm}"] = runs
            print(f"merged badh10_{nm}: {len(runs)} seeds")
    # ---- 合并 AG ----
    for nm, (f1, f2) in AG_PAIRS.items():
        d1, d2 = loadj(f1), loadj(f2)
        if d1 and d2:
            runs = d1 + d2
            with open(f"{OUT}/ag10_{nm}.json", "w") as f:
                json.dump(runs, f, indent=2, ensure_ascii=False)
            merged[f"ag10_{nm}"] = runs
            print(f"merged ag10_{nm}: {len(runs)} seeds")

    # ---- 指标提取 ----
    CHAMP = "badh10_rp_025_0.15_0.6o"
    METRICS = {
        "acc": (("f1sel", "acc"), "acc", None),
        "macro_f1": (("f1sel", "macro_f1"), "macro_f1", None),
        "mid_recall": (("f1sel", "per_class_recall", 1), "per_class_recall", 1),
        "neg_recall": (("f1sel", "per_class_recall", 0), "per_class_recall", 0),
        "mid_precision": (("f1sel", "per_class_precision", 1), "per_class_precision", 1),
    }
    report = {"seeds": [42, 123, 777, 2024, 31415, 7, 13, 99, 2025, 888], "argmax": {}, "thn": {}}

    # ---- argmax 同口径配对检验 ----
    for a_nm, b_nm, label in [
        (CHAMP, "ag10_A0", "BADH冠军 vs A0"),
        (CHAMP, "ag10_st10w3", "BADH冠军 vs 软标签st10w3"),
        ("badh10_badh_main", "badh10_badh_single", "BADH双头 vs 单头"),
    ]:
        ra, rb = merged.get(a_nm), merged.get(b_nm)
        if not ra or not rb:
            continue
        row = {}
        for m, (bp, af, ai) in METRICS.items():
            va = badh_vals(ra, bp) if a_nm.startswith("badh") else ag_vals(ra, af, ai)
            vb = badh_vals(rb, bp) if b_nm.startswith("badh") else ag_vals(rb, af, ai)
            # A0/st 是 AG 结构，BADH 是 BADH 结构——按前缀分派
            if a_nm.startswith("ag"):
                va = ag_vals(ra, af, ai)
            if b_nm.startswith("ag"):
                vb = ag_vals(rb, af, ai)
            row[m] = {"a": agg(va), "b": agg(vb), "test": tests(va, vb)}
        report["argmax"][label] = row

    # ---- BADH θn 部署口径 10 seeds 汇总 ----
    for nm in [CHAMP, "badh10_rp_025_0.10_0.3o", "badh10_badh_doc", "badh10_badh_main"]:
        ra = merged.get(nm)
        if not ra:
            continue
        tc = badh_vals(ra, ("f1sel", "thn", "constrained", "th_n"))
        row = {}
        for m, path in [
            ("acc", ("f1sel", "thn", "constrained", "test", "acc")),
            ("macro_f1", ("f1sel", "thn", "constrained", "test", "macro_f1")),
            ("mid_recall", ("f1sel", "thn", "constrained", "test", "per_class_recall", 1)),
            ("neg_recall", ("f1sel", "thn", "constrained", "test", "per_class_recall", 0)),
            ("mid_precision", ("f1sel", "thn", "constrained", "test", "per_class_precision", 1)),
            ("mae", ("f1sel", "official", "mae")),
            ("acc2", ("f1sel", "official", "acc2")),
        ]:
            row[m] = agg(badh_vals(ra, path))
        report["thn"][nm] = {"th_n": agg(tc), **row}

    with open(f"{OUT}/badh_sigtest10.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # ---- markdown ----
    lines = ["# BADH 10 seeds 显著性检验（合并 42/123/777/2024/31415 + 7/13/99/2025/888）", ""]
    lines.append("## argmax 同口径配对检验（配对 t / Wilcoxon）\n")
    for label, row in report["argmax"].items():
        lines.append(f"### {label}\n")
        lines.append("| 指标 | A 均值±std | B 均值±std | Δ | t-p | Wilcoxon-p |")
        lines.append("|---|---|---|---|---|---|")
        for m, v in row.items():
            a, b, t = v["a"], v["b"], v["test"]
            fa = f"{a[0]*100:.2f}±{a[1]*100:.2f}" if a else "—"
            fb = f"{b[0]*100:.2f}±{b[1]*100:.2f}" if b else "—"
            fd = f"{t['delta']*100:+.2f}" if t else "—"
            lines.append(f"| {m} | {fa} | {fb} | {fd} | {t['t_p'] if t else '—'} | {t['wilcoxon_p'] if t else '—'} |")
        lines.append("")
    lines.append("## BADH θn 部署口径 10 seeds 汇总\n")
    lines.append("| 配置 | θn | acc | macro-F1 | 中性R | 消极R | 中性P | MAE | Acc-2 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for nm, row in report["thn"].items():
        def f4(x): return f"{x[0]:.4f}±{x[1]:.4f}" if x else "—"
        def f2(x): return f"{x[0]*100:.2f}±{x[1]*100:.2f}" if x else "—"
        lines.append(f"| {nm} | {f4(row['th_n'])} | {f2(row['acc'])} | {f2(row['macro_f1'])} "
                     f"| {f2(row['mid_recall'])} | {f2(row['neg_recall'])} | {f2(row['mid_precision'])} "
                     f"| {f4(row['mae'])} | {f2(row['acc2'])} |")
    with open(f"{DOCS}/badh_sigtest10.md", "w") as f:
        f.write("\n".join(lines))
    print("sigtest ->", f"{OUT}/badh_sigtest10.json")
    print("md ->", f"{DOCS}/badh_sigtest10.md")


if __name__ == "__main__":
    main()
