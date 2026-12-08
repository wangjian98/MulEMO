# analyze_badh.py — BADH 实验汇总与对照分析（依据 BADH 文档 §4.2 成功标准 / §5.5 指标）
# 聚合 emo_out/badh_*.json（5 seeds 均值±std），对照论文基线 A0 与 st τ=1.0,w=3（emo_out/ag_*.json），
# 输出：固定工作点（中性召回≈0.55）5 项成功标准检查 + 配对 t 检验 + markdown 报告。
import os, sys, json, glob
import numpy as np

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"

C = "badh_main"          # 主配置
REPORT = f"{BASE}/emo_out/badh_analysis.json"
MD = f"{BASE}/docs/badh_report.md"


def load(fn):
    p = f"{OUT}/{fn}"
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def agg(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4),
            "n": len(vals)}


def paired_t(a, b):
    try:
        from scipy import stats
        a = np.array(a, float); b = np.array(b, float)
        if len(a) != len(b) or len(a) < 2:
            return None
        t, p = stats.ttest_rel(a, b)
        return round(float(p), 5)
    except Exception:
        return None


def collect_badh(runs, key_path):
    """key_path: e.g. ('f1sel','acc') or ('f1sel','per_class_recall', 0)（int = list 下标）"""
    vals = []
    for r in runs or []:
        v = r
        for k in key_path:
            if v is None:
                break
            if isinstance(v, dict):
                v = v.get(k)
            elif isinstance(v, list) and isinstance(k, int):
                v = v[k] if len(v) > k else None
            else:
                v = None
        vals.append(v)
    return vals


def find_baseline_st():
    """找论文 st τ=1.0 w=3 的 JSON（文件名含 st 且 tau 1.0）"""
    for p in sorted(glob.glob(f"{OUT}/ag_st*.json")):
        d = load(os.path.basename(p))
        if d and isinstance(d, list) and d and d[0].get("soft_tau") == 1.0:
            # w=3 的标志：论文 loss grid 命名 st10w3 之类；按 name 里的 w3 判断
            nm = d[0].get("name", "")
            if "w3" in nm or "w_3" in nm:
                return d
    # 兜底：任何 tau=1.0 的 st 文件
    for p in sorted(glob.glob(f"{OUT}/ag_st*.json")):
        d = load(os.path.basename(p))
        if d and isinstance(d, list) and d and d[0].get("soft_tau") == 1.0:
            return d
    return None


def main():
    # ---- BADH 配置 ----
    badh_files = sorted(glob.glob(f"{OUT}/badh_*.json"))
    cfgs = {}
    for p in badh_files:
        nm = os.path.basename(p)[5:-5]           # badh_<name>.json → <name>
        d = load(os.path.basename(p))
        if d and isinstance(d, list) and d:
            cfgs[nm] = d
    if not cfgs:
        print("no badh_*.json found")
        return

    # ---- 论文基线 ----
    a0 = load("ag_A0.json")
    st = find_baseline_st()

    def paper_metric(runs, field, sub=None, idx=None):
        vals = []
        for r in runs or []:
            r = r.get("argmax_accsel") or {}
            if sub:
                r = r.get(sub) or {}
            v = r.get(field)
            if idx is not None and isinstance(v, list):
                v = v[idx] if len(v) > idx else None
            vals.append(v)
        return [float(x) for x in vals if x is not None]

    lines = ["# BADH 实验结果汇总（自动生成）", ""]
    summary = {"configs": {}}

    # 每配置聚合
    for nm, runs in cfgs.items():
        s = {"n_seeds": len(runs)}
        for tag, path in [
            ("acc", ("f1sel", "acc")), ("macro_f1", ("f1sel", "macro_f1")),
        ]:
            s[tag] = agg(collect_badh(runs, path))
        for ci, cname in enumerate(["neg", "neu", "pos"]):
            s[f"recall_{cname}"] = agg(collect_badh(runs, ("f1sel", "per_class_recall", ci)))
            s[f"prec_{cname}"] = agg(collect_badh(runs, ("f1sel", "per_class_precision", ci)))
        s["pred_neu_count"] = agg(collect_badh(runs, ("f1sel", "pred_neu_count")))
        s["neu_auroc"] = agg(collect_badh(runs, ("f1sel", "neutral_auroc")))
        s["accsel_acc"] = agg(collect_badh(runs, ("accsel", "acc")))
        s["accsel_mid_recall"] = agg(collect_badh(runs, ("accsel", "per_class_recall", 1)))
        # θn constrained
        s["thn_constrained"] = {
            "th_n": agg(collect_badh(runs, ("f1sel", "thn", "constrained", "th_n"))),
            "feasible_frac": round(float(np.mean([
                bool(x) for x in collect_badh(runs, ("f1sel", "thn", "constrained", "feasible"))
                if x is not None])) if any(x is not None for x in collect_badh(runs, ("f1sel", "thn", "constrained", "feasible"))) else None, 3),
            "test": {f: agg(collect_badh(runs, ("f1sel", "thn", "constrained", "test", f)))
                     for f in ["acc", "macro_f1", "pred_neu_count"]}}
        for ci, cname in enumerate(["neg", "neu", "pos"]):
            s["thn_constrained"]["test"][f"recall_{cname}"] = agg(
                collect_badh(runs, ("f1sel", "thn", "constrained", "test", "per_class_recall", ci)))
            s["thn_constrained"]["test"][f"prec_{cname}"] = agg(
                collect_badh(runs, ("f1sel", "thn", "constrained", "test", "per_class_precision", ci)))
        # fixed 工作点 0.55
        for r in runs[:1]:
            fixed = (r.get("f1sel", {}).get("thn") or {}).get("fixed") or []
            s["fixed_targets"] = [f.get("target_mid_recall") for f in fixed]
        tgt55 = []
        for r in runs:
            for f in (r.get("f1sel", {}).get("thn") or {}).get("fixed") or []:
                if abs(f.get("target_mid_recall", 0) - 0.55) < 1e-6:
                    tgt55.append(f.get("test"))
        if tgt55:
            s["fixed_055"] = {}
            for f in ["acc", "macro_f1", "pred_neu_count"]:
                s["fixed_055"][f] = agg([t.get(f) for t in tgt55])
            for ci, cname in enumerate(["neg", "neu", "pos"]):
                s["fixed_055"][f"recall_{cname}"] = agg([t.get("per_class_recall", [None]*3)[ci] for t in tgt55])
                s["fixed_055"][f"prec_{cname}"] = agg([t.get("per_class_precision", [None]*3)[ci] for t in tgt55])
        # 官方口径
        off = [r.get("f1sel", {}).get("official") for r in runs if r.get("f1sel", {}).get("official")]
        if off:
            s["official"] = {f: agg([o.get(f) for o in off])
                             for f in ["acc2", "acc3", "acc5", "mae", "corr", "f1_bin", "acc2_weak"]}
        summary["configs"][nm] = s

    # ---- 对照基线 ----
    bl = {}
    if a0:
        bl["A0"] = {"acc": agg(paper_metric(a0, "acc")), "macro_f1": agg(paper_metric(a0, "macro_f1")),
                    "recall_neg": agg(paper_metric(a0, "per_class_recall", idx=0)),
                    "recall_neu": agg(paper_metric(a0, "per_class_recall", idx=1)),
                    "recall_pos": agg(paper_metric(a0, "per_class_recall", idx=2)),
                    "prec_neu": agg(paper_metric(a0, "per_class_precision", idx=1))}
    if st:
        st_acc = paper_metric(st, "acc")
        bl["st10w3"] = {"acc": agg(st_acc), "macro_f1": agg(paper_metric(st, "macro_f1")),
                        "recall_neg": agg(paper_metric(st, "per_class_recall", idx=0)),
                        "recall_neu": agg(paper_metric(st, "per_class_recall", idx=1)),
                        "recall_pos": agg(paper_metric(st, "per_class_recall", idx=2)),
                        "prec_neu": agg(paper_metric(st, "per_class_precision", idx=1))}
        st_name = st[0].get("name")
        # 混淆矩阵累计 → pred_neu_count / 逐 seed per-class 计数从 confusion 算
        pnc = []
        for r in st:
            cm = (r.get("argmax_accsel") or {}).get("confusion")
            if cm:
                pnc.append(cm[0][1] + cm[1][1] + cm[2][1])
        bl["st10w3"]["pred_neu_count"] = agg(pnc)
        bl["st10w3"]["name"] = st_name
    summary["baselines"] = bl

    # ---- 成功标准（文档 §4.2，固定工作点 0.55） ----
    main_s = summary["configs"].get(C, {})
    checks = None
    f55 = main_s.get("fixed_055")
    if f55 and bl.get("st10w3"):
        st_pn = bl["st10w3"].get("pred_neu_count", {}).get("mean")
        checks = {
            "1_neg_recall_ge_078": {"val": f55["recall_neg"]["mean"], "pass": f55["recall_neg"]["mean"] >= 0.78},
            "2_mid_precision_ge_028": {"val": f55["prec_neu"]["mean"], "pass": f55["prec_neu"]["mean"] >= 0.28},
            "3_acc_ge_072": {"val": f55["acc"]["mean"], "pass": f55["acc"]["mean"] >= 0.72},
            "4_macrof1_ge_063": {"val": f55["macro_f1"]["mean"], "pass": f55["macro_f1"]["mean"] >= 0.63},
            "5_pred_neu_cut_30_50pct": {
                "val": f55["pred_neu_count"]["mean"], "baseline_st": st_pn,
                "pass": (f55["pred_neu_count"]["mean"] <= 0.70 * st_pn) if st_pn else None}}
        checks["n_pass"] = sum(1 for k, v in checks.items() if isinstance(v, dict) and v.get("pass") is True)
    summary["success_checks_fixed055"] = checks

    # ---- 配对 t 检验（BADH main f1sel vs st10w3 / A0，同 seeds） ----
    pt = {}
    if st and C in cfgs:
        br = collect_badh(cfgs[C], ("f1sel", "per_class_recall", 1))
        st_r = paper_metric(st, "per_class_recall", idx=1)
        if len(br) == len(st_r):
            pt["mid_recall_vs_st"] = paired_t(br, st_r)
        ba = collect_badh(cfgs[C], ("f1sel", "acc"))
        st_a = st_acc
        if len(ba) == len(st_a):
            pt["acc_vs_st"] = paired_t(ba, st_a)
        bn = collect_badh(cfgs[C], ("f1sel", "per_class_recall", 0))
        st_n = paper_metric(st, "per_class_recall", idx=0)
        if len(bn) == len(st_n):
            pt["neg_recall_vs_st"] = paired_t(bn, st_n)
    summary["paired_t"] = pt

    with open(REPORT, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ---- markdown ----
    def fmt(x, pct=True):
        if not x:
            return "—"
        return f"{x['mean']*100:.2f}±{x['std']*100:.2f}" if pct else f"{x['mean']:.0f}±{x['std']:.0f}"

    lines.append(f"生成：{__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')}；"
                 f"种子：42/123/777/2024/31415；口径：argmax(θn=0.5) f1sel\n")
    lines.append("## 主表（f1sel argmax 口径）\n")
    lines.append("| 配置 | acc | macro-F1 | 消极R | 中性R | 中性P | 预测中性数 | 中性AUROC |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for nm in ["badh_main", "badh_nval", "badh_hard", "badh_global", "badh_single",
               "badh_nopolw", "badh_doc"]:
        if nm not in summary["configs"]:
            continue
        s = summary["configs"][nm]
        lines.append(f"| {nm} | {fmt(s['acc'])} | {fmt(s['macro_f1'])} | {fmt(s['recall_neg'])} "
                     f"| {fmt(s['recall_neu'])} | {fmt(s['prec_neu'])} | {fmt(s['pred_neu_count'], False)} "
                     f"| {fmt(s['neu_auroc'])} |")
    if a0:
        pnc0 = []
        for r in a0:
            cm = (r.get("argmax_accsel") or {}).get("confusion")
            if cm:
                pnc0.append(cm[0][1] + cm[1][1] + cm[2][1])
    if bl.get("A0"):
        b = bl["A0"]
        a0_pn = agg(pnc0)
        lines.append(f"| A0（论文） | {fmt(b['acc'])} | {fmt(b['macro_f1'])} | {fmt(b['recall_neg'])} "
                     f"| {fmt(b['recall_neu'])} | {fmt(b['prec_neu'])} | {fmt(a0_pn, False)} | 0.734（论文） |")
    if bl.get("st10w3"):
        b = bl["st10w3"]
        lines.append(f"| st τ=1.0 w=3（论文） | {fmt(b['acc'])} | {fmt(b['macro_f1'])} | {fmt(b['recall_neg'])} "
                     f"| {fmt(b['recall_neu'])} | {fmt(b['prec_neu'])} | {fmt(b.get('pred_neu_count'), False)} | — |")

    lines.append("\n## θn 约束工作点（验证集选 θn：max macro-F1 s.t. 消极召回≥0.80）\n")
    lines.append("| 配置 | θn | 可行 | acc | macro-F1 | 消极R | 中性R | 中性P | 预测中性数 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for nm, s in summary["configs"].items():
        tc = s.get("thn_constrained")
        if not tc or not tc.get("test"):
            continue
        t = tc["test"]
        thn_s = tc.get("th_n")
        thn_txt = f"{thn_s['mean']:.2f}" if thn_s else "—"
        lines.append(f"| {nm} | {thn_txt} | {tc.get('feasible_frac')} "
                     f"| {fmt(t['acc'])} | {fmt(t['macro_f1'])} | {fmt(t['recall_neg'])} "
                     f"| {fmt(t['recall_neu'])} | {fmt(t['prec_neu'])} | {fmt(t['pred_neu_count'], False)} |")

    lines.append("\n## 固定工作点（验证集中性召回≈0.55，BADH 文档 §4.2 成功标准）\n")
    if f55:
        lines.append("| 指标 | BADH main | 成功标准 | 判定 |")
        lines.append("|---|---|---|---|")
        if checks:
            for k, v in checks.items():
                if not isinstance(v, dict) or "val" not in v:
                    continue
                ok = "✅" if v.get("pass") else "❌"
                vv = v["val"]
                vv = vv * 100 if isinstance(vv, float) and vv <= 1.0 else vv
                lines.append(f"| {k} | {vv:.2f} | {k.split('_', 2)[-1]} | {ok} |")
            lines.append(f"\n**达到 {checks.get('n_pass')}/5 项**（≥3 项=方案有效，5 项=显著改进）")

    if pt:
        lines.append("\n## 配对 t 检验（vs 论文 st τ=1.0 w=3）\n")
        for k, v in pt.items():
            if v:
                lines.append(f"- {k}: p = {v}")

    with open(MD, "w") as f:
        f.write("\n".join(lines))
    print("summary ->", REPORT)
    print("md ->", MD)
    print(json.dumps({k: v for k, v in summary.items() if k != "configs"},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
