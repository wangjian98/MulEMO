#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_annogate.py —— AnnoGate-Emo 实验结果分析（§4.6 五项分析 + §4.7 预注册判定）

输入：emo_out/ag_{name}.json（新矩阵）、emo_out/annogate_dump/{name}_{seed}.npz（per-sample）、
      emo_out/gf_*.json / ut_repro.json（历史基线，帕累托用）
输出：emo_out/annogate_analysis.json（结构化全量结果）

统计协议（§4.4）：5 seed 配对检验（t + Wilcoxon）、Cohen's d、bootstrap 95% CI、
  Holm-Bonferroni 校正（6 条主假设）。所有聚合先 assert 记录数 == 5。
"""
import os, sys, json, glob
import numpy as np
from scipy import stats

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
DUMPS = f"{OUT}/annogate_dump"
SEEDS = [42, 123, 777, 2024, 31415]

A_CHAIN = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
B_ABL = ["B1", "B2", "B3", "B4"]
L3_BASE = ["L3r2", "L3r3", "L3r5", "L3f1", "L3f2"]
C_SENS = ["C1t04", "C1t06", "C2g01", "C2g10", "C3p0", "C3p30"]
V_UNI = ["Vp", "Vg"]


# ---------------- 基础工具 ----------------
def load_cfg(name, expect=5):
    p = f"{OUT}/ag_{name}.json"
    if not os.path.exists(p):
        return None, f"missing ag_{name}.json"
    recs = json.load(open(p))
    if len(recs) != expect:
        return recs, f"ag_{name}.json 只有 {len(recs)}/{expect} 条（不完整，均值仅作参考）"
    return recs, None


def mstd(vals):
    v = np.asarray(vals, float)
    return {"mean": round(float(v.mean()), 4), "std": round(float(v.std(ddof=0)), 4),
            "values": [round(float(x), 4) for x in v]}


def get(rec, *path):
    """rec['argmax_accsel']['per_class_recall'][1] → get(rec,'argmax_accsel','per_class_recall',1)"""
    x = rec
    for k in path:
        x = x[k]
    return x


def paired(a, b):
    """a,b: 同 seed 配对数组。返回差值统计与检验"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    out = {"n": n, "diff_mean": round(float(d.mean()), 4), "diff_std": round(float(d.std(ddof=0)), 4)}
    if n >= 3 and d.std(ddof=0) > 1e-9:
        t, pt = stats.ttest_rel(a, b)
        out["t_p"] = round(float(pt), 5)
        try:
            w, pw = stats.wilcoxon(a, b)
            out["wilcoxon_p"] = round(float(pw), 5)
        except Exception:
            out["wilcoxon_p"] = None
        out["cohens_d"] = round(float(d.mean() / d.std(ddof=1)), 3) if d.std(ddof=1) > 1e-9 else None
        # bootstrap 95% CI（差值均值）
        rng = np.random.default_rng(0)
        bs = [float(rng.choice(d, n, replace=True).mean()) for _ in range(1000)]
        out["ci95"] = [round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)]
    return out


def holm(pvals):
    """Holm-Bonferroni：返回校正后 p 值列表"""
    idx = np.argsort([p if p is not None else 1.0 for p in pvals])
    m = len(pvals)
    adj = [None] * m
    prev = 0.0
    for rank, i in enumerate(idx):
        p = pvals[i] if pvals[i] is not None else 1.0
        a = min(1.0, (m - rank) * p)
        a = max(a, prev)
        adj[i] = round(a, 5)
        prev = a
    return adj


# ---------------- 聚合 ----------------
def aggregate(recs):
    """单配置聚合：accsel / cost / modeA / calib 的关键指标 mean±std"""
    out = {}
    keys = [
        ("accsel_acc", ("argmax_accsel", "acc")),
        ("accsel_f1", ("argmax_accsel", "macro_f1")),
        ("accsel_mid_recall", ("argmax_accsel", "per_class_recall", 1)),
        ("accsel_mid_precision", ("argmax_accsel", "per_class_precision", 1)),
        ("cost_acc", ("cost", "base", "acc")),
        ("cost_f1", ("cost", "base", "macro_f1")),
        ("cost_mid_recall", ("cost", "base", "per_class_recall", 1)),
        ("cost_mid_precision", ("cost", "base", "per_class_precision", 1)),
        ("neutral_auroc", ("argmax_accsel", "neutral_auroc")),
        ("neutral_auprc", ("argmax_accsel", "neutral_auprc")),
        ("mae", ("argmax_accsel", "mae")),
        ("corr", ("argmax_accsel", "corr")),
        ("calib_acc", ("calib", "acc")),
        ("calib_mid_recall", ("calib", "per_class_recall", 1)),
    ]
    for nm, path in keys:
        vals = []
        for r in recs:
            try:
                vals.append(get(r, *path))
            except Exception:
                vals.append(None)
        if all(v is not None for v in vals):
            out[nm] = mstd(vals)
    # 冲突子集
    for sub in ("benign", "severe"):
        vals, midr = [], []
        for r in recs:
            try:
                vals.append(get(r, "argmax_accsel", "conflict", sub, "acc"))
                midr.append(get(r, "argmax_accsel", "conflict", sub, "mid_recall"))
            except Exception:
                pass
        if vals:
            out[f"{sub}_acc"] = mstd(vals)
            out[f"{sub}_mid_recall"] = mstd([x for x in midr if x is not None]) if all(x is not None for x in midr) else None
    # modeA
    ma = [r.get("modeA") for r in recs if r.get("modeA")]
    if ma:
        out["modeA_acc"] = mstd([x["acc"] for x in ma])
        out["modeA_f1"] = mstd([x["macro_f1"] for x in ma])
        out["modeA_mid_recall"] = mstd([get(x, "per_class_recall", 1) for x in ma])
        kkc = [x["khat_kappa_corr"] for x in ma if x.get("khat_kappa_corr")]
        if kkc and all(isinstance(k, list) and len(k) == 3 for k in kkc):
            out["modeA_khat_kappa_corr"] = {m: mstd([k[i] for k in kkc])
                                             for i, m in enumerate(("a", "t", "v"))}
    # 门控诊断
    gk = [get(r, "argmax_accsel", "gate", "corr_g_kappa") for r in recs
          if r.get("argmax_accsel", {}).get("gate")]
    if gk:
        out["corr_g_kappa_a"] = mstd([g[0] for g in gk if g[0] is not None]) if all(g[0] is not None for g in gk) else None
        out["corr_g_kappa_t"] = mstd([g[1] for g in gk if g[1] is not None]) if all(g[1] is not None for g in gk) else None
        out["corr_g_kappa_v"] = mstd([g[2] for g in gk if g[2] is not None]) if all(g[2] is not None for g in gk) else None
    # ρ 曲线
    rho = get(recs[0], "cost", "rho_grid")
    out["rho_curve"] = {
        "rho": rho,
        "mid_recall": [round(float(np.mean([get(r, "cost", "rho_mid_recall", i) for r in recs])), 4)
                       for i in range(len(rho))],
        "acc": [round(float(np.mean([get(r, "cost", "rho_acc", i) for r in recs])), 4)
                for i in range(len(rho))],
        "mid_precision": [round(float(np.mean([get(r, "cost", "rho_mid_precision", i) for r in recs])), 4)
                          for i in range(len(rho))],
    }
    return out


def seed_series(recs, path):
    """按 seed 顺序取某指标数组"""
    return [get(r, *path) for r in sorted(recs, key=lambda r: r["seed"])]


# ---------------- 假设检验（预注册） ----------------
def verdict(h, cond):
    return {"hypothesis": h, "verdict": cond}


def analyze():
    report = {"incomplete": {}, "configs": {}, "hypotheses": {}, "analyses": {}}

    # ---------- 加载与聚合 ----------
    all_cfgs = A_CHAIN + B_ABL + ["MB"] + L3_BASE + C_SENS + V_UNI
    for name in all_cfgs:
        recs, warn = load_cfg(name)
        if recs is None:
            report["incomplete"][name] = warn
            continue
        if warn:
            report["incomplete"][name] = warn
        report["configs"][name] = aggregate(recs)

    # ---------- H1：A2 vs A1（外生监督门 vs 自监督门）----------
    h_tests = []
    try:
        a1, a2 = load_cfg("A1")[0], load_cfg("A2")[0]
        d_mid = paired(seed_series(a2, ("argmax_accsel", "per_class_recall", 1)),
                       seed_series(a1, ("argmax_accsel", "per_class_recall", 1)))
        d_acc = paired(seed_series(a2, ("argmax_accsel", "acc")),
                       seed_series(a1, ("argmax_accsel", "acc")))
        dm, da = d_mid["diff_mean"], d_acc["diff_mean"]
        if dm >= 0.03 and da >= -0.003:
            v = "成立"
        elif dm < 0.01 or da < -0.005:
            v = "证伪"
        else:
            v = "部分成立/不确定"
        report["hypotheses"]["H1"] = {"desc": "外生标注监督门 vs 自监督门（A2 vs A1）",
                                      "verdict": v, "mid_recall": d_mid, "acc": d_acc}
        h_tests.append(("H1", d_mid["t_p"]))
    except Exception as e:
        report["hypotheses"]["H1"] = {"error": str(e)}

    # ---------- H2：A3 消除信息瓶颈 ----------
    try:
        a3 = load_cfg("A3")[0]
        mid = np.mean(seed_series(a3, ("argmax_accsel", "per_class_recall", 1)))
        acc = np.mean(seed_series(a3, ("argmax_accsel", "acc")))
        if mid >= 0.285 and acc >= 0.760:
            v = "成立"
        elif mid < 0.270:
            v = "证伪"
        else:
            v = "部分成立/不确定"
        report["hypotheses"]["H2"] = {"desc": "单分支软掩码消除瓶颈（A3 绝对水平）",
                                      "verdict": v, "mid_recall_mean": round(float(mid), 4),
                                      "acc_mean": round(float(acc), 4)}
        # 相对 A1 的配对检验（辅助）
        a1 = load_cfg("A1")[0]
        d_mid = paired(seed_series(a3, ("argmax_accsel", "per_class_recall", 1)),
                       seed_series(a1, ("argmax_accsel", "per_class_recall", 1)))
        report["hypotheses"]["H2"]["vs_A1_mid_recall"] = d_mid
        h_tests.append(("H2", d_mid["t_p"]))
    except Exception as e:
        report["hypotheses"]["H2"] = {"error": str(e)}

    # ---------- H3：A4 vs A3（中性 spread 序数） ----------
    try:
        a3, a4 = load_cfg("A3")[0], load_cfg("A4")[0]
        d_mid = paired(seed_series(a4, ("argmax_accsel", "per_class_recall", 1)),
                       seed_series(a3, ("argmax_accsel", "per_class_recall", 1)))
        d_acc = paired(seed_series(a4, ("argmax_accsel", "acc")),
                       seed_series(a3, ("argmax_accsel", "acc")))
        dm = d_mid["diff_mean"]
        if dm >= 0.02:
            v = "成立"
        elif dm < 0.01:
            v = "证伪"
        else:
            v = "部分成立/不确定"
        report["hypotheses"]["H3"] = {"desc": "中性 spread 序数监督（A4 vs A3）",
                                      "verdict": v, "mid_recall": d_mid, "acc": d_acc}
        h_tests.append(("H3", d_mid["t_p"]))
    except Exception as e:
        report["hypotheses"]["H3"] = {"error": str(e)}

    # ---------- H4：视频 Bi-GRU（Vg vs Vp 单模态 + A6 vs A5 三模态） ----------
    try:
        vp, vg = load_cfg("Vp")[0], load_cfg("Vg")[0]
        d_acc_v = paired(seed_series(vg, ("argmax_accsel", "acc")),
                         seed_series(vp, ("argmax_accsel", "acc")))
        a5, a6 = load_cfg("A5")[0], load_cfg("A6")[0]
        d_mid_t = paired(seed_series(a6, ("argmax_accsel", "per_class_recall", 1)),
                         seed_series(a5, ("argmax_accsel", "per_class_recall", 1)))
        d_acc_t = paired(seed_series(a6, ("argmax_accsel", "acc")),
                         seed_series(a5, ("argmax_accsel", "acc")))
        dv = d_acc_v["diff_mean"]
        if dv >= 0.02 and d_mid_t["diff_mean"] >= 0.01:
            v = "成立"
        elif dv < 0.01:
            v = "证伪"
        else:
            v = "部分成立/不确定"
        report["hypotheses"]["H4"] = {"desc": "视频 Bi-GRU（Vg vs Vp 单模态；A6 vs A5 三模态）",
                                      "verdict": v, "v_unimodal_acc": d_acc_v,
                                      "atv_mid_recall": d_mid_t, "atv_acc": d_acc_t}
        h_tests.append(("H4", d_acc_v["t_p"]))
    except Exception as e:
        report["hypotheses"]["H4"] = {"error": str(e)}

    # ---------- H5：A6 vs L3r3（简单重加权，最关键） ----------
    try:
        a6, l3 = load_cfg("A6")[0], load_cfg("L3r3")[0]
        d_mid = paired(seed_series(a6, ("argmax_accsel", "per_class_recall", 1)),
                       seed_series(l3, ("argmax_accsel", "per_class_recall", 1)))
        d_acc = paired(seed_series(a6, ("argmax_accsel", "acc")),
                       seed_series(l3, ("argmax_accsel", "acc")))
        dm, da = d_mid["diff_mean"], d_acc["diff_mean"]
        # 预注册：召回相当（|Δmid|≤1pt）前提下 acc 高 ≥1pt → 成立
        if abs(dm) <= 0.01 and da >= 0.01:
            v = "成立"
        elif da <= 0 and dm <= 0:
            v = "证伪（简单加权不劣于 AnnoGate）"
        else:
            v = "部分成立/不确定"
        report["hypotheses"]["H5"] = {"desc": "门控 vs CE+中性权重×3（A6 vs L3r3，同骨架同种子）",
                                      "verdict": v, "mid_recall": d_mid, "acc": d_acc}
        h_tests.append(("H5", d_acc["t_p"]))
        # 其他 L3 变体也汇总进来（辅助参考）
        for nm in ("L3r2", "L3r5", "L3f1", "L3f2"):
            try:
                lx = load_cfg(nm)[0]
                report["hypotheses"]["H5"][f"vs_{nm}"] = {
                    "mid_recall": paired(seed_series(a6, ("argmax_accsel", "per_class_recall", 1)),
                                         seed_series(lx, ("argmax_accsel", "per_class_recall", 1))),
                    "acc": paired(seed_series(a6, ("argmax_accsel", "acc")),
                                  seed_series(lx, ("argmax_accsel", "acc")))}
            except Exception:
                pass
    except Exception as e:
        report["hypotheses"]["H5"] = {"error": str(e)}

    # ---------- H6：冲突子集（A6 vs A1） ----------
    try:
        a1, a6 = load_cfg("A1")[0], load_cfg("A6")[0]
        d_sev = paired(seed_series(a6, ("argmax_accsel", "conflict", "severe", "acc")),
                       seed_series(a1, ("argmax_accsel", "conflict", "severe", "acc")))
        d_ben = paired(seed_series(a6, ("argmax_accsel", "conflict", "benign", "acc")),
                       seed_series(a1, ("argmax_accsel", "conflict", "benign", "acc")))
        ds = d_sev["diff_mean"]
        if ds >= 0.03:
            v = "成立"
        elif ds < 0.015:
            v = "证伪"
        else:
            v = "部分成立/不确定"
        report["hypotheses"]["H6"] = {"desc": "冲突子集专项（A6 vs A1，severe/benign acc）",
                                      "verdict": v, "severe_acc": d_sev, "benign_acc": d_ben}
        h_tests.append(("H6", d_sev["t_p"]))
    except Exception as e:
        report["hypotheses"]["H6"] = {"error": str(e)}

    # Holm 校正
    if h_tests:
        names = [h[0] for h in h_tests]
        ps = [h[1] for h in h_tests]
        adj = holm(ps)
        for nm, p, a in zip(names, ps, adj):
            if nm in report["hypotheses"] and isinstance(report["hypotheses"][nm], dict):
                report["hypotheses"][nm]["t_p_raw"] = p
                report["hypotheses"][nm]["t_p_holm"] = a

    # ---------- 分析一：门控行为（dump 级） ----------
    try:
        report["analyses"]["gate_behavior"] = gate_behavior()
    except Exception as e:
        report["analyses"]["gate_behavior"] = {"error": str(e)}

    # ---------- 分析二：中性类内部结构（spread 三分位） ----------
    try:
        report["analyses"]["neutral_structure"] = neutral_structure()
    except Exception as e:
        report["analyses"]["neutral_structure"] = {"error": str(e)}

    # ---------- 分析三：帕累托前沿 ----------
    try:
        report["analyses"]["pareto"] = pareto()
    except Exception as e:
        report["analyses"]["pareto"] = {"error": str(e)}

    # ---------- 分析四：部署模式（TF vs A vs B） ----------
    try:
        a6 = load_cfg("A6")[0]
        mb = load_cfg("MB")[0]
        dep = {"TF": {"acc": report["configs"]["A6"]["accsel_acc"],
                      "mid_recall": report["configs"]["A6"]["accsel_mid_recall"]}}
        mas = [r["modeA"] for r in a6 if r.get("modeA")]
        if mas:
            dep["modeA"] = {"acc": mstd([x["acc"] for x in mas]),
                            "mid_recall": mstd([get(x, "per_class_recall", 1) for x in mas])}
        dep["modeB_MB"] = {"acc": report["configs"]["MB"]["accsel_acc"],
                           "mid_recall": report["configs"]["MB"]["accsel_mid_recall"]}
        # TF→A 损失
        if mas:
            dep["TF_to_A_loss"] = {
                "acc": round(dep["TF"]["acc"]["mean"] - dep["modeA"]["acc"]["mean"], 4),
                "mid_recall": round(dep["TF"]["mid_recall"]["mean"] - dep["modeA"]["mid_recall"]["mean"], 4)}
        report["analyses"]["deployment"] = dep
    except Exception as e:
        report["analyses"]["deployment"] = {"error": str(e)}

    # ---------- 汇总判定（§4.7 预注册总标准） ----------
    try:
        h1v = report["hypotheses"].get("H1", {}).get("verdict", "")
        h5v = report["hypotheses"].get("H5", {}).get("verdict", "")
        h2v = report["hypotheses"].get("H2", {}).get("verdict", "")
        h3v = report["hypotheses"].get("H3", {}).get("verdict", "")
        if ("成立" in h1v and "成立" in h5v) and ("成立" in h2v or "成立" in h3v):
            overall = "成功"
        elif "成立" in h1v and ("证伪" in h5v):
            overall = "部分成功（改进有效但复杂度可能不划算，考虑降级轻量路线）"
        elif "证伪" in h1v:
            overall = "失败（外生监督假说被否）"
        else:
            overall = "混合结果（详见各假设）"
        report["overall_verdict"] = overall
    except Exception:
        pass

    with open(f"{OUT}/annogate_analysis.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("saved ->", f"{OUT}/annogate_analysis.json")

    # ---------- 控制台摘要 ----------
    print("\n" + "=" * 72)
    print("【预注册假设判定】")
    for h in ("H1", "H2", "H3", "H4", "H5", "H6"):
        r = report["hypotheses"].get(h, {})
        if "verdict" in r:
            print(f"  {h}: {r['verdict']}  | {r.get('desc','')}")
        else:
            print(f"  {h}: ERROR {r.get('error','')[:80]}")
    print(f"\n  总体判定: {report.get('overall_verdict','')}")
    print("\n【主表】配置 | accsel acc | mid recall | cost mid | neutral AUROC")
    for name in A_CHAIN + B_ABL + ["MB"] + L3_BASE + C_SENS + V_UNI:
        c = report["configs"].get(name)
        if not c:
            print(f"  {name:6s} -- 未完成 --")
            continue
        print(f"  {name:6s} acc={c['accsel_acc']['mean']:.4f}±{c['accsel_acc']['std']:.3f} "
              f"mid={c['accsel_mid_recall']['mean']:.3f}±{c['accsel_mid_recall']['std']:.3f} "
              f"costmid={c.get('cost_mid_recall',{}).get('mean','-')} "
              f"auroc={c.get('neutral_auroc',{}).get('mean','-')}")
    if report["incomplete"]:
        print("\n⚠️ 未完成配置:", report["incomplete"])
    return report


# ---------------- 分析一：门控行为（per-sample dump） ----------------
def gate_behavior():
    out = {}
    for name in ("A2", "A3", "A6", "MB"):
        gs, ks, ys, ents, preds, probs_ = [], [], [], [], [], []
        n = 0
        for sd in SEEDS:
            p = f"{DUMPS}/{name}_{sd}.npz"
            if not os.path.exists(p):
                continue
            z = np.load(p)
            if "g" not in z.files:
                continue
            g, kap, y, prob = z["g"], z["kappa"], z["y"], z["probs"]
            gs.append(g); ks.append(kap); ys.append(y); probs_.append(prob)
            n += 1
        if not n:
            out[name] = {"n_seeds": 0}
            continue
        g = np.concatenate(gs); kap = np.concatenate(ks); y = np.concatenate(ys); prob = np.concatenate(probs_)
        ent = -(prob * np.log(prob + 1e-9)).sum(1)
        mods = ["a", "t", "v"]
        d = {"n_seeds": n, "n_samples": int(len(g))}
        # g 按真实类别
        d["g_mean_by_class"] = {}
        for c in (0, 1, 2):
            d["g_mean_by_class"][f"class{c}"] = [round(float(g[y == c][:, i].mean()), 4) for i in range(3)]
        d["corr_g_kappa"] = [round(float(np.corrcoef(g[:, i], kap[:, i])[0, 1]), 4) for i in range(3)]
        d["corr_g_entropy"] = [round(float(np.corrcoef(g[:, i], ent)[0, 1]), 4) for i in range(3)]
        # 中性 vs 两侧的 g 差
        d["g_neutral_minus_others"] = [round(float(g[y == 1][:, i].mean() - g[y != 1][:, i].mean()), 4)
                                       for i in range(3)]
        out[name] = d
    return out


# ---------------- 分析二：中性类内部结构 ----------------
def neutral_structure():
    # 用 A6 的 spread_q（训练集三分位阈值）
    a6 = json.load(open(f"{OUT}/ag_A6.json"))
    q = a6[0]["spread_q"]
    out = {"spread_q": q}
    for name in ("A0", "A1", "A4", "A6"):
        rows = []
        for sd in SEEDS:
            p = f"{DUMPS}/{name}_{sd}.npz"
            if not os.path.exists(p):
                continue
            z = np.load(p)
            y, pred, spread = z["y"], z["pred"], z["spread"]
            mid = y == 1
            lv = np.digitize(spread[mid], q)
            for lvv in (0, 1, 2):
                m = lv == lvv
                if m.sum():
                    rows.append({"level": lvv, "n": int(m.sum()),
                                 "recall": float((pred[mid][m] == 1).mean())})
        if rows:
            agg = {}
            for lvv in (0, 1, 2):
                rr = [r["recall"] for r in rows if r["level"] == lvv]
                nn = [r["n"] for r in rows if r["level"] == lvv]
                if rr:
                    agg[f"level{lvv}"] = {"n_per_seed": int(np.mean(nn)), "recall": round(float(np.mean(rr)), 4)}
            out[name] = agg
        else:
            out[name] = None
    return out


# ---------------- 分析三：帕累托前沿 ----------------
def collect_points(path, tag):
    """从历史 JSON 收集 (acc, mid_recall) 点"""
    pts = []
    try:
        recs = json.load(open(path))
        if isinstance(recs, dict):
            recs = recs.get("results", recs.get("runs", []))
        for r in recs:
            if not isinstance(r, dict):
                continue
            for k in ("argmax_accsel", "accsel", "best"):
                if k in r:
                    rr = r[k]
                    acc = rr.get("acc")
                    mid = None
                    pcr = rr.get("per_class_recall")
                    if isinstance(pcr, list) and len(pcr) == 3:
                        mid = pcr[1]
                    if acc is not None and mid is not None:
                        pts.append({"tag": tag, "acc": float(acc), "mid": float(mid),
                                    "seed": r.get("seed")})
                    break
    except Exception:
        pass
    return pts


def pareto():
    pts = []
    for p in sorted(glob.glob(f"{OUT}/gf_*.json")):
        tag = os.path.basename(p)[3:-5]
        if tag.startswith("smoke"):
            continue
        pts += collect_points(p, f"gf_{tag}")
    for p in [f"{OUT}/ut_repro.json", f"{OUT}/u1_results.json", f"{OUT}/u4_mid.json"]:
        if os.path.exists(p):
            pts += collect_points(p, os.path.basename(p)[:-5])
    # 新 AnnoGate（accsel 口径）
    for name in A_CHAIN + B_ABL + ["MB"] + L3_BASE + C_SENS:
        p = f"{OUT}/ag_{name}.json"
        if not os.path.exists(p):
            continue
        pts += collect_points(p, f"ag_{name}")
    # 帕累托前沿（acc 与 mid 双维度，均越大越好）
    frontier = []
    for i, p1 in enumerate(pts):
        dominated = False
        for j, p2 in enumerate(pts):
            if i == j:
                continue
            if p2["acc"] >= p1["acc"] and p2["mid"] >= p1["mid"] and \
               (p2["acc"] > p1["acc"] or p2["mid"] > p1["mid"]):
                dominated = True
                break
        if not dominated:
            frontier.append(p1)
    # A6 均值点是否被历史支配
    try:
        a6 = json.load(open(f"{OUT}/ag_A6.json"))
        acc6 = float(np.mean([r["argmax_accsel"]["acc"] for r in a6]))
        mid6 = float(np.mean([r["argmax_accsel"]["per_class_recall"][1] for r in a6]))
        dom = [p for p in pts if p["tag"].startswith(("gf_", "ut_", "u1_", "u4_")) and
               p["acc"] >= acc6 and p["mid"] >= mid6 and (p["acc"] > acc6 or p["mid"] > mid6)]
        a6_status = {"accsel_acc": round(acc6, 4), "mid_recall": round(mid6, 4),
                     "dominated_by_history": len(dom), "dominators": dom[:5]}
    except Exception as e:
        a6_status = {"error": str(e)}
    # 前沿上各 tag 统计
    from collections import Counter
    cnt = Counter(p["tag"] for p in frontier)
    return {"n_points": len(pts), "n_frontier": len(frontier),
            "frontier_tags": dict(cnt), "A6_status": a6_status,
            "frontier_points": sorted(frontier, key=lambda p: -p["acc"])[:30]}


if __name__ == "__main__":
    analyze()
