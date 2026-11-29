#!/usr/bin/env python3
"""agg_ut.py —— 汇总 U-T 线矩阵结果"""
import json, glob, os, statistics as st

OUT = "/home/ubuntu/mulEMO/emo_out"
CFG = [("ut_textonly.json", "纯文本 (oracle 人工转写)"),
       ("ut_L48text.json", "L48 + 文本 (oracle)"),
       ("ut_L36L48text.json", "L36+L48 + 文本 (oracle)"),
       ("ut_L36L48textppg.json", "L36+L48 + 文本 + PPG (oracle)"),
       ("ut_textonly_asr.json", "纯文本 (SenseVoice ASR 真实转写)"),
       ("ut_L36L48text_asr.json", "L36+L48 + 文本 (SenseVoice ASR 真实转写)")]


def m(v):
    return round(st.mean(v), 4) if v else None


def sd(v):
    return round(st.pstdev(v), 4) if v else None


print("基线 U4（音频 L48 单流）: accsel acc 0.7076 / f1sel f1 0.5896 / calib cls1rec 0.4256\n")
for fn, name in CFG:
    p = os.path.join(OUT, fn)
    if not os.path.exists(p):
        print(f"=== {name}: 未完成")
        continue
    rows = json.load(open(p))
    print(f"=== {name}  (n={len(rows)}/6)")
    for loss in ["ce", "cw"]:
        rs = [r for r in rows if r["loss"] == loss]
        if not rs:
            continue
        acc = [r["argmax_accsel"]["acc"] for r in rs]
        f1s = [r["argmax_f1sel"]["macro_f1"] for r in rs]
        f1a = [r["argmax_accsel"]["macro_f1"] for r in rs]
        fa = [r["argmax_f1sel"]["acc"] for r in rs]
        ca = [r["calib"]["acc"] for r in rs]
        cf = [r["calib"]["macro_f1"] for r in rs]
        c1 = [r["calib"]["per_class_recall"][1] for r in rs]
        print(f"  {loss}: accsel acc {m(acc)}±{sd(acc)} f1 {m(f1a)} | "
              f"f1sel acc {m(fa)} f1 {m(f1s)}±{sd(f1s)} | "
              f"calib acc {m(ca)} f1 {m(cf)} cls1 {m(c1)}")
    print()

# 全局最优扫描
best = []
for p in glob.glob(os.path.join(OUT, "ut_*.json")):
    if "smoke" in p:
        continue
    for r in json.load(open(p)):
        best.append((os.path.basename(p), r["loss"], r["seed"],
                     r["argmax_accsel"]["acc"], r["argmax_f1sel"]["macro_f1"],
                     r["calib"]["macro_f1"], r["calib"]["per_class_recall"][1]))
if best:
    print("=== 单次最优 (accsel acc) ===")
    for b in sorted(best, key=lambda x: -x[3])[:5]:
        print(f"  {b[0]} {b[1]} s{b[2]}: accsel {b[3]:.4f} f1sel_f1 {b[4]:.4f} calib_f1 {b[5]:.4f} cls1 {b[6]:.4f}")
    print("=== 单次最优 (calib macro_f1) ===")
    for b in sorted(best, key=lambda x: -x[5])[:5]:
        print(f"  {b[0]} {b[1]} s{b[2]}: accsel {b[3]:.4f} f1sel_f1 {b[4]:.4f} calib_f1 {b[5]:.4f} cls1 {b[6]:.4f}")
