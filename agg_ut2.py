#!/usr/bin/env python3
"""agg_ut2.py —— 汇总阶段 C（LLM 特征 + 中间类专项）结果"""
import json, os, statistics as st

OUT = "/home/ubuntu/mulEMO/emo_out"
CFG = [
    ("ut_L36L48text.json", "U-T 基线: L36L48+文本(bge)"),
    ("ut2_text_base.json", "U-T 基线(同代码路径复跑)"),
    ("ut2_txfeat_only.json", "仅 文本轻量特征(无文本向量)"),
    ("ut2_text_txfeat.json", "U-T + 文本轻量特征(中间类专项)"),
    ("ut2_text_llm.json", "U-T + LLM 数值特征"),
    ("ut2_text_llmtxt.json", "U-T + LLM 线索文本向量"),
    ("ut2_text_distill.json", "U-T + LLM 软标签蒸馏"),
    ("ut2_text_llm_distill.json", "U-T + LLM 数值 + 蒸馏"),
]
BASE_ACC = 0.7076
BASE_F1 = 0.5896
BASE_C1 = 0.4256


def m(v):
    return round(st.mean(v), 4) if v else None


def sd(v):
    return round(st.pstdev(v), 4) if v else None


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
        fa = [r["argmax_f1sel"]["acc"] for r in rs]
        ca = [r["calib"]["acc"] for r in rs]
        cf = [r["calib"]["macro_f1"] for r in rs]
        c1 = [r["calib"]["per_class_recall"][1] for r in rs]
        print(f"  {loss}: accsel acc {m(acc)}±{sd(acc)} (vs {BASE_ACC}) | "
              f"f1sel acc {m(fa)} f1 {m(f1s)}±{sd(f1s)} (vs {BASE_F1}) | "
              f"calib acc {m(ca)} f1 {m(cf)} cls1 {m(c1)} (vs {BASE_C1})")
    print()
