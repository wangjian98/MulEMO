#!/usr/bin/env python3
"""U1 修订版实验结果汇总：跨 seeds 求均值±std，三种解码口径同时报"""
import json, os, statistics as st, sys

OUT = "/home/ubuntu/mulEMO/emo_out"
GROUPS = [
    ("L48", "L48 单流（修订版基线）"),
    ("L36L48", "L36+L48 多层 concat"),
    ("L12L36L48", "L12+L36+L48 三层"),
    ("L48ppg", "L48 + 末层语义PPG concat"),
    ("L36L48ppg", "L36+L48 + 语义PPG concat"),
]


def agg(rows, dec, key):
    v = []
    for r in rows:
        if dec == "cls1":
            v.append(r["calib"]["per_class_recall"][1])
        elif key == "acc":
            v.append(r[dec]["acc"])
        else:
            v.append(r[dec]["macro_f1"])
    return st.mean(v), st.pstdev(v)


def main():
    for name, desc in GROUPS:
        p = f"{OUT}/u1v2_{name}.json"
        if not os.path.exists(p):
            print(f"### {name} ({desc}) -- 未产出 --\n")
            continue
        rows = json.load(open(p))
        print(f"### {name} — {desc}   (n_records={len(rows)})")
        for L in ["ce", "cw"]:
            g = [r for r in rows if r["loss"] == L]
            if not g:
                continue
            for dec, label in [("argmax_accsel", "acc选型"), ("argmax_f1sel", "f1选型"),
                               ("calib", "后验校准")]:
                a, asd = agg(g, dec, "acc")
                f, fsd = agg(g, dec, "f1")
                line = f"  {L:3s} {label:6s} n={len(g)}  acc={a:.4f}±{asd:.4f}  macro_f1={f:.4f}±{fsd:.4f}"
                if dec == "calib":
                    c1, _ = agg(g, "cls1", None)
                    line += f"  cls1_recall={c1:.4f}"
                print(line)
            # 逐 seed 明细（acc 选型）
            det = ", ".join(f"{r['argmax_accsel']['acc']:.4f}" for r in g)
            print(f"      逐seed acc(accsel): {det}")
        print()


if __name__ == "__main__":
    main()
