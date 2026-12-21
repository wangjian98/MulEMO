#!/usr/bin/env python3
"""analyze_text_asr.py — 汇总 badh_ta_* 消融矩阵（王建 2026-12-21 指令）
输出：emo_out/ta_analysis.json + 控制台 markdown 对比表（5-seed mean±std + 配对差）"""
import json, numpy as np

OUT = "/home/ubuntu/mulEMO/emo_out"
NAMES = ["ta_gold", "ta_asr", "ta_goldasr", "ta_av", "ta_lp_av", "ta_lp_asr", "ta_lp_goldasr"]
DESC = {
    "ta_gold":      "gold文本语义 (bgeb)·基线",
    "ta_asr":       "ASR文本替换 (bgeb_asr)",
    "ta_goldasr":   "gold⊕ASR拼接 (bgebcat)",
    "ta_av":        "无文本 (a+v)",
    "ta_lp_av":     "语音概率lp + 无文本",
    "ta_lp_asr":    "语音概率lp + ASR文本",
    "ta_lp_goldasr":"语音概率lp + gold⊕ASR",
}
PCT_KEYS = ["acc", "mf1", "acc2", "acc3", "acc5", "f1b"]


def collect(name):
    rs = json.load(open(f"{OUT}/badh_{name}.json"))
    rows = []
    for r in rs:
        f1 = r["f1sel"]; off = f1.get("official") or {}
        rows.append({"seed": r["seed"],
                     "acc": f1["acc"], "mf1": f1["macro_f1"],
                     "neg_r": f1["per_class_recall"][0],
                     "mid_r": f1["per_class_recall"][1],
                     "pos_r": f1["per_class_recall"][2],
                     "acc2": off.get("acc2"), "acc3": off.get("acc3"),
                     "acc5": off.get("acc5"), "f1b": off.get("f1_bin"),
                     "mae": off.get("mae"), "corr": off.get("corr")})
    return rows


def main():
    data = {n: collect(n) for n in NAMES}
    json.dump(data, open(f"{OUT}/ta_analysis.json", "w"), ensure_ascii=False, indent=1)

    hdr = ["config", "Acc3cls", "MF1_3cls", "Acc-2", "Acc-3", "Acc-5", "F1_bin", "MAE", "Corr"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for n in NAMES:
        rows = data[n]

        def ms(k):
            v = [r[k] for r in rows if r[k] is not None]
            if not v:
                return "-"
            if k in PCT_KEYS:
                return f"{np.mean(v)*100:.2f}±{np.std(v)*100:.2f}"
            return f"{np.mean(v):.4f}±{np.std(v):.4f}"

        print(f"| {DESC[n]} | {ms('acc')} | {ms('mf1')} | {ms('acc2')} | {ms('acc3')} | {ms('acc5')} | {ms('f1b')} | {ms('mae')} | {ms('corr')} |")

    # 配对差（同种子）vs ta_gold
    base = {r["seed"]: r for r in data["ta_gold"]}
    print()
    print("| config | ΔMF1(pp) | ΔAcc2(pp) | seeds改善 MF1 | seeds改善 Acc2 |")
    print("|---|---|---|---|---|")
    for n in NAMES[1:]:
        dr = data[n]
        dm = [r["mf1"] - base[r["seed"]]["mf1"] for r in dr]
        da = [r["acc2"] - base[r["seed"]]["acc2"] for r in dr if r["acc2"] is not None]
        print(f"| {DESC[n]} | {np.mean(dm)*100:+.2f}±{np.std(dm)*100:.2f} | "
              f"{(np.mean(da)*100 if da else float('nan')):+.2f}±{(np.std(da)*100 if da else float('nan')):.2f} | "
              f"{sum(x>0 for x in dm)}/{len(dm)} | {sum(x>0 for x in da)}/{len(da)} |")


if __name__ == "__main__":
    main()
