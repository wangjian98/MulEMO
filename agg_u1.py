#!/usr/bin/env python3
"""汇总 U1 全网格结果 → emo_out/u1_summary.md（mean±std, 3 seeds）"""
import json, glob, os
import numpy as np

OUT = "/home/ubuntu/mulEMO/emo_out"
DECODES = ["argmax_accsel", "argmax_f1sel", "calib"]
NAME2FS = {"pho": "frames_pho(wav2vec2音素CTC,稠密392)",
           "orig": "frames(SenseVoice CTC top-32,vocab25055)"}

rows = []
for f in sorted(glob.glob(f"{OUT}/u1_res_*.json")):
    tag = os.path.basename(f)[len("u1_res_"):-len(".json")]
    name, mode = tag.split("_", 1)
    try:
        data = json.load(open(f, encoding="utf-8"))
    except Exception as e:
        print(f"SKIP {f}: {e}")
        continue
    for r in data:
        r["_fs"] = name
        r["_mode"] = mode
        rows.append(r)

print(f"loaded {len(rows)} runs from {len(set((r['_fs'], r['_mode']) for r in rows))} cells")

cells = {}
for r in rows:
    cells.setdefault((r["_fs"], r["_mode"], r["loss"]), []).append(r)

def agg(rs, dec):
    out = {}
    for k in ("acc", "macro_f1", "mae", "acc2", "acc3", "acc5"):
        v = np.array([x[dec][k] for x in rs], dtype=float)
        out[k] = (v.mean(), v.std(ddof=0) if len(v) > 1 else 0.0)
    rec = np.array([x[dec]["per_class_recall"] for x in rs], dtype=float)
    out["r0"] = (rec[:, 0].mean(), rec[:, 0].std(ddof=0))
    out["r1"] = (rec[:, 1].mean(), rec[:, 1].std(ddof=0))
    out["r2"] = (rec[:, 2].mean(), rec[:, 2].std(ddof=0))
    out["n"] = len(rs)
    return out

lines = []
A = lines.append
A("# U1 重建版 + 原实现语义源 全网格汇总 (3 seeds)")
A("")
A("解码口径: argmax_accsel(U1原口径) / argmax_f1sel(U4口径) / calib(valid拟合偏置)")
A("")

for fs in ("pho", "orig"):
    if not any(k[0] == fs for k in cells):
        continue
    A(f"## 语义源: {NAME2FS.get(fs, fs)}")
    A("")
    for dec in DECODES:
        A(f"### 口径 = {dec}")
        A("")
        A("| 变体 | loss | n | acc | macro_f1 | 中间类recall(1) | class0 | class2 | acc3 | acc5 | mae |")
        A("|---|---|---|---|---|---|---|---|---|---|---|")
        for mode in ("hemo", "ppg", "concat", "cma"):
            for loss in ("ce", "cw"):
                rs = cells.get((fs, mode, loss))
                if not rs:
                    A(f"| {mode} | {loss} | 0 | - | - | - | - | - | - | - | - |")
                    continue
                s = agg(rs, dec)
                A(f"| {mode} | {loss} | {s['n']} | {s['acc'][0]:.4f}±{s['acc'][1]:.4f} | "
                  f"{s['macro_f1'][0]:.4f}±{s['macro_f1'][1]:.4f} | {s['r1'][0]:.4f}±{s['r1'][1]:.4f} | "
                  f"{s['r0'][0]:.4f} | {s['r2'][0]:.4f} | {s['acc3'][0]:.4f}±{s['acc3'][1]:.4f} | "
                  f"{s['acc5'][0]:.4f}±{s['acc5'][1]:.4f} | {s['mae'][0]:.4f}±{s['mae'][1]:.4f} |")
        A("")

# 增量分析
A("## 增量（相对同语义源同 loss 的 hemo 基线，acc / macro_f1 / 中间类recall）")
A("")
for fs in ("pho", "orig"):
    if not any(k[0] == fs for k in cells):
        continue
    A(f"### {NAME2FS.get(fs, fs)}")
    A("")
    A("| 口径 | loss | 变体 | Δacc | Δmacro_f1 | Δ中间类recall |")
    A("|---|---|---|---|---|---|")
    for dec in DECODES:
        for loss in ("ce", "cw"):
            base = cells.get((fs, "hemo", loss))
            if not base:
                continue
            b = agg(base, dec)
            for mode in ("ppg", "concat", "cma"):
                rs = cells.get((fs, mode, loss))
                if not rs:
                    continue
                s = agg(rs, dec)
                A(f"| {dec} | {loss} | {mode} | {s['acc'][0]-b['acc'][0]:+.4f} | "
                  f"{s['macro_f1'][0]-b['macro_f1'][0]:+.4f} | {s['r1'][0]-b['r1'][0]:+.4f} |")
    A("")

A("## CMA 相对 concat 的增量（融合本身的价值）")
A("")
A("| 语义源 | 口径 | loss | Δacc | Δmacro_f1 | Δ中间类recall |")
A("|---|---|---|---|---|---|")
for fs in ("pho", "orig"):
    for dec in DECODES:
        for loss in ("ce", "cw"):
            c = cells.get((fs, "concat", loss)); m = cells.get((fs, "cma", loss))
            if not c or not m:
                continue
            sc, sm = agg(c, dec), agg(m, dec)
            A(f"| {fs} | {dec} | {loss} | {sm['acc'][0]-sc['acc'][0]:+.4f} | "
              f"{sm['macro_f1'][0]-sc['macro_f1'][0]:+.4f} | {sm['r1'][0]-sc['r1'][0]:+.4f} |")
A("")

A("## 各语义源全网格最优（按 macro_f1）")
A("")
for fs in ("pho", "orig"):
    best = []
    for (f_, mode, loss), rs in cells.items():
        if f_ != fs:
            continue
        for dec in DECODES:
            s = agg(rs, dec)
            best.append((s["macro_f1"][0], s["acc"][0], s["r1"][0], mode, loss, dec))
    best.sort(reverse=True)
    A(f"### {NAME2FS.get(fs, fs)}")
    A("")
    A("| macro_f1 | acc | 中间类recall | 变体 | loss | 口径 |")
    A("|---|---|---|---|---|---|")
    for b in best[:8]:
        A(f"| {b[0]:.4f} | {b[1]:.4f} | {b[2]:.4f} | {b[3]} | {b[4]} | {b[5]} |")
    A("")

txt = "\n".join(lines)
open(f"{OUT}/u1_summary.md", "w", encoding="utf-8").write(txt)
print(txt)
