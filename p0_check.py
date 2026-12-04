#!/usr/bin/env python3
"""p0_check.py —— AnnoGate-Emo P0 前置核查（文档 §6 最高优先级）

核查内容：
 1. 三分类标签口径：label ↔ valence 阈值（文档假设 ±0.2，需核实实际）
 2. reg_M 与 jsonl valence 是否一致
 3. 单模态 valence（reg_A/T/V）语义与分布、11 点格点核实
 4. κ_m / δ_m / spread / ctype 在三个划分上的分布（H1/H3 物理基础）
 5. 中性样本的 spread 分布（风险二：若中位数 <0.2 则 H1/H3 前提不成立）
 6. 冲突子集（benign/severe, DCR 协议）规模
"""
import json
import numpy as np

BASE = "/home/ubuntu/mulEMO"
GF = f"{BASE}/data/gatefuse"

TAU = 0.2  # 文档默认 τ_δ

rows = {}
for split in ("train", "valid", "test"):
    z = np.load(f"{GF}/{split}.npz")
    rows[split] = {k: z[k] for k in z.files}

# ---------- 1. 标签口径 ----------
tr = rows["train"]
print("=" * 70)
print("【1】三分类标签口径核实")
for c in (0, 1, 2):
    m = tr["label"] == c
    v = tr["valence"][m]
    print(f"  label={c}: n={m.sum():4d}  valence范围[{v.min():+.2f},{v.max():+.2f}]  均值{v.mean():+.3f}")
print(f"  label↔valence 一致性（valence<=-0.1→0, |v|<0.1→1, v>=0.1→2）:",
      float((np.digitize(tr["valence"], [-0.1, 0.1]) == tr["label"]).mean()))
print(f"  reg_M 与 valence 最大差: {np.abs(tr['reg_M'] - tr['valence']).max():.6f}")

# ---------- 2. 单模态 valence 分布 ----------
print("\n【2】单模态 valence 分布（train）")
for k in ("reg_M", "reg_A", "reg_V", "reg_T"):
    v = tr[k]
    uniq = np.unique(np.round(v, 2))
    print(f"  {k}: range[{v.min():+.2f},{v.max():+.2f}] std={v.std():.3f} "
          f"唯一值数={len(uniq)} 样例前11个: {uniq[:11]}")

# 互相关
print("  相关系数矩阵 (M,A,V,T):")
M = np.stack([tr[k] for k in ("reg_M", "reg_A", "reg_V", "reg_T")])
C = np.corrcoef(M)
for i, name in enumerate(("M", "A", "V", "T")):
    print("   ", name, " ".join(f"{C[i,j]:+.3f}" for j in range(4)))

# ---------- 3. κ/δ/spread/ctype ----------
def kappa_stats(split, tau=TAU):
    r = rows[split]
    v = r["reg_M"].astype(np.float64)
    vm = {m: r[f"reg_{m.upper()}"].astype(np.float64) for m in ("a", "v", "t")}
    kap = {m: 1 - np.abs(vm[m] - v) / 2 for m in vm}
    delta = {m: np.abs(vm[m] - v) for m in vm}
    spread = np.maximum.reduce([vm["a"], vm["v"], vm["t"]]) - np.minimum.reduce([vm["a"], vm["v"], vm["t"]])
    maxd = np.maximum.reduce([delta["a"], delta["v"], delta["t"]])
    ctype = (np.stack([delta["a"], delta["v"], delta["t"]], 1) > tau).sum(1)
    return v, kap, delta, spread, maxd, ctype

print("\n【3】κ_m / δ_m / spread / ctype 分布（按划分）")
for split in ("train", "valid", "test"):
    v, kap, delta, spread, maxd, ctype = kappa_stats(split)
    n = len(v)
    print(f"\n  -- {split} (n={n}) --")
    for m in ("a", "v", "t"):
        k = kap[m]
        print(f"  κ_{m}: mean={k.mean():.3f} std={k.std():.3f} "
              f"分位[10%={np.quantile(k,.1):.3f} 50%={np.quantile(k,.5):.3f} 90%={np.quantile(k,.9):.3f}] "
              f"<0.7占比={(k<0.7).mean()*100:.1f}%")
    print(f"  spread: mean={spread.mean():.3f} std={spread.std():.3f} "
          f"分位[10%={np.quantile(spread,.1):.3f} 33%={np.quantile(spread,.33):.3f} "
          f"50%={np.quantile(spread,.5):.3f} 67%={np.quantile(spread,.67):.3f} 90%={np.quantile(spread,.9):.3f}]")
    print(f"  max δ: mean={maxd.mean():.3f}  >0.6占比={(maxd>0.6).mean()*100:.1f}%  (0,0.6]占比={((maxd>0)&(maxd<=0.6)).mean()*100:.1f}%  =0占比={(maxd==0).mean()*100:.1f}%")
    print(f"  ctype(τ={TAU}) 分布: " + " ".join(f"c{i}={(ctype==i).sum()}({(ctype==i).mean()*100:.1f}%)" for i in range(4)))

# ---------- 4. 中性样本 spread（风险二核查） ----------
print("\n【4】中性样本 spread 分布（H3 物理基础，风险二核查）")
v, kap, delta, spread, maxd, ctype = kappa_stats("train")
mid = rows["train"]["label"] == 1
print(f"  中性样本 n={mid.sum()}")
sp_mid = spread[mid]
print(f"  中性 spread: mean={sp_mid.mean():.3f} 中位数={np.median(sp_mid):.3f} "
      f"分位[10%={np.quantile(sp_mid,.1):.3f} 33%={np.quantile(sp_mid,.33):.3f} "
      f"50%={np.quantile(sp_mid,.5):.3f} 67%={np.quantile(sp_mid,.67):.3f} 90%={np.quantile(sp_mid,.9):.3f}]")
print(f"  非中性 spread 中位数: {np.median(spread[~mid]):.3f}")
print(f"  ⚠️ 风险二判定: 中性 spread 中位数 {'≥0.2 ✅ H1/H3 物理基础成立' if np.median(sp_mid)>=0.2 else '<0.2 ❌ 需重新审视方案'}")

# 中性样本的单模态 kappa 分布
print("  中性样本 κ_m 分布:")
for m in ("a", "v", "t"):
    k = kap[m][mid]
    print(f"    κ_{m}: mean={k.mean():.3f} std={k.std():.3f}")

# ---------- 5. 5-seed 检验功效复核（σ 用现有 ut_repro 的中间类召回 std） ----------
print("\n【5】冲突子集（DCR 协议）规模（按 max δ_m）")
for split in ("train", "valid", "test"):
    v, kap, delta, spread, maxd, ctype = kappa_stats(split)
    benign = (maxd > 0) & (maxd <= 0.6)
    severe = maxd > 0.6
    clean = maxd == 0
    print(f"  {split}: clean={clean.sum()}({clean.mean()*100:.0f}%) benign={benign.sum()}({benign.mean()*100:.0f}%) severe={severe.sum()}({severe.mean()*100:.0f}%)")

# ---------- 6. 测试集冲突子集上中性样本分布 ----------
v, kap, delta, spread, maxd, ctype = kappa_stats("test")
te_mid = rows["test"]["label"] == 1
print("\n【6】测试集：按 ctype 分组的样本数与中性占比")
for c in range(4):
    m = ctype == c
    if m.sum():
        print(f"  ctype={c}: n={m.sum()} 其中中性 {int((m & te_mid).sum())} ({(m & te_mid).mean()*100:.0f}%)")
sev = maxd > 0.6
print(f"  severe 子集内中性占比: {(sev & te_mid).mean()*100:.0f}% vs 全测试集 {te_mid.mean()*100:.0f}%")
print("\nP0 核查完成")
