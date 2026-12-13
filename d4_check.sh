#!/bin/bash
# d4_check.sh — v4 修订级联校验（C1/C2/C6/M1/M4/M5/M6/M7/M9 数字锚点 + 残留检查）
cd "$(dirname "$0")"
P=paper_softlabel_zh.md
fail=0
chk() {  # chk 名称 内容 → 命中=✓（残留检查类）；no() 未命中=✓
  if grep -qF "$2" "$P"; then echo "✅ $1"; else echo "❌ $1"; fail=1; fi
}
no() {
  if grep -qF "$2" "$P"; then echo "❌ $1 （残留: $(grep -oF "$2" "$P" | head -1)）"; fail=1; else echo "✅ $1 （无残留）"; fi
}

echo "== 1. C1 表 6 / 读法 3 =="
chk "表6 代价敏感 acc 列头" "代价敏感 acc"
chk "L3f1 cs acc 0.7132" "0.7132"
chk "fg10w3 cs acc 0.7352" "0.7352"
chk "读法3 cs-vs-cs 声明" "同为代价敏感口径的两两比较"
chk "L3f1 -0.1pt 复核句" "0.712 vs 0.713"
chk "另两个 -15.5~23.8pt" "15.5~23.8pt"

echo "== 2. C2/C3/C6 摘要与表格 =="
chk "摘要 A0 f1sel 真实增益" "相对同 checkpoint 规则的 A0 基线"
chk "摘要 消极未闭合" "收窄但未闭合"
chk "摘要 accsel 77.10" "77.10"
chk "表10a doc accsel 行" "BADH doc（accsel）"
chk "表10a rp6o accsel 行" "77.54"
chk "表10a 50ep 行" "BADH 50ep/16/lr1e-3（f1sel）"
chk "表10a single 行" "BADH single 50ep"
chk "A0 加粗限定注" "不可单独引用"
chk "发现4 未闭合" "尚未闭合"

echo "== 3. C4/M1 计数与选型 =="
chk "C4 表7 扫描声明" "超参扫描结果"
chk "C4 st03w0 数字" "73.07"
chk "选型口径段" "选型口径（C4 声明）"
chk "BADH 138 次" "138 次训练"
chk "总数 426" "426 次训练"
no "旧 92 次计数" "92 次"
no "旧 317 总数" "= 317 次"

echo "== 4. M4 表 11 Holm =="
chk "Holm 列头" "Holm-p"
chk "Holm 0.017" "0.017 ✓"
chk "Holm 未过说明" "11/17"

echo "== 5. M5/M6 表 10b/10c =="
chk "M5 同时清零" "验证集与测试集的中性预测**同时**接近清零"
chk "M6 表 10c" "表 10c θn 消极召回约束的敏感性"
chk "M6 0.85 行" "0.85 | 3/10"
chk "M6 0.90 不可行" "0.90 | 0/10"

echo "== 6. M7/M8 =="
chk "表 8b" "表 8b valence 分箱"
chk "远带 42%" "远带 |v|>0.5 约 667 条（42%）"
chk "累计口径注" "累计口径"
chk "M8 三档数字" "0.32/0.19/0.21"
chk "M8 方法" "q33=0.20、q67=0.40"

echo "== 7. M9/M10/M11 =="
chk "表 13 2×2" "表 13 选择规则"
chk "交互 -10.7" "交互 −10.7"
chk "M10 命名区分" "accsel 硬顶"
chk "M11 方向性" "291:239"

echo "== 8. M12/M15 参考文献 =="
chk "[25] Provost" "[25] Provost"
chk "[26] Lipton" "[26] Lipton"
chk "[27] Prati" "[27] Prati"
chk "[28] Matton" "[28] Matton"
chk "[33] I2-KAN" "[33] Xie"
chk "[34] InstMoE" "[34] Hu"
chk "[18] 全称" "Using Binary and Multiclass Classification"
chk "SemMSA NeurIPS 保留" "SemMSA: Latent Semantic"

echo "== 9. M13/M16/M17/P2 =="
chk "图 1 引用" "figs/fig2_tau_tradeoff.png"
chk "图 2 引用" "figs/fig1_pareto.png"
chk "图 3 引用" "figs/fig3_2x2.png"
chk "伦理段" "伦理与部署边界"
chk "M17 连续标注依赖" "对连续价量标注的依赖"
chk "P2-26 缓解" "缓解多模态情绪三分类"
chk "P2-33 数据可用性" "数据与代码可用性"
chk "P2-33 作者贡献" "作者贡献"
no "P2-29 时间戳" "23:23"
no "破解残留(标题外不应有)" "破解"

echo "== 10. M3 A0top10 =="
chk "A0top10 行" "A0 粗搜最优（lr3e-4/32/50ep/wd1e-2，f1sel）"
chk "A0top10 mf1 65.17" "65.17"
chk "M3 等预算结论" "对搜索预算敏感"
chk "计数 426" "426 次训练"
no "旧 416" "416 次训练"
no "占位残留" "A0TOP10_FILL"

echo
if [ $fail -eq 0 ]; then echo "D4 ALL CHECKS PASSED"; else echo "存在 ❌ 项"; fi
