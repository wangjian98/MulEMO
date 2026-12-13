#!/bin/bash
# d5_check.sh — v5 修订级联校验
cd "$(dirname "$0")"
P=paper_softlabel_zh.md
fail=0
chk() { if grep -qF "$2" "$P"; then echo "✅ $1"; else echo "❌ $1"; fail=1; fi; }
no() { if grep -qF "$2" "$P"; then echo "❌ $1 （残留）"; fail=1; else echo "✅ $1 （无残留）"; fi; }

echo "== 1. D1 A0lrOnly 进摘要/贡献5/§8 =="
chk "摘要 A0lrOnly 声明" "相对该只改学习率的基线（65.64/50.0）"
chk "摘要 −0.26" "65.38，−0.26pt 不显著"
chk "摘要低学习率句" "低学习率（1e-3→1e-4）单独即贡献 +2.13pt"
chk "摘要官方口径卖点" "官方口径序数质量（MAE −0.024、Corr +0.018"
chk "摘要 Holm 标注" "方向一致但 Holm 后未达显著"
chk "贡献5 A0lrOnly" "以只改学习率的单头基线 A0lrOnly"
chk "§8 −0.26/−5.1" "中性召回 −5.1pt"

echo "== 2. D4 表 9 双口径 =="
chk "表9 验证集选型行" "st τ=0.3 w=0（验证集选型）"
chk "表9 81.74" "81.74"
chk "表9 f1sel 对照行" "f1sel 对照行"
chk "摘要 81.74 句" "验证集选型配置 81.74"
chk "§6.7 分口径读法" "读法（分口径）"
chk "§6.7 不可无偏结论" "不可作为无偏结论"

echo "== 3. D5/D3/N4 =="
chk "基线选择声明" "基线选择声明"
chk "主基线 A0lrOnly" "主基线为 A0lrOnly"
chk "表10c 口径差注" "10 种子均值，其中 1 个不可行种子按 θn=0.5"
chk "0.85 仅3种子" "仅 3/10 种子可行（该行均值为 3 种子均值"
chk "N4 摘要必要性" "部署必需件，而非性能增量"
chk "N4 §6.8 开头" "先说明其设计必要性"

echo "== 4. D2/N2 Holm =="
chk "Holm 0.069" "0.069 ✗"
chk "Holm 0.047" "0.047 ✗"
chk "贡献1 Holm" "Holm 校正后不显著、方向一致"
chk "可靠性分级表" "发现可靠性分级"

echo "== 5. 5.2/N3/N5 =="
chk "低学习率小节" "低学习率是免费的帕累托改进"
chk "低学习率超架构" "已超过本文全部架构工作的净增益"
chk "N3 A0top10 MAE" "MAE 0.2980 / Corr 0.7478 明显差于"
chk "图4 架构" "figs/fig4_badh_arch.png"
chk "图5 BAS" "figs/fig5_bas_curves.png"
chk "图1 文件名统一" "figs/fig1_tau_tradeoff.png"
chk "图2 文件名统一" "figs/fig2_pareto.png"

echo "== 6. N1/N6/N7/N9/N10 =="
chk "附录B 45 个" "45 个训练产物文件"
chk "BADH 相关矩阵" "BADH 相关矩阵（2026-12-08）**：共 138 次训练（含 10 次基线同种子加固）"
chk "[35] Musaev" "[35] Musaev"
chk "[36] Ghennani" "[36] Ghennani"
chk "§6.9 [35][36]" "泄漏无关的验证协议下选取 [35]"
chk "N7a 推演" "两条主要结论的幅度都需重估"
chk "N7b 标题" "中高离散度无差异"
chk "N7c 口径注" "口径注：软标签 24.8% 为 accsel 口径"
chk "N10 性能配置" "性能配置"
chk "N10 严格隔离" "严格隔离配置"
chk "[9] NeurIPS 2026" "NeurIPS 2026"
chk "N12 5种子" "（5 种子口径）"
chk "6.3 前提前移" "本文方法的前提是数据集提供连续价量标注"

echo "== 7. 计数与残留 =="
chk "总数 431" "431 次"
no "旧 426" "426 次"
no "摘要 1300 字版本(供核对)" "外生监督假说被系统性证伪"
chk "N7c 19.6 vs 17.7 公平对比" "BADH 19.6% vs A0+θn 17.7%"

echo
if [ $fail -eq 0 ]; then echo "D5 ALL CHECKS PASSED"; else echo "存在 ❌ 项"; fi
