#!/bin/bash
# d6_check.sh — v6 Minor Revision 级联校验
cd "$(dirname "$0")"
if [ -f paper_softlabel_zh.md ]; then P=paper_softlabel_zh.md; elif [ -f docs/paper_softlabel_zh.md ]; then P=docs/paper_softlabel_zh.md; else echo 'paper not found'; exit 1; fi
fail=0
chk() { if grep -qF "$2" "$P"; then echo "✅ $1"; else echo "❌ $1"; fail=1; fi; }
no() { if grep -qF "$2" "$P"; then echo "❌ $1 （残留）"; fail=1; else echo "✅ $1 （无残留）"; fi; }

echo "== 1. P0-1 参考文献 =="
chk "[25] 在文献列表（[24] 之后）" "mulEMO/docs/SoftLabel-Emo_改进模型_BADH_20261208.md

[25] Provost"
no "正文残留 [25] Provost（§6.8 之前不应有）" "结论之上，我们按《SoftLabel-Emo_改进模型_BADH_20261208.md》[24] 的设计实现了 BADH（方法详见 §4.5，数据/特征/编码器与 A0 完全一致、变量隔离）。实验分三批"

echo "== 2. P0-2 表格补行 =="
chk "表10a A0lrOnly 行" "A0lrOnly（只改 lr=1e-4，f1sel）ᵉ"
chk "表10a 注e" "注 e（A0lrOnly 行）"
chk "表10b A0lrOnly+θn" "A0lrOnly+θn ᵉ"
chk "表10b A0top10+θn" "A0top10+θn（粗搜最优）"
chk "L415 点名基线" "vs A0lrOnly+θn 75.36"
chk "基线声明 Acc-5 修正" "Acc-5 59.66 vs 53.72（+5.9）"
no "旧 Acc-5 +4.4" "Acc-5 +4.4"

echo "== 3. P0-3 三处措辞 =="
chk "六行全列超越" "六行全列超越；验证集选型行（st03w0）在 Acc-2/Acc-3/F1/Corr 四项超越"
chk "Acc-5 落后 3.26pt" "Acc-5 落后 3.26pt（52.79 vs 56.05）"
chk "§6.7 MAE 略差" "MAE 0.2913 略差于 0.2905"
chk "§8 双口径" "上界口径**（测试集扫描最优 st10w3，Acc-2 83.01 / Corr 0.7719）超过"
no "旧 §8 (iii)" "（iii）官方连续口径上超过 MMSA 13 个公开模型的按列最优与数据集官方基线 AV-MC 监督版（Acc-2 83.01 / F1 83.01"

echo "== 4. P1-1 Holm =="
chk "r16 0.094" "0.047 | 0.0488 | 0.094 ✗"
chk "r17 0.050" "0.050 | 0.0371 | 0.050 ✗"
chk "附录C Holm 表" "附录 C：表 11 的 Holm 校正排序"
chk "16行解释" "单独看 raw p 会误以为显著"

echo "== 5. P1-2/3/4/5 =="
chk "doc accsel std" "62.27±3.42"
chk "rp6o accsel std" "62.44±2.70"
chk "注a 两行" "注 a（accsel 行；该两行非主结果行，各项 std 已补齐如上）"
no "旧注a 四行" "该四行非主结果行"
chk "图1 架构" "figs/fig1_badh_arch.png"
chk "图2 BAS" "figs/fig2_bas_curves.png"
chk "图3 τ" "figs/fig3_tau_tradeoff.png"
chk "图4 Pareto" "figs/fig4_pareto.png"
chk "图5 2x2" "figs/fig5_2x2.png"
no "旧图文件名 fig4_badh_arch" "fig4_badh_arch.png"
no "旧图文件名 fig5_bas_curves" "fig5_bas_curves.png"
chk "附录B 图清单" "图 1~2（BADH 架构 / BAS 软化曲线）"
chk "贡献6 引用" "（证实贡献 6 的诊断假说）"
no "悬空引用" "§1.2 假设 4"

echo "== 6. P2 与采纳 =="
chk "经典锚点句" "剔除经典与内部工具文献后，2023 年及以后占 95%"
chk "[18] 框架名注" "该文定义并命名其框架为 HierSentNet，见原文摘要"
chk "表11a 口径注" "末列 Δ 为逐种子配对差均值"
chk "epoch/wd 联合" "联合效应近似为零（残差 −0.01"
chk "表9 checkpoint" "该行报告 accsel checkpoint 的官方口径"
chk "§6.8 洞察" "任何“软化模型 + 约束阈值部署”的组合都可能踩到同一个坑"
chk "§7 θn 上限" "θn 协议的部署上限"
chk "硬顶降档" "| 中 | 8 配置全部 ≤0.26（5 种子）；"
chk "θn 降档" "仅在 acc 与消极R 上成立"

echo "== 7. 残留总检 =="
chk "总数 431" "431 次"
chk "图序按出现顺序" "图 5 张（BADH 架构 / BAS 软化曲线 / τ 权衡曲线 / Pareto 前沿 / 2×2 交互，按出现顺序编号）"

echo
if [ $fail -eq 0 ]; then echo "D6 ALL CHECKS PASSED"; else echo "存在 ❌ 项"; fi
