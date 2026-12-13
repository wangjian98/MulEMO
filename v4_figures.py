"""v4_figures.py — M13 三张主图: Pareto 前沿 / τ 权衡曲线 / 2×2 选择规则"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Noto Serif CJK SC', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import os
os.makedirs('docs/figs', exist_ok=True)

# ---- 图1 Pareto: 中性召回 vs 中性精确率（10 seeds 均值） ----
pts = {
    'A0 (accsel)': (26.7, 34.1, '#888888', 'o'),
    'A0 (f1sel)': (43.6, 29.2, '#888888', 's'),
    'A0 30ep (f1sel)': (45.6, 30.7, '#666666', 's'),
    '软标签 (accsel)': (56.8, 20.1, '#1f77b4', 'o'),
    '软标签 (f1sel)': (63.0, 19.6, '#1f77b4', 's'),
    'BADH doc (f1sel)': (44.9, 31.4, '#d62728', 's'),
    'BADH rp3o (f1sel)': (42.7, 30.8, '#d62728', '^'),
    'BADH rp6o (f1sel)': (42.3, 32.1, '#d62728', 'v'),
    'A0+θn': (31.5, 31.8, '#2ca02c', 'D'),
    'A0 30ep+θn': (39.0, 32.5, '#2ca02c', 'P'),
    'BADH doc+θn': (35.0, 34.2, '#9467bd', 'D'),
    'BADH rp3o+θn': (38.1, 33.7, '#9467bd', 'P'),
    'BADH rp6o+θn': (34.5, 37.5, '#9467bd', 'X'),
}
fig, ax = plt.subplots(figsize=(7.2, 5.0))
# 计算支配前沿
xy = np.array([(v[0], v[1]) for v in pts.values()])
names = list(pts.keys())
front = []
for i, (x, y) in enumerate(xy):
    dominated = any((xy[j][0] >= x and xy[j][1] >= y) and (xy[j][0] > x or xy[j][1] > y) for j in range(len(xy)))
    if not dominated:
        front.append(i)
fx, fy = xy[front][:, 0], xy[front][:, 1]
o = np.argsort(fx)
ax.plot(fx[o], fy[o], 'k--', lw=1, alpha=0.5, zorder=1, label='帕累托前沿')
for name, (x, y, c, mk) in pts.items():
    ax.scatter([x], [y], c=c, marker=mk, s=70, zorder=3)
    ax.annotate(name, (x, y), textcoords='offset points', xytext=(6, 4), fontsize=8.5)
ax.set_xlabel('中性召回 (%)')
ax.set_ylabel('中性精确率 (%)')
ax.set_title('中性召回–精确率 Pareto 前沿（CH-SIMS v2.0 test，10 种子均值）')
ax.set_xlim(20, 68)
ax.set_ylim(17, 40)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig('docs/figs/fig1_pareto.png', dpi=200)
plt.close(fig)

# ---- 图2 τ 权衡曲线（表 7 数据） ----
tau = [0.3, 0.6, 1.0]
fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
r_w0 = [0.283, 0.432, 0.511]
r_w3 = [0.500, 0.575, 0.585]
a_w0 = [76.56, 72.47, 70.41]
a_w3 = [72.94, 70.62, 69.21]
ax1.plot(tau, r_w0, 'o-', color='#1f77b4', label='中性召回 (w=0)')
ax1.plot(tau, r_w3, 's-', color='#d62728', label='中性召回 (w=3)')
ax1.plot([0.0], [0.238], '*', color='#1f77b4', ms=14, label='A0 中性召回')
ax1.set_xlabel('软标签温度 τ')
ax1.set_ylabel('中间类召回')
ax1.set_ylim(0.15, 0.65)
ax2 = ax1.twinx()
ax2.plot(tau, a_w0, 'o--', color='#aec7e8', label='acc (w=0)')
ax2.plot(tau, a_w3, 's--', color='#ff9896', label='acc (w=3)')
ax2.plot([0.0], [75.07], '*', color='#aec7e8', ms=14, label='A0 acc')
ax2.set_ylabel('整体准确率 (%)')
ax2.set_ylim(65, 80)
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc='center right', fontsize=8.5)
ax1.set_title('τ 权衡曲线：召回–准确率的可调两级权衡（5 种子均值；τ=0 为 A0 硬标签基线）')
ax1.grid(alpha=0.25)
fig.tight_layout()
fig.savefig('docs/figs/fig2_tau_tradeoff.png', dpi=200)
plt.close(fig)

# ---- 图3 2×2 选择规则 × 标签口径（M9） ----
fig, ax = plt.subplots(figsize=(7.2, 4.6))
configs = ['A0（硬标签）', '软标签 τ=1.0,w=3']
accsel_v = [26.7, 56.8]
f1sel_v = [43.6, 63.0]
x = np.arange(2)
w = 0.32
b1 = ax.bar(x - w / 2, accsel_v, w, label='accsel（按验证集准确率选 checkpoint）', color='#7f7f7f')
b2 = ax.bar(x + w / 2, f1sel_v, w, label='f1sel（按验证集 macro-F1 选 checkpoint）', color='#1f77b4')
for b in list(b1) + list(b2):
    ax.annotate(f'{b.get_height():.1f}', (b.get_x() + b.get_width() / 2, b.get_height()),
                textcoords='offset points', xytext=(0, 3), ha='center', fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(configs)
ax.set_ylabel('中性召回 (%)')
ax.set_ylim(0, 75)
ax.legend(loc='upper left', fontsize=9)
ax.annotate('', xy=(1 + w / 2, 63.0), xytext=(1 - w / 2, 56.8),
            arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.5))
ax.text(1.02, 60, '软标签效应 +6.2', color='#d62728', fontsize=9)
ax.annotate('', xy=(0 + w / 2, 43.6), xytext=(0 - w / 2, 26.7),
            arrowprops=dict(arrowstyle='->', color='#2ca02c', lw=1.5))
ax.text(-0.42, 36, '选择规则\n效应 +16.9', color='#2ca02c', fontsize=9)
ax.set_title('选择规则 × 标签口径 2×2：交互项 −10.7pt（两效应为替代而非叠加）\n'
             '（10 种子，argmax 口径；A0 与软标签同种子）')
ax.grid(axis='y', alpha=0.25)
fig.tight_layout()
fig.savefig('docs/figs/fig3_2x2.png', dpi=200)
plt.close(fig)
print('figures done:', os.listdir('docs/figs'))
