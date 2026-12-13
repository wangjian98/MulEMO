"""v4_m23_analysis.py — M2 单因素 + M3 等预算粗搜分析（训练完成后运行）"""
import json, glob, statistics as st

def m(x): return round(st.mean(x), 2)
def sd(x): return round(st.stdev(x), 2) if len(x) > 1 else 0.0
def load(f): return json.load(open(f'emo_out/{f}.json'))
def GM(s, key):
    for k in (key, 'argmax_' + key):
        if k in s: return s[k]

SEEDS10 = [42, 123, 777, 2024, 31415, 7, 13, 99, 2025, 888]

# ---- M2: 单因素（10 seeds） ----
out = {}
for nm in ['A0lrOnly', 'A0bsOnly']:
    d = load(f'ag_{nm}')
    out[nm] = dict(n=len(d))
    for key in ('accsel', 'f1sel'):
        blk = [GM(s, key) for s in d]
        out[nm][key] = dict(
            acc=m([b['acc'] * 100 for b in blk]), accsd=sd([b['acc'] * 100 for b in blk]),
            mf1=m([b['macro_f1'] * 100 for b in blk]),
            midR=m([b['per_class_recall'][1] * 100 for b in blk]),
            midP=m([b['per_class_precision'][1] * 100 for b in blk]),
            negR=m([b['per_class_recall'][0] * 100 for b in blk]))
# 对照基线
for nm in ['A0r10', 'A0lr4r10']:
    d = load(f'ag_{nm}')
    out[nm] = dict(n=len(d))
    for key in ('f1sel',):
        blk = [GM(s, key) for s in d]
        out[nm][key] = dict(
            acc=m([b['acc'] * 100 for b in blk]), mf1=m([b['macro_f1'] * 100 for b in blk]),
            midR=m([b['per_class_recall'][1] * 100 for b in blk]),
            midP=m([b['per_class_precision'][1] * 100 for b in blk]),
            negR=m([b['per_class_recall'][0] * 100 for b in blk]))

# 配对检验: 单因素 vs A0 (macro-F1, acc, f1sel)
from math import sqrt

def paired(a, b, label):
    '''a, b: per-seed value lists (same seeds)'''
    n = len(a)
    d_ = [x - y for x, y in zip(a, b)]
    mean_d = sum(d_) / n
    sd_d = sqrt(sum((x - mean_d) ** 2 for x in d_) / (n - 1))
    t = mean_d / (sd_d / sqrt(n)) if sd_d > 0 else 0
    return dict(label=label, delta=round(mean_d, 2), t=round(t, 2))

A0 = load('ag_A0r10')
pairs = {}
for nm in ['A0lrOnly', 'A0bsOnly', 'A0lr4r10']:
    d = load(f'ag_{nm}')
    seeds_d = [s['seed'] for s in d]
    a0_by = {s['seed']: s for s in A0}
    common = [sd_ for sd_ in seeds_d if sd_ in a0_by]
    if len(common) == len(d):
        a_ = [GM(s, 'f1sel')['macro_f1'] * 100 for s in d]
        b_ = [GM(a0_by[s['seed']], 'f1sel')['macro_f1'] * 100 for s in d]
        pairs[nm + '_mf1_vs_A0'] = paired(a_, b_, nm)
        a2 = [GM(s, 'f1sel')['acc'] * 100 for s in d]
        b2 = [GM(a0_by[s['seed']], 'f1sel')['acc'] * 100 for s in d]
        pairs[nm + '_acc_vs_A0'] = paired(a2, b2, nm)
out['M2_paired'] = pairs

# ---- M3: A0 粗搜排名（验证集约束工作点 macro-F1） ----
rank = []
for f in sorted(glob.glob('emo_out/ag_A0cs_*.json')):
    d = json.load(open(f))
    s = d[0]
    thn = GM(s, 'f1sel').get('thn', {}).get('constrained', {})
    v = thn.get('val', {})
    te = thn.get('test', {})
    name = f.split('ag_')[1][:-5]
    rank.append(dict(cfg=name, val_mf1=round((v.get('macro_f1') or 0) * 100, 2),
                     val_feasible=thn.get('feasible'),
                     th_n=thn.get('th_n'),
                     test_acc=round((te.get('acc') or 0) * 100, 2),
                     test_mf1=round((te.get('macro_f1') or 0) * 100, 2),
                     test_midR=round((te.get('per_class_recall') or [0, 0, 0])[1] * 100, 1),
                     test_midP=round((te.get('per_class_precision') or [0, 0, 0])[1] * 100, 1)))
rank.sort(key=lambda r: -(r['val_mf1'] if r['val_mf1'] else -1))
out['M3_rank'] = rank

json.dump(out, open('emo_out/v4_m23.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False)[:3500])
