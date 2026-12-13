"""v4_analysis.py — v4 审稿全部分析（C1/C4/M1/M5/M6/M7/M8/M9/M11/M18/C6）
输出: emo_out/v4_analysis.json + stdout 摘要"""
import json, glob, os
import numpy as np
import statistics as st
from collections import defaultdict

OUT = {}

def GM(s, key):
    for k in (key, 'argmax_' + key):
        if k in s:
            return s[k]
    return None
SEEDS10 = [42, 123, 777, 2024, 31415, 7, 13, 99, 2025, 888]

def load(f):
    return json.load(open(f'emo_out/{f}.json'))

def m(x): return round(st.mean(x), 4)
def sd(x): return round(st.stdev(x), 4) if len(x) > 1 else 0.0

# ============ C1: cost.base 5-seed 均值 + 帕累托核算 ============
focal = ['L3f1', 'fg05w1', 'fg05w2', 'fg05w3', 'fg10w2', 'fg10w3', 'fg15w1', 'fg15w2', 'fg15w3']
c1 = {}
for cfg in focal + ['st03w3', 'A0', 'st10w3']:
    d = load(f'ag_{cfg}')
    rows = []
    for s in d:
        cb = s['cost']['base']
        am = s['argmax_f1sel']
        rows.append(dict(
            cs_acc=cb['acc'], cs_midR=cb['per_class_recall'][1], cs_midP=cb['per_class_precision'][1],
            am_acc=am['acc'], am_midR=am['per_class_recall'][1]))
    c1[cfg] = dict(
        cs_acc=m([r['cs_acc'] for r in rows]), cs_midR=m([r['cs_midR'] for r in rows]),
        am_acc=m([r['am_acc'] for r in rows]), am_midR=m([r['am_midR'] for r in rows]),
        cs_acc_sd=sd([r['cs_acc'] for r in rows]), n=len(rows))
OUT['C1_cost_base'] = c1
# st03w3 cs 点对 9 个 focal cs 点的支配计数
st_pt = c1['st03w3']
dom_cnt, dom_list = 0, []
for cfg in focal:
    f = c1[cfg]
    if st_pt['cs_midR'] > f['cs_midR'] and st_pt['cs_acc'] >= f['cs_acc']:
        dom_cnt += 1; dom_list.append(cfg)
OUT['C1_domination'] = dict(st_cs=dict(acc=st_pt['cs_acc'], midR=st_pt['cs_midR']),
                             dominated_count=dom_cnt, dominated=dom_list,
                             L3f1_delta=dict(dacc=round(st_pt['cs_acc'] - c1['L3f1']['cs_acc'], 4),
                                             drecall=round(st_pt['cs_midR'] - c1['L3f1']['cs_midR'], 4)))
# 各 focal 在 cs 口径未被支配的原因（差多少 acc）
OUT['C1_focal_cs'] = {cfg: dict(cs_acc=c1[cfg]['cs_acc'], cs_midR=c1[cfg]['cs_midR']) for cfg in focal}

# ============ C4: τ×w 网格按验证集 f1sel 选型 ============
c4 = {}
for cfg in ['st03w0', 'st03w3', 'st06w0', 'st06w3', 'st10w0', 'st10w3']:
    d = load(f'ag_{cfg}')
    val_f1 = [max(h['v_f1'] for h in s['hist']) for s in d]
    am = [s['argmax_f1sel'] for s in d]
    c4[cfg] = dict(val_f1=m(val_f1), test_acc=m([a['acc'] for a in am]),
                   test_midR=m([a['per_class_recall'][1] for a in am]),
                   test_f1=m([a['macro_f1'] for a in am]))
best_val = max(c4, key=lambda k: c4[k]['val_f1'])
OUT['C4_val_selection'] = dict(grid=c4, val_selected=best_val, val_selected_test=c4[best_val])
# 官方口径: 用 st10w3off (5 seeds official) for test10w3; check off files
for cfg in ['st03w3', 'st10w3']:
    try:
        do = load(f'ag_{cfg}off')
        c4[cfg]['official'] = {k: m([s['argmax_f1sel'].get(k, 0) or 0 for s in do]) for k in
                               ['acc2', 'acc3', 'mae', 'corr']}
    except Exception as e:
        c4[cfg]['official'] = str(e)

# ============ M1: 全项目训练次数盘点 ============
counts = defaultdict(int)
for f in glob.glob('emo_out/ag_*.json'):
    name = os.path.basename(f)[3:-5]
    try:
        d = json.load(open(f))
        counts[name] = len(d) if isinstance(d, list) else 1
    except Exception:
        pass
for f in glob.glob('emo_out/badh_*.json') + glob.glob('emo_out/badh10_*.json'):
    name = os.path.basename(f)[:-5]
    if name in ('badh_analysis',):
        continue
    try:
        d = json.load(open(f))
        counts[name] = len(d) if isinstance(d, list) else 1
    except Exception:
        pass
badh_phase1 = sum(v for k, v in counts.items() if k.startswith('badh_badh_') and not k.endswith('_x5'))
badh_coarse = sum(v for k, v in counts.items() if k.startswith('badh_hs_'))
badh_fine = sum(v for k, v in counts.items() if k.startswith('badh_rp_') and not k.endswith('_x5'))
badh_x5 = sum(v for k, v in counts.items() if k.endswith('_x5') and k.startswith('badh_'))
ag_x5 = sum(v for k, v in counts.items() if k.endswith('_x5') and k.startswith('ag_'))
ag_off = sum(v for k, v in counts.items() if k.endswith('off'))
ag_matrix = sum(v for k, v in counts.items() if not k.endswith('_x5') and not k.endswith('off')
                and not k.endswith('r10') and not k.startswith('A0lr') and not k.startswith('A0bs')
                and not k.startswith('A0cs') and k != 'A0lr4r10')
d1 = sum(v for k, v in counts.items() if k in ('A0r10', 'st10w3r10', 'A0lr4r10'))
OUT['M1_runs'] = dict(badh_phase1=badh_phase1, badh_coarse=badh_coarse, badh_fine=badh_fine,
                      badh_x5=badh_x5, ag_x5_baseline=ag_x5, ag_official_rerun=ag_off,
                      ag_matrix_and_grid=ag_matrix, D1=d1,
                      total=badh_phase1 + badh_coarse + badh_fine + badh_x5 + ag_x5 + ag_off + ag_matrix + d1)

# ============ M5: θn val→test 迁移（软标签退化 vs BADH） ============
def thn_transfer(jsonfile, key='f1sel'):
    d = load(jsonfile)
    rows = []
    for s in d:
        blk = GM(s, key) or {}
        t = blk['thn']['constrained']
        v = t['val']; te = t.get('test', {})
        rows.append(dict(th_n=t['th_n'],
                         val_midR=v['per_class_recall'][1], test_midR=te.get('per_class_recall', [None]*3)[1],
                         test_neu_ratio=te.get('pred_neu_ratio'), test_acc=te.get('acc'),
                         val_negR=v['per_class_recall'][0], test_negR=te.get('per_class_recall', [None]*3)[0]))
    return dict(n=len(rows), th_n=m([r['th_n'] for r in rows]),
                val_midR=m([r['val_midR'] for r in rows]), test_midR=m([r['test_midR'] for r in rows]),
                test_neu_ratio=m([r['test_neu_ratio'] for r in rows]),
                val_negR=m([r['val_negR'] for r in rows]), test_negR=m([r['test_negR'] for r in rows]),
                test_acc=m([r['test_acc'] for r in rows]), rows=rows[:3])

OUT['M5_theta_transfer'] = dict(
    softlabel=thn_transfer('ag_st10w3r10'), A0=thn_transfer('ag_A0r10'),
    A0lr4=thn_transfer('ag_A0lr4r10'),
    badh_rp6o=thn_transfer('badh10_rp_025_0.15_0.6o'), badh_doc=thn_transfer('badh10_badh_doc'))

# ============ M6: θn 约束敏感性 0.70~0.90（rp6o, 10 seeds） ============
def sens(jsonfile, key='f1sel'):
    d = load(jsonfile)
    res = {c: [] for c in [0.70, 0.75, 0.80, 0.85, 0.90]}
    for s in d:
        t = GM(s, key)['thn']
        vc = t['val_curve']; pt = {c['th_n']: c['test'] for c in t['pareto_test']}
        for c in res:
            ok = [e for e in vc if e['val']['per_class_recall'][0] >= c - 1e-9]
            if not ok:
                res[c].append(None); continue
            best = max(ok, key=lambda e: e['val']['macro_f1'])
            te = pt.get(best['th_n'])
            res[c].append(dict(th_n=best['th_n'], acc=te['acc'], midR=te['per_class_recall'][1],
                               midP=te['per_class_precision'][1], negR=te['per_class_recall'][0],
                               neu_ratio=te['pred_neu_ratio'], mf1=te['macro_f1']))
    out = {}
    for c, rows in res.items():
        ok = [r for r in rows if r]
        if ok:
            out[c] = dict(feasible=len(ok), th_n=m([r['th_n'] for r in ok]),
                          acc=m([r['acc'] for r in ok]), midR=m([r['midR'] for r in ok]),
                          midP=m([r['midP'] for r in ok]), negR=m([r['negR'] for r in ok]),
                          neu_ratio=m([r['neu_ratio'] for r in ok]), mf1=m([r['mf1'] for r in ok]))
    return out
OUT['M6_theta_sensitivity_rp6o'] = sens('badh10_rp_025_0.15_0.6o')
OUT['M6_theta_sensitivity_doc'] = sens('badh10_badh_doc')

# ============ M7: valence 分箱转移矩阵（A0 vs st10w3, 10 seeds, accsel dump） ============
def binned_transition(prefix, bins):
    agg = defaultdict(lambda: np.zeros(3))  # bin -> [n_pred_neg, n_pred_neu, n_pred_pos]
    cnt = defaultdict(int)
    for seed in SEEDS10:
        d = np.load(f'emo_out/annogate_dump/{prefix}_{seed}.npz')
        y, pred, yv = d['y'], d['pred'], d['yv']
        for i in range(len(y)):
            v = abs(float(yv[i]))
            for lo, hi, nm in bins:
                if (v > lo or (lo == 0 and v >= 0)) and v <= hi:
                    agg[nm][pred[i]] += 1; cnt[nm] += 1
                    break
    return {nm: dict(n=cnt[nm], pred_neg=round(agg[nm][0] / cnt[nm], 4),
                     pred_neu=round(agg[nm][1] / cnt[nm], 4),
                     pred_pos=round(agg[nm][2] / cnt[nm], 4)) for nm in agg}
BINS = [(0.0, 0.0, 'v=0(纯中性)'), (0.0, 0.1, '(0,0.1]'), (0.1, 0.2, '(0.1,0.2]'),
        (0.2, 0.3, '(0.2,0.3]'), (0.3, 0.35, '(0.3,0.35]'), (0.35, 0.5, '(0.35,0.5]'),
        (0.5, 1.0, '(0.5,1.0]')]
t_a0 = binned_transition('A0r10', BINS)
t_st = binned_transition('st10w3r10', BINS)
OUT['M7_binned'] = dict(A0=t_a0, st10w3=t_st)
# 新增两极→中性的分箱分布（|v|>0.2 的两极样本被预测为中性）
for cfg, t in (('A0', t_a0), ('st10w3', t_st)):
    new_neu = {nm: t[nm]['pred_neu'] * t[nm]['n'] for nm in t if nm not in ('v=0(纯中性)', '(0,0.1]', '(0.1,0.2]')}
    tot = sum(new_neu.values())
    OUT.setdefault('M7_polar_to_neu', {})[cfg] = {k: round(v, 1) for k, v in new_neu.items()} | {'total': round(tot, 1)}

# ============ M8: 离散度三档中性召回（A0, 10 seeds, train 分位） ============
def spread_recall(prefix, jsonfile):
    d = load(jsonfile)
    q33, q67 = None, None
    for s in d:
        if 'spread_q' in s:
            q33, q67 = s['spread_q']; break
    tiers = {'low': [], 'mid': [], 'high': []}
    ns = {'low': 0, 'mid': 0, 'high': 0}
    for seed in SEEDS10:
        dd = np.load(f'emo_out/annogate_dump/{prefix}_{seed}.npz')
        y, pred, spr = dd['y'], dd['pred'], dd['spread']
        msk = y == 1
        if msk.sum() == 0: continue
        s_sel, p_sel = spr[msk], pred[msk]
        for tier, lo, hi in (('low', -1, q33), ('mid', q33, q67), ('high', q67, 99)):
            m = (s_sel > lo) & (s_sel <= hi)
            if m.sum():
                tiers[tier].append(float((p_sel[m] == 1).mean())); ns[tier] = int(m.sum())
    return dict(q=[q33, q67], n_per_tier=ns,
                recall={k: m(v) for k, v in tiers.items()},
                recall_sd={k: sd(v) for k, v in tiers.items()})
try:
    OUT['M8_spread_tiers_A0'] = spread_recall('A0r10', 'ag_A0r10')
    OUT['M8_spread_tiers_st10w3'] = spread_recall('st10w3r10', 'ag_st10w3r10')
except Exception as e:
    OUT['M8_spread_tiers_A0'] = str(e)

# ============ M9: 2×2 交互（A0/软标签 × accsel/f1sel 中性召回） ============
def midr(jsonfile, key):
    d = load(jsonfile)
    return [GM(s, key)['per_class_recall'][1] * 100 for s in d]
a0_ac, a0_f1 = midr('ag_A0r10', 'argmax_accsel'), midr('ag_A0r10', 'argmax_f1sel')
st_ac, st_f1 = midr('ag_st10w3r10', 'argmax_accsel'), midr('ag_st10w3r10', 'argmax_f1sel')
OUT['M9_2x2'] = dict(A0=dict(accsel=m(a0_ac), f1sel=m(a0_f1)),
                     soft=dict(accsel=m(st_ac), f1sel=m(st_f1)),
                     sel_effect_A0=round(m(a0_f1) - m(a0_ac), 2),
                     sel_effect_soft=round(m(st_f1) - m(st_ac), 2),
                     soft_effect_accsel=round(m(st_ac) - m(a0_ac), 2),
                     soft_effect_f1sel=round(m(st_f1) - m(a0_f1), 2),
                     interaction=round((m(st_ac) - m(a0_ac)) - (m(st_f1) - m(a0_f1)), 2))

# ============ M11: 中性→两极 误判比（A0 vs BADH, f1sel, 10 seeds） ============
def neu_to_polar(jsonfile, key='f1sel'):
    d = load(jsonfile)
    ng, np_ = 0, 0
    for s in d:
        cm = GM(s, key)['confusion']
        ng += cm[1][0]; np_ += cm[1][2]  # row=truth neu
    return dict(neu_to_neg=ng, neu_to_pos=np_, ratio=round(ng / max(1, np_), 3))
OUT['M11_neu_polar'] = dict(A0=neu_to_polar('ag_A0r10'), softlabel=neu_to_polar('ag_st10w3r10'),
                            badh_doc=neu_to_polar('badh10_badh_doc'), badh_rp6o=neu_to_polar('badh10_rp_025_0.15_0.6o'),
                            badh_single=neu_to_polar('badh10_badh_single'), badh_main=neu_to_polar('badh10_badh_main'))

# ============ M18/C6: 50ep 主配置与 accsel 行（10 seeds） ============
def full_row(jsonfile):
    d = load(jsonfile)
    out = {}
    for key in ('accsel', 'f1sel'):
        out[key] = dict(acc=m([GM(s, key)['acc'] for s in d]) * 100, mf1=m([GM(s, key)['macro_f1'] for s in d]) * 100,
                        midR=m([GM(s, key)['per_class_recall'][1] for s in d]) * 100,
                        midP=m([GM(s, key)['per_class_precision'][1] for s in d]) * 100,
                        negR=m([GM(s, key)['per_class_recall'][0] for s in d]) * 100)
        th = [GM(s, key).get('thn', {}).get('constrained', {}).get('test') for s in d if key == 'f1sel']
        th = [t for t in th if t]
        if th:
            out[key]['thn_test_acc'] = m([t['acc'] for t in th]) * 100
            out[key]['thn_test_midP'] = m([t['per_class_precision'][1] for t in th]) * 100
    s0 = d[0]
    out['config'] = dict(ep=s0['epochs'], bs=s0['batch'], lr=s0['lr'], head=s0.get('head'), bas=s0.get('bas_mode'))
    return out
for nm, f in [('badh_main50ep', 'badh10_badh_main'), ('badh_doc', 'badh10_badh_doc'),
              ('badh_rp3o', 'badh10_rp_025_0.10_0.3o'), ('badh_rp6o', 'badh10_rp_025_0.15_0.6o'),
              ('badh_single50ep', 'badh10_badh_single')]:
    OUT[f'M18_{nm}'] = full_row(f)

json.dump(OUT, open('emo_out/v4_analysis.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(OUT, indent=1, ensure_ascii=False))
