import json
import numpy as np
from scipy import stats

OUT = "/home/ubuntu/mulEMO/emo_out"
SEEDS = [42, 123, 777, 2024, 31415, 7, 13, 99, 2025, 888]


def load(fn):
    j = json.load(open(f"{OUT}/{fn}"))
    by = {r["seed"]: r for r in j}
    return [by.get(s) for s in SEEDS]


RP6 = load("badh10_rp_025_0.15_0.6o.json")
A0L = load("ag_A0lr4r10.json")
DOC = load("badh10_badh_doc.json")


def t(a, b, tag):
    a = np.array(a, float)
    b = np.array(b, float)
    d = a - b
    print(f"{tag}: Δ={d.mean():+.4f}  t_p={stats.ttest_rel(a, b).pvalue:.4f}  wil_p={stats.wilcoxon(a, b).pvalue:.4f}")


# 表 10b 的对照基准是 A0lr4+θn 的 f1sel 行
b_midP = [r["argmax_f1sel"]["thn"]["constrained"]["test"]["per_class_precision"][1] for r in A0L if r]
b_acc = [r["argmax_f1sel"]["thn"]["constrained"]["test"]["acc"] for r in A0L if r]
a_midP = [r["f1sel"]["thn"]["constrained"]["test"]["per_class_precision"][1] for r in RP6 if r]
a_acc = [r["f1sel"]["thn"]["constrained"]["test"]["acc"] for r in RP6 if r]
d_acc = [r["f1sel"]["thn"]["constrained"]["test"]["acc"] for r in DOC if r]
t(a_midP, b_midP, "rp6o+θn vs A0lr4+θn(f1sel) midP")
t(a_acc, b_acc, "rp6o+θn vs A0lr4+θn(f1sel) acc")
t(d_acc, b_acc, "doc+θn  vs A0lr4+θn(f1sel) acc")
