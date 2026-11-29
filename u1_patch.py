#!/usr/bin/env python3
"""
把 train_u1.py 复制为 train_u1_v2.py，只做两处最小修复（其余逻辑逐字保留）：

修复 1（致命 bug）：--vocab 默认 32 → 改为 0 = 自动从数据推导（ids.max()+1）
  原因：重建版 dump_ppg.py 产出 392 维密 PPG（wav2vec2 音素 CTC），
        原实现 dump_frames.py 产出 top-32 稀疏 ids（SenseVoice CTC，vocab 25055）。
        两者 id 空间都远大于 32 → self.R[ids] 越界 → ppg/concat/cma 全部 CUDA assert 崩溃。

修复 2（内存）：_ppg_feat 增加 tile 快路径
  当 ids[t,k] == k（重建版 dump_ppg 的 tile(arange(V)) 形态）时，
  sum_k w_k * R[k] 等价于 w @ R，避免物化 (B,T,K,d) 巨张量（K=392 时单 batch 就 ~257MB）。
"""
import re, shutil, sys

SRC = "/home/ubuntu/mulEMO/train_u1.py"
DST = "/home/ubuntu/mulEMO/train_u1_v2.py"

shutil.copy(SRC, SRC + ".bak_20261025")
src = open(SRC, encoding="utf-8").read()

NEW_FN = '''    def _ppg_feat(self, ids, lp, mask):
        w = torch.softmax(lp, dim=-1)                    # (B,T,K)
        R = self.R.to(ids.device)
        if self._is_tile(ids):
            # ids[t,k] == k  →  sum_k w_k * R[k] 等价于 w @ R（省掉 (B,T,K,d) 巨张量）
            s = torch.einsum("btk,kd->btd", w, R)
        else:
            mx = int(ids.max())
            if mx >= R.shape[0]:
                raise ValueError(f"ppg id out of range: max={mx} vocab={R.shape[0]}")
            proj = R[ids]                                # (B,T,K,ppg_d)
            s = (proj * w.unsqueeze(-1)).sum(2)
        p = self.ppg_proj(s) * mask.unsqueeze(-1)
        return p

    def _is_tile(self, ids):
        K = ids.shape[-1]
        if K != self.R.shape[0]:
            return False
        ar = torch.arange(K, device=ids.device, dtype=ids.dtype)
        first = ids.reshape(-1, K)[0]
        if not torch.equal(first, ar):
            return False
        return bool(torch.equal(ids, first.expand_as(ids)))
'''

pat = re.compile(r"    def _ppg_feat\(self, ids, lp, mask\):\n(?:.*\n)*?        return p\n")
m = pat.search(src)
assert m, "FAIL: _ppg_feat 未找到"
src = src[:m.start()] + NEW_FN + src[m.end():]

old_v = 'ap.add_argument("--vocab", type=int, default=32)'
new_v = 'ap.add_argument("--vocab", type=int, default=0)'
assert old_v in src, "FAIL: --vocab 参数未找到"
src = src.replace(old_v, new_v)

anchor = '    print(f"loaded train={tr.n} valid={va.n} test={te.n} frames={args.frames}", flush=True)\n'
assert anchor in src, "FAIL: loaded 打印锚点未找到"
auto = anchor + '''    if args.vocab <= 0:
        mx = 0
        for sp in (tr, va, te):
            if sp.ids.size and sp.ids.shape[-1] > 1:
                mx = max(mx, int(sp.ids.max()))
        args.vocab = mx + 1
    print(f"vocab(auto)={args.vocab}", flush=True)
'''
src = src.replace(anchor, auto)

open(DST, "w", encoding="utf-8").write(src)
print("OK wrote", DST, "len", len(src))
