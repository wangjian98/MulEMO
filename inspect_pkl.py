import pickle, numpy as np, sys, os

p = "/home/ubuntu/mulEMO/data/CHSims_unaligned_s.pkl"
print("loading", p, os.path.getsize(p) / 1e9, "GB", flush=True)
with open(p, "rb") as f:
    d = pickle.load(f)
print("top keys:", list(d.keys()), flush=True)
for split in d.keys():
    if not isinstance(d[split], dict):
        continue
    print(f"\n===== split={split} =====")
    for k, v in d[split].items():
        try:
            if isinstance(v, np.ndarray):
                print(f"  {k:22s} ndarray {v.shape} {v.dtype}")
            elif isinstance(v, list):
                print(f"  {k:22s} list len={len(v)} first={str(v[0])[:80]}")
            elif isinstance(v, dict):
                print(f"  {k:22s} dict keys={list(v.keys())[:8]}")
            else:
                print(f"  {k:22s} {type(v).__name__} {str(v)[:80]}")
        except Exception as e:
            print(f"  {k}: ERR {e}")
    # 标签取值范围
    for k in d[split].keys():
        if "label" in k.lower():
            v = np.asarray(d[split][k])
            if v.dtype.kind == "f":
                print(f"  >> {k}: min={v.min():.3f} max={v.max():.3f} mean={v.mean():.3f} std={v.std():.3f} n_unique={len(np.unique(v))}")
            else:
                print(f"  >> {k}: dtype={v.dtype} n_unique={len(np.unique(v))} vals={np.unique(v)[:10]}")
