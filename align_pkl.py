import pickle, json, collections

d = pickle.load(open("/home/ubuntu/mulEMO/data/CHSims_unaligned_s.pkl", "rb"))
ours = {}
for l in open("/home/ubuntu/mulEMO/data/u1_dataset.jsonl", encoding="utf-8"):
    r = json.loads(l)
    ours[r["uid"]] = r
key2uid = {}
for u, r in ours.items():
    key2uid[(r["clip"], r["utt"])] = u
    key2uid[r["id"]] = u

for sp in ["train", "valid", "test"]:
    ids = d[sp]["id"]
    ann = d[sp]["annotations"]
    rt = d[sp]["raw_text"]
    print(f"=== {sp} n={len(ids)}")
    print("  id[:3] =", list(ids[:3]))
    print("  annotations[:3] =", list(ann[:3]))
    print("  raw_text[:2] =", list(rt[:2]))
    print("  ann分布 =", dict(collections.Counter(ann.tolist())))
    hit = 0
    for i in ids:
        parts = str(i).split("_")
        if len(parts) >= 2:
            k = (parts[0], parts[1])
            if k in key2uid:
                hit += 1
        elif str(i) in key2uid:
            hit += 1
    print(f"  按 clip_utt 匹配到我们 uid 的条数: {hit}/{len(ids)}")
    # 文本是否与我们 dataset 的 text 一致
    s = str(ids[0])
    parts = s.split("_")
    u = key2uid.get((parts[0], parts[1])) if len(parts) >= 2 else key2uid.get(s)
    if u:
        print(f"  对齐样例: pkl_id={s} → uid={u}")
        print(f"    pkl raw_text = {rt[0]!r}")
        print(f"    我们 text    = {ours[u]['text']!r}")
        print(f"    pkl ann={ann[0]!r}  我们 label={ours[u]['label']} ann={ours[u]['ann']!r} valence={ours[u]['valence']}")
