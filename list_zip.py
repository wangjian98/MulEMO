import json, os, collections
from remotezip import RemoteZip

url = "https://hf-mirror.com/datasets/tamb2203579/CH-SIMSv2/resolve/main/CH-SIMS%20v2(u)/Raw.zip"
print("listing", flush=True)
with RemoteZip(url) as z:
    infos = z.infolist()
names = [i.filename for i in infos]
print(f"=== entries: {len(names)}", flush=True)
for n in names[:30]:
    print("   ", n, flush=True)
ext = collections.Counter(os.path.splitext(n)[1].lower() for n in names)
print("ext:", dict(ext.most_common(10)), flush=True)
dirs = collections.Counter("/".join(n.split("/")[:2]) for n in names)
print("top dirs:", list(dirs.items())[:15], flush=True)
json.dump(names, open("/home/ubuntu/mulEMO/emo_out/raw_u_names.json", "w"))
print("saved", flush=True)
