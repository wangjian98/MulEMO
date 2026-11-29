import os, sys, json
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi

api = HfApi(endpoint="https://hf-mirror.com")
CACHE = "/home/ubuntu/mulEMO/models/hf/datasets"

# ---------- 1. CH-SIMS v2(u) Raw.zip 结构（remotezip 按需） ----------
try:
    from remotezip import RemoteZip
    url = "https://hf-mirror.com/datasets/tamb2203579/CH-SIMSv2/resolve/main/CH-SIMS%20v2(u)/Raw.zip"
    with RemoteZip(url) as z:
        names = z.namelist()
    print(f"=== CH-SIMS v2(u) Raw.zip: {len(names)} entries")
    for n in names[:25]:
        print("   ", n)
    import collections
    ext = collections.Counter(os.path.splitext(n)[1].lower() for n in names)
    print("   扩展名:", dict(ext.most_common(8)))
    dirs = collections.Counter("/".join(n.split("/")[:2]) for n in names)
    print("   顶层目录:", list(dirs.items())[:12])
    json.dump(names, open("/home/ubuntu/mulEMO/emo_out/raw_u_names.json", "w"))
except Exception as e:
    import traceback; traceback.print_exc()

# ---------- 2. CASIA 文件清单 + 下载 ----------
try:
    files = api.list_repo_files("BillyLin/CASIA_speech_emotion_recognition", repo_type="dataset")
    wavs = [f for f in files if f.endswith(".wav")]
    print(f"\n=== CASIA: {len(wavs)} wav")
    import collections
    print("   目录:", collections.Counter(f.split("/")[1] for f in wavs).most_common())
    ok = 0
    for i, f in enumerate(wavs):
        try:
            api.hf_hub_download("BillyLin/CASIA_speech_emotion_recognition", f,
                                repo_type="dataset", cache_dir=CACHE)
            ok += 1
        except Exception as e:
            print("   FAIL", f, str(e)[:80]); break
        if (i + 1) % 200 == 0:
            print(f"   {i+1}/{len(wavs)}", flush=True)
    print(f"   CASIA 下载完成 {ok}/{len(wavs)}")
except Exception as e:
    import traceback; traceback.print_exc()
