import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi

api = HfApi()
CANDS = ["BillyLin/CASIA_speech_emotion_recognition",
         "tamb2203579/CH-SIMS", "tamb2203579/CH-SIMSv2",
         "UniDataPro/speech-emotion-recognition", "ellisbrown/SIMS-VSI"]
for rid in CANDS:
    print(f"\n=========== {rid}")
    try:
        info = api.dataset_info(rid, files_metadata=True)
        files = info.siblings or []
        tot = 0
        rows = []
        for f in files:
            sz = f.size or 0
            tot += sz
            rows.append((sz, f.rfilename))
        rows.sort(reverse=True)
        print(f"  文件数={len(files)}  总大小={tot/1e9:.2f} GB")
        for sz, fn in rows[:12]:
            print(f"    {sz/1e6:>10.2f} MB  {fn}")
        # 扩展名统计
        import collections
        ext = collections.Counter(os.path.splitext(r[1])[1].lower() for r in rows)
        print("  扩展名:", dict(ext.most_common(10)))
    except Exception as e:
        print("  ERR", type(e).__name__, str(e)[:150])
