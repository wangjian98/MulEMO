import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi

api = HfApi()
seen = {}
for kw in ["emotion", "M3ED", "UniMSE", "MER", "CAS", "MPED", "sentiment speech",
           "chinese", "mandarin", "SIMS", "speech emotion recognition", "IEMOCAP"]:
    try:
        for d in api.list_datasets(search=kw, limit=100):
            seen[d.id] = getattr(d, "downloads", 0)
    except Exception as e:
        print(f"ERR {kw}: {type(e).__name__} {str(e)[:80]}")

KEY = ["chinese", "mandarin", "cn", "zh", "sims", "m3ed", "mped", "cas", "umise",
       "chineseemotion", "emotion_chinese", "emotionchinese", "emotional"]
hits = [(k, v) for k, v in seen.items() if any(x in k.lower() for x in KEY)]
hits.sort(key=lambda x: -x[1])
print(f"\n=== 候选（总扫过 {len(seen)} 个数据集） ===")
for k, v in hits[:40]:
    print(f"  {v:>8}  {k}")

print("\n=== 名字里带 emotion 且下载量 > 200 ===")
for k, v in sorted(seen.items(), key=lambda x: -x[1]):
    if "emotion" in k.lower() and v > 200:
        print(f"  {v:>8}  {k}")
