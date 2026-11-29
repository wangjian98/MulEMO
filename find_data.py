import inspect, json, urllib.request, urllib.parse

print("=== ModelScope HubApi.list_models 签名 ===")
try:
    from modelscope.hub.api import HubApi
    print(inspect.signature(HubApi.list_models))
    api = HubApi()
    for kw in ["emotion", "MPED", "CAS", "AISHELL", "chinese", "情感", "speech"]:
        try:
            ms = api.list_models(page_size=12, search=kw)
            print(f"--- MS {kw} ({len(ms)})")
            for m in ms[:12]:
                print("   ", m)
        except TypeError as e:
            print(f"--- MS {kw} 需要别的参数: {e}")
            break
        except Exception as e:
            print(f"--- MS {kw} ERR {type(e).__name__} {str(e)[:120]}")
except Exception as e:
    print("MS ERR", e)

print()
print("=== HF hub list_datasets (hf-mirror) ===")
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_XET"] = "1"
try:
    from huggingface_hub import HfApi
    api = HfApi()
    for kw in ["chinese emotion", "MPED", "CAS emotion", "mandarin speech emotion",
               "AISHELL", "chinese ser"]:
        try:
            ds = list(api.list_datasets(search=kw, limit=20))
            print(f"--- HF {kw} ({len(ds)})")
            for d in ds:
                print("   ", d.id, "| dl", getattr(d, "downloads", None))
        except Exception as e:
            print(f"--- HF {kw} ERR {type(e).__name__} {str(e)[:120]}")
except Exception as e:
    print("HF ERR", e)
