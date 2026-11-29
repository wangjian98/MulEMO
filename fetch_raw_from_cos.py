#!/usr/bin/env python3
"""mulEMO raw/Raw ← COS 归档回补脚本
用途：本地原始视频已归档到 COS，需要时一键拉回原路径。
用法: /home/ubuntu/mulEMO/.venv/bin/python /home/ubuntu/mulEMO/fetch_raw_from_cos.py [--yes]
⚠️ 2026-11-29 起 .venv 已删、qcloud_cos SDK 无法安装 → 改用:
   cd /home/ubuntu/mulEMO && ./venv_u1/bin/coscmd download -r mulEMO/raw/Raw/ data/raw/Raw/
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from qcloud_cos import CosConfig, CosS3Client

# 凭证从环境变量或 600 权限的 .cos_creds 读取，避免明文散落
_cred = {}
with open("/home/ubuntu/mulEMO/.cos_creds") as _f:
    for _line in _f:
        if "=" in _line:
            k, v = _line.strip().split("=", 1)
            _cred[k] = v
SECRET_ID = os.getenv("COS_SECRET_ID", _cred["COS_SECRET_ID"])
SECRET_KEY = os.getenv("COS_SECRET_KEY", _cred["COS_SECRET_KEY"])
REGION = os.getenv("COS_REGION", _cred["COS_REGION"])
BUCKET = os.getenv("COS_BUCKET", _cred["COS_BUCKET"])
PREFIX = "mulEMO/raw/Raw"
ROOT = "/home/ubuntu/mulEMO/data/raw/Raw"

cfg = CosConfig(Region=REGION, SecretId=SECRET_ID, SecretKey=SECRET_KEY, Token=None)
cli = CosS3Client(cfg)

def dl(key):
    rel = os.path.relpath(key, PREFIX)
    dst = os.path.join(ROOT, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return ("skip", rel, 0)
    tmp = dst + ".part"
    cli.get_object(Bucket=BUCKET, Key=key, LocalPath=tmp)
    os.replace(tmp, dst)
    return ("ok", rel, os.path.getsize(dst))

if "--yes" not in sys.argv:
    print(f"将把 cos://{BUCKET}/{PREFIX}/ 的全部对象下载回 {ROOT}")
    print("确认请加 --yes 参数")
    sys.exit(1)

keys = []
marker = ""
while True:
    r = cli.list_objects(Bucket=BUCKET, Prefix=PREFIX, Marker=marker, MaxKeys=1000)
    objs = r.get("Contents") or []
    keys += [o["Key"] for o in objs]
    t = r.get("IsTruncated")
    t = (t is True) or (str(t).lower() == "true")
    if not t or not objs:
        break
    m = r.get("NextMarker") or objs[-1]["Key"]
    if m == marker:
        m = objs[-1]["Key"]
    marker = m

print(f"待下载 {len(keys)} 个对象")
done = 0
with ThreadPoolExecutor(max_workers=8) as ex:
    for fu in as_completed([ex.submit(dl, k) for k in keys]):
        st, rel, sz = fu.result()
        done += 1
        if done % 500 == 0:
            print(f"  {done}/{len(keys)}")
print(f"完成 {done}/{len(keys)}，回补目录：{ROOT}")
