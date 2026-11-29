#!/usr/bin/env python3
"""
fetch_raw_u.py —— 流式拉取 CH-SIMS v2(u) 的无标注语料（扩数据主路径）

Raw.zip 有 12.9GB，但服务器磁盘只有 ~5.8G。
解法：remotezip 走 HTTP Range **按需只取单个 mp4** → ffmpeg 立刻抽成 16k 单声道 wav → 删掉 mp4。
峰值磁盘占用 = 1 个 mp4（~1.3MB）+ 累计 wav（~1.5MB/条）。

产出：
  data/raw_u/{video_id}_{clip_id}.wav
  emo_out/u_corpus.jsonl  {uid, video_id, clip_id, text, wav}
"""
import os, sys, json, csv, subprocess, argparse, time, tempfile, random
from remotezip import RemoteZip

BASE = "/home/ubuntu/mulEMO"
OUT = f"{BASE}/emo_out"
URL = "https://hf-mirror.com/datasets/tamb2203579/CH-SIMSv2/resolve/main/CH-SIMS%20v2(u)/Raw.zip"
LABEL = f"{BASE}/models/hf/datasets/datasets--tamb2203579--CH-SIMSv2/snapshots/f4ae4a1825d3b8db48a6ef1da4a9d5dec81714ed/CH-SIMS v2(u)/label.csv"
WAVDIR = f"{BASE}/data/raw_u"
JSONL = f"{OUT}/u_corpus.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000, help="拉取条数")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0, help="分片并行：只处理 index%shards==shard")
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(WAVDIR, exist_ok=True)
    rows = list(csv.DictReader(open(LABEL, encoding="utf-8")))
    items = [(r["video_id"], r["clip_id"], r["text"]) for r in rows]
    items = items[args.start:args.start + args.n]
    if args.shards > 1:
        items = [it for i, it in enumerate(items) if i % args.shards == args.shard]
    print(f"待处理 {len(items)} 条 (shard {args.shard}/{args.shards})", flush=True)

    done = set()
    if os.path.exists(JSONL):
        for l in open(JSONL, encoding="utf-8"):
            try:
                done.add(json.loads(l)["uid"])
            except Exception:
                pass
    print(f"已完成 {len(done)} 条（续跑）", flush=True)

    z = RemoteZip(URL)
    names = set(z.namelist())
    t0 = time.time()
    ok = fail = skip = 0
    fo = open(JSONL, "a", encoding="utf-8")
    for i, (vid, cid, text) in enumerate(items):
        uid = f"{vid}_{cid}"
        wav = f"{WAVDIR}/{uid}.wav"
        if uid in done or os.path.exists(wav):
            skip += 1
            continue
        member = f"Raw/{vid}/{cid}.mp4"
        if member not in names:
            fail += 1
            continue
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False, dir="/tmp")
        try:
            with z.open(member) as src:
                while True:
                    buf = src.read(1 << 20)
                    if not buf:
                        break
                    tmp.write(buf)
            tmp.flush(); tmp.close()
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp.name,
                                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav],
                               capture_output=True, timeout=120)
            if r.returncode != 0 or not os.path.exists(wav):
                fail += 1
                continue
            rec = {"uid": uid, "video_id": vid, "clip_id": cid, "text": text, "wav": wav}
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            ok += 1
        except Exception as e:
            print(f"  FAIL {uid}: {type(e).__name__} {e}", flush=True)
            fail += 1
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            print(f"[{i+1}/{len(items)}] ok={ok} fail={fail} skip={skip} "
                  f"{el:.0f}s eta={(len(items)-i-1)/max((i+1)/el,1e-9):.0f}s", flush=True)
    fo.close()
    print(f"DONE ok={ok} fail={fail} skip={skip} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
