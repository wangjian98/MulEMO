#!/usr/bin/env python3
"""探查 SenseVoice-Small 内部结构（供方法 U1 抽取特征用）。"""
import os, sys, json, glob, torch

SV = os.environ.get("SV_PATH", "/home/ubuntu/mulEMO/models/models/iic--SenseVoiceSmall/snapshots/master")
os.environ.setdefault("MODELSCOPE_CACHE", "/home/ubuntu/mulEMO/models")

from funasr import AutoModel

m = AutoModel(model=SV, device="cpu", disable_update=True, log_level="ERROR")
print("AutoModel attrs:", [a for a in dir(m) if not a.startswith("_")])
print("kwargs keys:", list(getattr(m, "kwargs", {}).keys()))
inner = m.model
print("inner:", type(inner).__name__)

enc = inner.encoder
print("\nencoder:", type(enc).__name__, "output_size:", enc.output_size())
print("  encoders0:", len(enc.encoders0), " encoders:", len(enc.encoders), " tp_encoders:", len(enc.tp_encoders))
print("  embed:", type(inner.embed).__name__)
print("  after_norm:", type(enc.after_norm).__name__)

ctc = inner.ctc
print("\nctc:", type(ctc).__name__)
print("  children:", [(n, type(c).__name__) for n, c in ctc.named_children()])
for n, p in ctc.named_parameters():
    print("  param", n, tuple(p.shape))

tok = getattr(m, "tokenizer", None)
print("\ntokenizer:", type(tok).__name__ if tok is not None else None)
if tok is not None:
    try:
        print("  vocab size:", len(tok))
    except Exception as e:
        print("  vocab err", e)

frontend = getattr(m, "frontend", None) or getattr(m, "kwargs", {}).get("frontend")
print("\nfrontend:", type(frontend).__name__ if frontend is not None else None)
if frontend is not None:
    print("  fs:", getattr(frontend, "fs", None), "n_mels:", getattr(frontend, "n_mels", None),
          "lfr_m:", getattr(frontend, "lfr_m", None), "lfr_n:", getattr(frontend, "lfr_n", None))

# --- 前向一次，抓每层 hidden states + ctc logits ---
wavs = sorted(glob.glob("/home/ubuntu/mulEMO/data/raw/wave/*/*.wav"))[:2]
print("\nprobe wavs:", wavs)

from funasr.utils.load_utils import load_audio_text_image_video
from funasr.frontends.utils.extract_fbank import extract_fbank

audio_list = load_audio_text_image_video(wavs, fs=frontend.fs, audio_fs=16000, data_type="sound")
speech, speech_lengths = extract_fbank(audio_list, data_type="sound", frontend=frontend)
print("fbank:", speech.shape, speech_lengths)

captured = {}
def mk(name):
    def h(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        captured[name] = o.detach()
    return h

layers = list(enc.encoders0) + list(enc.encoders)
handles = [ly.register_forward_hook(mk(f"L{i}")) for i, ly in enumerate(layers)]

with torch.no_grad():
    enc_out, enc_lens = inner.encode(speech, speech_lengths)
    ctc_logits = ctc(enc_out)

for h in handles:
    h.remove()

print("\n=== 各层 hidden state 形状 ===")
for k in sorted(captured, key=lambda x: int(x[1:])):
    print(f"  {k}: {tuple(captured[k].shape)}")
print("encoder_out:", tuple(enc_out.shape), "enc_lens:", enc_lens.tolist())
print("ctc_logits:", tuple(ctc_logits.shape), "dtype:", ctc_logits.dtype)

# rich output（情绪标签）
print("\n=== generate rich output（含情绪标签）===")
with torch.no_grad():
    out = m.generate(input=wavs[0], output_dir=None, fs=16000, cache={}, merge_vad=False, use_itn=False)
print(str(out)[:800])

# 零样本情绪标签：再跑 5 条
print("\n=== 5 条 raw 文本 ===")
for w in wavs[:5]:
    o = m.generate(input=w, output_dir=None, fs=16000, cache={}, merge_vad=False, use_itn=False)
    print(" ", os.path.basename(w), "->", str(o)[:300])
