#!/usr/bin/env python3
"""
SenseVoice-Small 特征抽取器（方法 U1）

两路输出（同一帧网格，天然对齐）：
  Hemo : encoder 中间层 hidden states  -> 情绪特征（"怎么说/怎么感觉"）
  Hppg : 末层 CTC log-posterior (25055 维) -> 语义特征（"说了什么"，字符/BPE 级 PPG 代理）

严格复刻 funasr inference 的前处理：
  fbank(WavFrontend, lfr 7/6) -> 拼接 4 帧 query [language, emo1, emo2, textnorm]
  -> encoder -> ctc.log_softmax
"""
import os, sys, math, json, glob
import numpy as np
import torch
import torch.nn.functional as F

SV_DEFAULT = "/home/ubuntu/mulEMO/models/models/iic--SenseVoiceSmall/snapshots/master"


class SenseVoiceFeat:
    def __init__(self, model_path=SV_DEFAULT, device="cuda:0", layers=None, dtype=torch.float16):
        from funasr import AutoModel
        os.environ.setdefault("MODELSCOPE_CACHE", "/home/ubuntu/mulEMO/models")
        self.device = device
        self.dtype = dtype
        am = AutoModel(model=model_path, device=device, disable_update=True, log_level="ERROR")
        self.am = am
        self.inner = am.model
        self.inner.eval()
        self.frontend = am.kwargs["frontend"]
        self.tokenizer = am.kwargs.get("tokenizer")
        enc = self.inner.encoder
        self.encoder = enc
        self.enc_layers = list(enc.encoders0) + list(enc.encoders)   # 1..50
        self.n_blocks = len(self.enc_layers)
        self.layers = layers if layers is not None else [2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 50]
        self._cap = {}
        for i, ly in enumerate(self.enc_layers):
            idx = i + 1
            if idx in self.layers:
                ly.register_forward_hook(self._mk_hook(idx))
        self.ctc = self.inner.ctc
        self.blank_id = self.inner.blank_id
        self.emo_dict = getattr(self.inner, "emo_dict", {})
        self._lid = self.inner.lid_dict
        self._textnorm = self.inner.textnorm_dict

    def _mk_hook(self, idx):
        def h(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            self._cap[idx] = o.detach()
        return h

    @torch.no_grad()
    def encode(self, wav_paths, max_frames=400):
        """返回 dict: per-sample 特征"""
        from funasr.utils.load_utils import load_audio_text_image_video, extract_fbank
        audio_list = load_audio_text_image_video(
            list(wav_paths), fs=self.frontend.fs, audio_fs=16000, data_type="sound")
        speech, speech_lengths = extract_fbank(
            audio_list, data_type="sound", frontend=self.frontend)
        speech = speech.to(self.device)
        speech_lengths = speech_lengths.to(self.device)

        B = speech.size(0)
        # 复刻 inference 的 query 拼接：[language, emo1, emo2, textnorm] + speech
        language = "auto"
        lid = self._lid[language] if language in self._lid else 0
        language_query = self.inner.embed(
            torch.LongTensor([[lid]]).to(self.device)).repeat(B, 1, 1)
        tn = self._textnorm["woitn"]
        textnorm_query = self.inner.embed(
            torch.LongTensor([[tn]]).to(self.device)).repeat(B, 1, 1)
        event_emo_query = self.inner.embed(
            torch.LongTensor([[1, 2]]).to(self.device)).repeat(B, 1, 1)
        speech = torch.cat((textnorm_query, speech), dim=1)
        speech_lengths = speech_lengths + 1
        input_query = torch.cat((language_query, event_emo_query), dim=1)
        speech = torch.cat((input_query, speech), dim=1)
        speech_lengths = speech_lengths + 3

        self._cap.clear()
        enc_out, enc_lens = self.encoder(speech, speech_lengths)
        ctc_lp = self.ctc.log_softmax(enc_out.float())          # (B,T,V)

        cap = {k: v.detach() for k, v in self._cap.items()}
        cap["final"] = enc_out.detach()

        outs = []
        for b in range(B):
            L = int(enc_lens[b].item())
            L = min(L, max_frames)
            item = {"len": L}
            for k, v in cap.items():
                key = f"L{k}" if isinstance(k, int) else str(k)
                item[key] = v[b, :L].to(torch.float16).cpu()
            item["ppg"] = ctc_lp[b, :L].to(torch.float16).cpu()
            # 零样本情绪标签（CTC argmax 解码）
            ids = ctc_lp[b, :L].argmax(-1)
            ids = torch.unique_consecutive(ids, dim=-1)
            toks = [int(x) for x in ids.tolist() if int(x) != self.blank_id]
            try:
                txt = self.tokenizer.decode(toks) if self.tokenizer is not None else ""
            except Exception:
                txt = ""
            item["text_rich"] = txt
            outs.append(item)
        return outs


def batched(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]
