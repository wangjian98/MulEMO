#!/usr/bin/env python3
"""
修补 funasr 的 fbank 后端。

问题：本环境 torch=2.11.0+cu128，PyPI 的 torchaudio 2.11.0 是 cu130 构建，
     导入即报 "PyTorch and TorchAudio were compiled with different CUDA versions"；
     funasr 自带的 kaldi-native-fbank 兜底路径在当前参数下会 C++ abort
     ("n should be even. Given: 1")。

做法：自己用 kaldi_native_fbank 复刻 kaldi.fbank 语义（frame_length 单位=ms，
     与 funasr WavFrontend 的调用约定一致），替换掉 funasr 的入口。
"""
import numpy as np
import torch


def make_fbank():
    import kaldi_native_fbank as knf

    def fbank(waveform, num_mel_bins=80, frame_length=25.0, frame_shift=10.0,
              dither=0.0, energy_floor=0.0, window_type="hamming",
              sample_frequency=16000.0, snip_edges=True, **kwargs):
        if waveform.dim() == 2:
            waveform = waveform[0]
        wav = waveform.detach().cpu().numpy().reshape(-1).astype(np.float32)

        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = float(sample_frequency)
        opts.frame_opts.frame_length_ms = float(frame_length)
        opts.frame_opts.frame_shift_ms = float(frame_shift)
        opts.frame_opts.dither = float(dither)
        opts.frame_opts.snip_edges = bool(snip_edges)
        opts.frame_opts.window_type = str(window_type)
        opts.frame_opts.preemph_coeff = 0.97
        opts.frame_opts.remove_dc_offset = True
        opts.frame_opts.round_to_power_of_two = True
        opts.mel_opts.num_bins = int(num_mel_bins)
        opts.mel_opts.low_freq = 20.0
        opts.mel_opts.high_freq = 0.0
        # knf 在 energy_floor=0 时会取 log(0)；用 Kaldi 惯例的 1.0 兜底
        opts.energy_floor = 1.0 if float(energy_floor) <= 0 else float(energy_floor)
        opts.raw_energy = True
        opts.use_energy = False
        opts.use_log_fbank = True
        opts.use_power = True
        opts.htk_compat = False

        fb = knf.OnlineFbank(opts)
        fb.accept_waveform(int(sample_frequency), wav)
        fb.input_finished()
        n = fb.num_frames_ready
        if n == 0:
            return torch.zeros((0, int(num_mel_bins)), dtype=torch.float32)
        frames = np.stack([fb.get_frame(i) for i in range(n)])
        return torch.from_numpy(frames)

    return fbank


def apply_patch():
    import funasr.frontends.wav_frontend as wf
    wf.kaldi.fbank = make_fbank()
    # 兼容 extract_fbank 之外的直接调用
    try:
        import funasr.utils.fbank as fmod
        fmod.fbank = make_fbank()
    except Exception:
        pass
    return True


if __name__ == "__main__":
    apply_patch()
    print("fbank patched")
