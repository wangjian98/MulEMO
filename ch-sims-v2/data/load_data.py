import os
import logging
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

__all__ = ['MMDataLoader']
logger = logging.getLogger('MSA')
class MMDataset(Dataset):
    def __init__(self, args, mode='train'):
        self.mode = mode
        self.args = args
        DATA_MAP = {
            'sims3l':self.__init_sims,
        }
        DATA_MAP[args.datasetName]()

    def __init_sims(self):
        with open(self.args.dataPath, 'rb') as f:
            data = pickle.load(f)
        # Control Number of Supvised Data
        if self.args.supvised_nums != 2722:
            if self.mode == 'train':
                temp_data = {}
                temp_data[self.mode] = {}
                for key in data[self.mode].keys():
                    temp_data[self.mode][key] = data[self.mode][key][-self.args.supvised_nums:]
                data[self.mode] = temp_data[self.mode]
            
            if self.mode == 'valid':
                temp_data = {}
                temp_data[self.mode] = {}
                for key in data[self.mode].keys():
                    p = int(self.args.supvised_nums / 2)
                    temp_data[self.mode][key] = data[self.mode][key][-p:]
                data[self.mode] = temp_data[self.mode]
            
            if self.mode == 'train_mix':
                temp_data = {}
                temp_data[self.mode] = {}
                for key in data[self.mode].keys():
                    data_sup = data[self.mode][key][2722-self.args.supvised_nums:2722]
                    data_unsup = data[self.mode][key][2723:]
                    temp_data[self.mode][key] = np.concatenate((data_sup, data_unsup), axis = 0) 
                data[self.mode] = temp_data[self.mode]
        # Complete Data
        # if not self.mode == 'train_mix':
        #     self.rawText = data[self.mode]['raw_text']
        if self.args.use_bert:
            self.text = data[self.mode]['text_bert'].astype(np.float32)
        else:
            self.text = data[self.mode]['text'].astype(np.float32)
        self.audio = data[self.mode]['audio'].astype(np.float32)
        self.vision = data[self.mode]['vision'].astype(np.float32)
        self.ids = data[self.mode]['id']
        self.audio_lengths = data[self.mode]['audio_lengths']
        self.vision_lengths = data[self.mode]['vision_lengths']
        # Labels
        self.labels = {
            'M': data[self.mode][self.args.train_mode+'_labels'].astype(np.float32)
        }
        if self.args.datasetName == 'sims3l':
            for m in "TAV":
                self.labels[m] = data[self.mode][self.args.train_mode+'_labels_'+m]

        logger.info(f"{self.mode} samples: {self.labels['M'].shape}")

        if self.mode == 'train_mix':
            self.mask = data[self.mode]['mask']

        # Clear dirty data
        self.audio[self.audio == -np.inf] = 0
        self.vision[self.vision == -np.inf] = 0
        # Mean feture
        if self.args.need_normalized or getattr(self.args, "use_raw_sequence", False):
            self.__normalize()

    def __normalize(self):
        # 方式 A: use_raw_sequence 时保留 raw sequence (按 sample 长度 list of arrays)
        # 截断到 max_a/audio_max_len, max_v/vision_max_len (加速训练)
        # 覆盖 p95+ 长尾
        if getattr(self.args, 'use_raw_sequence', False):
            self.audio_raw = []
            self.vision_raw = []
            # 注意: args.audio_max_len 可能被 hardcode 为 False, 用 `or` 兜底
            max_a = getattr(self.args, 'audio_max_len', None) or 256  # p95=676, 截断到 256
            max_v = getattr(self.args, 'video_max_len', None) or 128  # p95=163, 截断到 128
            # 至少 1 帧 (Mamba 不能吃 0 长度)
            max_a = max(max_a, 1)
            max_v = max(max_v, 1)
            for ai in range(len(self.audio_lengths)):
                L = max(1, min(int(self.audio_lengths[ai]), max_a))  # 至少 1
                self.audio_raw.append(self.audio[ai][:L].astype(np.float32))
            for vi in range(len(self.vision_lengths)):
                L = max(1, min(int(self.vision_lengths[vi]), max_v))  # 至少 1
                self.vision_raw.append(self.vision[vi][:L].astype(np.float32))
            # Pooled 版本仍保留 (向后兼容)
            self.vision_temp = []
            self.audio_temp = []
            for vi in range(len(self.vision_lengths)):
                self.vision_temp.append(np.mean(self.vision[vi][:self.vision_lengths[vi]], axis=0))
            for ai in range(len(self.audio_lengths)):
                self.audio_temp.append(np.mean(self.audio[ai][:self.audio_lengths[ai]], axis=0))
            self.vision = np.array(self.vision_temp)
            self.audio = np.array(self.audio_temp)
        else:
            self.vision_temp = []
            self.audio_temp = []
            for vi in range(len(self.vision_lengths)):
                self.vision_temp.append(np.mean(self.vision[vi][:self.vision_lengths[vi]], axis=0))
            for ai in range(len(self.audio_lengths)):
                self.audio_temp.append(np.mean(self.audio[ai][:self.audio_lengths[ai]], axis=0))
            self.vision = np.array(self.vision_temp)
            self.audio = np.array(self.audio_temp)

    def __len__(self):
        return len(self.labels['M'])

    def get_seq_len(self):
        if self.args.use_bert:
            return (self.text.shape[2], self.audio.shape[1], self.vision.shape[1])
        else:
            return (self.text.shape[1], self.audio.shape[1], self.vision.shape[1])

    def __getitem__(self, index):
        use_raw = getattr(self.args, 'use_raw_sequence', False)
        # 方式 A: raw 模式下用 raw sequence 替换 pooled audio/vision
        if use_raw:
            audio_tensor = torch.Tensor(self.audio_raw[index])  # (L_a, 25)
            vision_tensor = torch.Tensor(self.vision_raw[index])  # (L_v, 177)
        else:
            audio_tensor = torch.Tensor(self.audio[index])  # (25,)
            vision_tensor = torch.Tensor(self.vision[index])  # (177,)
        sample = {
            'index': index,
            'text': torch.Tensor(self.text[index]),
            'audio': audio_tensor,
            'vision': vision_tensor,
            'id': self.ids[index],
            'labels': {k: torch.Tensor(v[index].reshape(-1)) for k, v in self.labels.items()},
            'audio_lengths': self.audio_lengths[index],
            'vision_lengths': self.vision_lengths[index],
            'mask' : self.mask[index] if self.mode == 'train_mix' else [],
        }
        return sample

def collate_fn_raw(batch, args):
    """方式 A: 自定义 collate_fn 处理变长 raw sequence
    - audio (在 raw 模式下已是 (L_a, 25)): padding 到 batch 内 max_a
    - vision (在 raw 模式下已是 (L_v, 177)): padding 到 batch 内 max_v
    - audio_mask / vision_mask: True=有效, False=padding
    """
    import torch
    use_raw = getattr(args, 'use_raw_sequence', False)
    if not use_raw:
        from torch.utils.data._utils.collate import default_collate
        return default_collate(batch)
    elem = batch[0]
    audio_dim = elem['audio'].shape[-1] if elem['audio'].dim() == 2 else elem['audio'].shape[0]
    vision_dim = elem['vision'].shape[-1] if elem['vision'].dim() == 2 else elem['vision'].shape[0]
    max_a = max(s['audio'].shape[0] for s in batch)
    max_v = max(s['vision'].shape[0] for s in batch)
    audio_raw = torch.zeros(len(batch), max_a, audio_dim)
    audio_mask = torch.zeros(len(batch), max_a, dtype=torch.bool)
    for i, s in enumerate(batch):
        a = s['audio']
        L = a.shape[0]
        audio_raw[i, :L] = a
        audio_mask[i, :L] = True
    vision_raw = torch.zeros(len(batch), max_v, vision_dim)
    vision_mask = torch.zeros(len(batch), max_v, dtype=torch.bool)
    for i, s in enumerate(batch):
        v = s['vision']
        L = v.shape[0]
        vision_raw[i, :L] = v
        vision_mask[i, :L] = True
    from torch.utils.data._utils.collate import default_collate
    other = [{k: v for k, v in s.items() if k not in ['audio', 'vision']} for s in batch]
    out = default_collate(other)
    out['audio'] = audio_raw
    out['vision'] = vision_raw
    out['audio_mask'] = audio_mask
    out['vision_mask'] = vision_mask
    return out


def MMDataLoader(args):

    datasets = {
        'train': MMDataset(args, mode='train'),
        'valid': MMDataset(args, mode='valid'),
        'test': MMDataset(args, mode='test'),
    }
    # 仅当 model 是 v1_semi（需要半监督）时尝试创建 train_mix loader
    # 我们的 pickle 只有 supervised 三切分（train/valid/test），没有 train_mix
    if 'semi' in args.modelName.lower() or args.supvised_nums != 2722:
        try:
            datasets['train_mix'] = MMDataset(args, mode='train_mix')
        except KeyError:
            pass  # pickle 不含 train_mix，跳过

    if 'seq_lens' in args:
        args.seq_lens = datasets['train'].get_seq_len() 

    use_raw = getattr(args, 'use_raw_sequence', False)
    if use_raw:
        # 方式 A: 自定义 collate_fn 处理变长 raw
        from functools import partial
        cf = partial(collate_fn_raw, args=args)
        dataLoader = {
            ds: DataLoader(datasets[ds],
                           batch_size=args.batch_size,
                           num_workers=args.num_workers,
                           shuffle=True,
                           collate_fn=cf)
            for ds in datasets.keys()
        }
    else:
        dataLoader = {
            ds: DataLoader(datasets[ds],
                           batch_size=args.batch_size,
                           num_workers=args.num_workers,
                           shuffle=True)
            for ds in datasets.keys()
        }

    return dataLoader