"""
FlowMamba-O 训练器

基于 ch-sims-v2 官方 V1 trainer 框架, 加入 FlowMamba-O 专属损失:
- 主任务: CE (5 分类) + L1 (回归 [-2, 2])
- 序数一致性: L1(回归预测 - 由 logits 派生的回归值)
- 整流流 self-consistency loss (已在模型里计算)
- 单模态辅助任务: L1(单模态预测 vs 真实标签) - 沿用 V1 风格

MulEMO Project Contributors (anonymous)
"""

import os
import time
import logging
import argparse
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
from utils.functions import dict_to_str
from utils.metricsTop import MetricsTop

logger = logging.getLogger('MSA')


class FlowMambaO():
    def __init__(self, args):
        assert args.datasetName == 'sims3l', f'FlowMambaO 仅支持 sims3l, got {args.datasetName}'
        self.args = args

        # 损失函数
        self.ce_loss = nn.CrossEntropyLoss()
        self.l1_loss = nn.L1Loss()

        # 评估器 (用 sims3l regression 评估)
        self.metrics = MetricsTop('regression').getMetics('SIMS3L')

    def _compute_loss(self, outputs, labels):
        """FlowMamba-O 损失函数"""
        # labels['M']: 原始 [-1, 1] 标签 (来自数据)
        label_reg = labels['M'].view(-1, 1)  # (B, 1) ∈ [-1, 1]
        label_scaled = label_reg * 2.0  # 缩放到 [-2, 2]
        # 5 分类标签: -2,-1,0,+1,+2 → 0,1,2,3,4
        label_class = ((label_scaled + 2.0).round().clamp(0, 4)).long().view(-1)

        loss = 0.0

        # === 主任务 1: 5 分类 CE ===
        loss_ce = self.ce_loss(outputs['logits'], label_class)
        loss += self.args.weight_ce * loss_ce

        # === 主任务 2: 回归 L1 (在 [-2, 2] 范围) ===
        loss_reg = self.l1_loss(outputs['reg_pred'], label_scaled)
        loss += self.args.weight_reg * loss_reg

        # === 序数一致性: 派生回归 vs 直接回归 ===
        loss_ord = self.l1_loss(outputs['ordinal_reg'], outputs['reg_pred'].detach())
        loss += self.args.weight_ord * loss_ord

        # === 整流流 self-consistency ===
        if 'flow_loss' in outputs:
            loss += self.args.weight_flow * outputs['flow_loss']

        # === InfoNCE 自监督对比损失 (Plan §3.2 +0.8%) ===
        if 'info_nce_loss' in outputs and getattr(self.args, 'weight_info_nce', 0.0) > 0:
            loss += self.args.weight_info_nce * outputs['info_nce_loss']

        # === 单模态辅助任务 (沿用 V1 风格, 让 T/A/V 输出预测 [0, 1] 范围) ===
        # V1 trainer 用 sigmoid + scale, 但我们的 M 输出已在 [-1, 1]
        # 简化: 把 label_reg 转为 [-1, 1] 后用 L1
        for m in 'TAV':
            loss += 0.2 * self.l1_loss(outputs[m], label_reg)

        return loss

    def do_train(self, model, dataloader):
        # 参数分组 (类似 V1: bert/audio/video/other 分别设学习率)
        bert_no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        bert_params = list(model.Model.text_model.named_parameters())
        audio_params = list(model.Model.audio_model.named_parameters())
        video_params = list(model.Model.video_model.named_parameters())

        bert_params_decay = [p for n, p in bert_params if not any(nd in n for nd in bert_no_decay)]
        bert_params_no_decay = [p for n, p in bert_params if any(nd in n for nd in bert_no_decay)]
        audio_params = [p for n, p in audio_params]
        video_params = [p for n, p in video_params]
        model_params_other = [
            (n, p) for n, p in model.Model.named_parameters()
            if 'text_model' not in n and 'audio_model' not in n and 'video_model' not in n
        ]
        model_params_other = [p for n, p in model_params_other]

        optimizer_grouped_parameters = [
            {'params': bert_params_decay, 'weight_decay': self.args.weight_decay_bert, 'lr': self.args.learning_rate_bert},
            {'params': bert_params_no_decay, 'weight_decay': 0.0, 'lr': self.args.learning_rate_bert},
            {'params': audio_params, 'weight_decay': self.args.weight_decay_audio, 'lr': self.args.learning_rate_audio},
            {'params': video_params, 'weight_decay': self.args.weight_decay_video, 'lr': self.args.learning_rate_video},
            {'params': model_params_other, 'weight_decay': self.args.weight_decay_other, 'lr': self.args.learning_rate_other},
        ]
        optimizer = optim.Adam(optimizer_grouped_parameters)

        # init results
        epochs, best_epoch = 0, 0
        min_or_max = 'min' if self.args.KeyEval in ['Loss'] else 'max'
        best_valid = 1e8 if min_or_max == 'min' else 0

        while True:
            epochs += 1
            y_pred = []
            y_true = []
            losses = []
            model.train()
            train_loss = 0.0
            with tqdm(dataloader['train']) as td:
                for batch_data in td:
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    labels = batch_data['labels']
                    # regression 模式: 标签是连续值
                    for k in labels.keys():
                        labels[k] = labels[k].to(self.args.device).view(-1, 1)

                    optimizer.zero_grad()
                    outputs = model(text, audio, vision)
                    loss = self._compute_loss(outputs, labels)
                    loss.backward()

                    # 梯度裁剪 (Mamba 训练稳定性)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                    optimizer.step()
                    train_loss += loss.item()

                    # 用 'M' 输出做评估
                    y_pred.append(outputs['M'].cpu())
                    y_true.append(labels['M'].cpu())

            train_loss = train_loss / len(dataloader['train'])
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)
            logger.info(f"TRAIN-(FlowMambaO) (epoch {epochs})>> loss: {train_loss:.4f}")
            logger.info('M: >> ' + dict_to_str(train_results))

            # validation
            val_results = self.do_test(model, dataloader['valid'], mode="VAL")
            cur_valid = val_results[self.args.KeyEval]
            isBetter = cur_valid <= (best_valid - 1e-6) if min_or_max == 'min' else cur_valid >= (best_valid + 1e-6)

            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                torch.save(model.cpu().state_dict(), self.args.model_save_path)
                model.to(self.args.device)
                logger.info(f"  ✓ Saved best model (epoch {epochs}, {self.args.KeyEval}={cur_valid:.4f})")

            if epochs - best_epoch >= self.args.early_stop:
                logger.info(f'Early stop at epoch {epochs} (best_epoch={best_epoch})')
                return

    def do_test(self, model, dataloader, mode="VAL"):
        model.eval()
        y_pred = []
        y_true = []
        eval_loss = 0.0
        with torch.no_grad():
            with tqdm(dataloader) as td:
                for batch_data in td:
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    labels = batch_data['labels']
                    for k in labels.keys():
                        labels[k] = labels[k].to(self.args.device).view(-1, 1)

                    outputs = model(text, audio, vision)
                    loss = self._compute_loss(outputs, labels)
                    eval_loss += loss.item()
                    y_pred.append(outputs['M'].cpu())
                    y_true.append(labels['M'].cpu())

        eval_loss = round(eval_loss / len(dataloader), 4)
        pred, true = torch.cat(y_pred), torch.cat(y_true)
        results = self.metrics(pred, true)
        logger.info(f'{mode}-(FlowMambaO) >> loss: {eval_loss:.4f}')
        logger.info('M: >> ' + dict_to_str(results))
        results['Loss'] = eval_loss
        return results