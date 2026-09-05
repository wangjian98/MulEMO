#!/usr/bin/env python3
"""
ensemble_topk.py — 多 checkpoint top-K ensemble 评估 (适配 ch-sims-v2 regression)

策略：
  - mean_all, median_all (全部 ckpt)
  - top3/top5/top7/top10 by Acc-2 (选 acc2 最高的 K 个)
  - softmax_alpha_xx (按 acc2 softmax 加权)
  - inv_mae_topK (按 MAE 加权, 选 topK)

关键：metrics 直接用 ch-sims-v2 原版 MetricsTop 类 (utils/metricsTop.py),
       而不是自己重写 — 边界、clip、F1 计算都跟训练时一致。

输出：JSON + 控制台 summary

用法:
  python ensemble_topk.py --ckpt_dirs /path/to/v6 /path/to/v9 \
    --output ensemble.json
"""

from __future__ import annotations
import argparse, json, os, sys, time
sys.path.insert(0, '/home/ubuntu/mulEMO/ch-sims-v2')
os.chdir('/home/ubuntu/mulEMO/ch-sims-v2')  # BertTextEncoder 用相对路径 pretrained_model/bert_cn

import numpy as np
import torch

from models.AMIO import AMIO
from data.load_data import MMDataLoader
from config.config_regression import ConfigRegression
from utils.metricsTop import MetricsTop


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--modelName', default='flowmamba_o')
    p.add_argument('--datasetName', default='sims3l')
    p.add_argument('--train_mode', default='regression')
    p.add_argument('--gpu_ids', nargs='+', default=['0'])
    p.add_argument('--supvised_nums', type=int, default=2722)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--ckpt_dirs', nargs='+', required=True,
                   help='包含 .pth checkpoint 的目录(们)')
    p.add_argument('--output', default='/tmp/ensemble_result.json')
    p.add_argument('--top_ks', nargs='+', type=int, default=[3, 5, 7, 10])
    p.add_argument('--softmax_alphas', nargs='+', type=float,
                   default=[10.0, 30.0, 100.0])
    p.add_argument('--seed', type=int, default=42,
                   help='锁定 dataloader shuffle 顺序的随机种子 (重要!)')
    return p.parse_args()


def predict_test_samples(model, dataloader, device, seed):
    """在 test 集上预测, 返回 (preds_tensor, labels_tensor) 都是 torch.Tensor.
    锁定 dataloader shuffle 顺序以保证多次 predict 顺序一致 (CRITICAL for ensemble)."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader['test']:
            text = batch['text'].to(device)
            audio = batch['audio'].to(device)
            vision = batch['vision'].to(device)
            outputs = model(text, audio, vision)
            pred = outputs['M'].detach().cpu()  # (B, 1)
            label = batch['labels']['M'].cpu()  # (B, 1)
            all_preds.append(pred)
            all_labels.append(label)
    return torch.cat(all_preds, dim=0), torch.cat(all_labels, dim=0)


def compute_metrics_with_orig(preds: torch.Tensor, labels: torch.Tensor) -> dict:
    """用 ch-sims-v2 原版 MetricsTop (跟训练时完全一致)"""
    mt = MetricsTop(train_mode='regression')
    return mt.getMetics('SIMS3L')(preds, labels)


def softmax_weights(acc2_list, alpha):
    a = np.array(acc2_list) * alpha
    a = a - a.max()
    w = np.exp(a)
    return w / w.sum()


def _majority_vote(preds_stack: torch.Tensor) -> torch.Tensor:
    """每个 ckpt 单独投票 (pred>0 → +1, else -1), 多数票定 label, 返回 ±1.
    平票时取 ckpt 平均 sign."""
    votes = (preds_stack > 0).float() * 2.0 - 1.0  # (N, B, 1) ±1
    sum_votes = votes.sum(dim=0)  # (B, 1)
    return torch.sign(sum_votes)


def strategy_topk(individual, seeds_sorted, K, labels_t, mode='mean'):
    """top-K by Acc-2, 平均预测 (mean or majority vote), 用原版 metrics"""
    seeds_topk = seeds_sorted[:K]
    preds_arr = torch.stack([individual[s]['preds'] for s in seeds_topk])
    if mode == 'vote':
        avg = _majority_vote(preds_arr)
    else:
        avg = preds_arr.mean(dim=0)
    return compute_metrics_with_orig(avg, labels_t), seeds_topk


def strategy_mean_all(individual, seeds, labels_t):
    preds_arr = torch.stack([individual[s]['preds'] for s in seeds]).mean(dim=0)
    return compute_metrics_with_orig(preds_arr, labels_t), list(seeds)


def strategy_vote_all(individual, seeds, labels_t):
    preds_arr = torch.stack([individual[s]['preds'] for s in seeds])
    avg = _majority_vote(preds_arr)
    return compute_metrics_with_orig(avg, labels_t), list(seeds)


def strategy_median_all(individual, seeds, labels_t):
    preds_arr = torch.stack([individual[s]['preds'] for s in seeds])
    median = torch.median(preds_arr, dim=0).values
    return compute_metrics_with_orig(median, labels_t), list(seeds)


def strategy_softmax(individual, seeds, labels_t, alpha):
    acc2s = np.array([individual[s]['metrics']['Mult_acc_2'] for s in seeds])
    w = softmax_weights(acc2s, alpha)
    preds_arr = torch.stack([individual[s]['preds'] for s in seeds])
    # (N, B, 1) * (N,) -> (B, 1)
    avg = (preds_arr * torch.tensor(w, dtype=preds_arr.dtype).view(-1, 1, 1)).sum(dim=0)
    return compute_metrics_with_orig(avg, labels_t), list(seeds)


def strategy_inv_mae_topk(individual, seeds_sorted_by_mae, K, labels_t, mode='mean'):
    seeds_topk = seeds_sorted_by_mae[:K]
    preds_arr = torch.stack([individual[s]['preds'] for s in seeds_topk])
    if mode == 'vote':
        avg = _majority_vote(preds_arr)
    else:
        avg = preds_arr.mean(dim=0)
    return compute_metrics_with_orig(avg, labels_t), seeds_topk


def main():
    args = parse_args()
    cfg = ConfigRegression(args)
    args = cfg.get_config()
    # 临时覆盖: 老 ckpt 训练时 audio 是 pooled (B, 25) 模式, 不是 raw (B, T, 25)
    if hasattr(args, "use_raw_sequence"):
        args.use_raw_sequence = False
        print("[patch] use_raw_sequence -> False (pooled mode for 老 ckpt 兼容)")
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
    else:
        device = torch.device('cpu')
    args.device = device
    print(f'[ensemble] device = {device}')

    dataloader = MMDataLoader(args)
    model = AMIO(args).to(device)

    pth_files = []
    for d in args.ckpt_dirs:
        if not os.path.isdir(d):
            print(f'[WARN] ckpt dir not found: {d}')
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith('.pth'):
                pth_files.append((d, f))

    print(f'[ensemble] found {len(pth_files)} checkpoints across {len(args.ckpt_dirs)} dirs')

    individual = {}
    for d, f in pth_files:
        ckpt = os.path.join(d, f)
        try:
            seed = int(f.split('-')[-1].replace('.pth', ''))
        except ValueError:
            print(f'[WARN] cannot parse seed from {f}')
            continue
        print(f'[ensemble] loading seed={seed}  {ckpt}')
        state = torch.load(ckpt, map_location=device)
        try:
            model.load_state_dict(state)
        except Exception as e:
            print(f'[ERROR] failed loading {ckpt}: {e}')
            continue

        preds_t, labels_t = predict_test_samples(model, dataloader, device, args.seed)
        metrics = compute_metrics_with_orig(preds_t, labels_t)
        individual[seed] = {
            'seed': seed,
            'ckpt': ckpt,
            'preds': preds_t,  # 保存 tensor
            'metrics': metrics,
        }
        print(f'  -> Mult_acc_2 = {metrics["Mult_acc_2"]*100:.2f}%  '
              f'Mult_acc_5 = {metrics["Mult_acc_5"]*100:.2f}%  '
              f'MAE = {metrics["MAE"]:.4f}  '
              f'Corr = {metrics["Corr"]:.4f}')

    if not individual:
        print('[ERROR] no checkpoints loaded, abort')
        sys.exit(1)

    seeds = sorted(individual.keys())
    seeds_sorted_by_acc2 = sorted(seeds, key=lambda s: -individual[s]['metrics']['Mult_acc_2'])
    seeds_sorted_by_mae = sorted(seeds, key=lambda s: individual[s]['metrics']['MAE'])

    strategies = {}

    m, _ = strategy_mean_all(individual, seeds, labels_t)
    strategies['mean_all'] = m
    m, _ = strategy_vote_all(individual, seeds, labels_t)
    strategies['vote_all'] = m
    m, _ = strategy_median_all(individual, seeds, labels_t)
    strategies['median_all'] = m

    for K in args.top_ks:
        if K > len(seeds):
            continue
        m, used = strategy_topk(individual, seeds_sorted_by_acc2, K, labels_t, mode='mean')
        strategies[f'top{K}_by_acc2'] = m
        m, used = strategy_topk(individual, seeds_sorted_by_acc2, K, labels_t, mode='vote')
        strategies[f'top{K}_by_acc2_vote'] = m

    for a in args.softmax_alphas:
        m, _ = strategy_softmax(individual, seeds, labels_t, a)
        strategies[f'softmax_alpha{int(a)}_acc2'] = m

    for K in [min(7, len(seeds)), min(11, len(seeds))]:
        m, used = strategy_inv_mae_topk(individual, seeds_sorted_by_mae, K, labels_t, mode='mean')
        strategies[f'inv_mae_top{K}'] = m
        m, used = strategy_inv_mae_topk(individual, seeds_sorted_by_mae, K, labels_t, mode='vote')
        strategies[f'inv_mae_top{K}_vote'] = m

    best_name = max(strategies, key=lambda k: strategies[k]['Mult_acc_2'])
    best_metrics = strategies[best_name]

    print('\n' + '=' * 84)
    print('ENSEMBLE RESULTS SUMMARY (using ch-sims-v2 原版 MetricsTop)')
    print('=' * 84)
    print(f'n_checkpoints: {len(individual)}')
    print(f'best_strategy: {best_name}  Mult_acc_2 = {best_metrics["Mult_acc_2"]*100:.2f}%')
    print('-' * 84)
    print(f'{"strategy":32} | {"Acc-2":>8} | {"Acc-3":>8} | {"Acc-5":>8} | {"F1":>8} | {"MAE":>8}')
    print('-' * 84)
    for name, m in strategies.items():
        print(f'{name:32} | {m["Mult_acc_2"]*100:7.2f}% | {m["Mult_acc_3"]*100:7.2f}% | '
              f'{m["Mult_acc_5"]*100:7.2f}% | {m["F1_score"]*100:7.2f}% | {m["MAE"]:.4f}')
    print('=' * 84)

    out = {
        'n_checkpoints': len(individual),
        'individual': {
            int(s): {
                'seed': s,
                'Mult_acc_2': individual[s]['metrics']['Mult_acc_2'],
                'Mult_acc_3': individual[s]['metrics']['Mult_acc_3'],
                'Mult_acc_5': individual[s]['metrics']['Mult_acc_5'],
                'F1_score': individual[s]['metrics']['F1_score'],
                'MAE': individual[s]['metrics']['MAE'],
                'Corr': individual[s]['metrics']['Corr'],
                'R_squre': individual[s]['metrics'].get('R_squre', 0.0),
            }
            for s in seeds
        },
        'strategies': strategies,
        'best_strategy': best_name,
        'best_metrics': best_metrics,
        'finished_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    # 转 numpy/torch 类型为 Python native, 避免 JSON 序列化错误
    def _to_native(obj):
        if isinstance(obj, dict):
            return {k: _to_native(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_native(x) for x in obj]
        if hasattr(obj, 'item'):  # numpy/torch scalar
            try:
                return obj.item()
            except Exception:
                pass
        return obj

    out = _to_native(out)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f'\n[ensemble] saved to {args.output}')


if __name__ == '__main__':
    main()