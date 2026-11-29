#!/usr/bin/env python3
"""T4 适配 smoke test - 验证 FlowMamba-O 在 T4 上能完整跑通

Plan v2 §1.4-1.5 + §九风险表:
- 物理 batch=8, accum_steps=4 (等效 batch=32)
- AMP FP16 启用 (T4 加速关键)
- mamba_ssm 缺失 → fallback chain (mamba_pure_pytorch → BiLSTM)
- 数据使用 pooled 模式 (run.py patch 已确认)
"""
import os, sys, time, gc, json, argparse
sys.path.insert(0, '/home/ubuntu/mulEMO/ch-sims-v2')

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
import torch


class SmokeArgs:
    def __init__(self, num_batches, batch_size):
        self.modelName = 'flowmamba_o'
        self.datasetName = 'sims3l'
        self.train_mode = 'regression'
        self.model_save_dir = 'results/smoke_test_models'
        self.res_save_dir = 'results/smoke_test'
        self.gpu_ids = [0]
        self.seeds = [1111]
        self.supvised_nums = 2722
        self.num_epochs = 1
        self.is_tune = False
        self.num_batches = num_batches
        self.batch_size = batch_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_batches', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=8)
    args_main = parser.parse_args()
    
    base = SmokeArgs(args_main.num_batches, args_main.batch_size)
    
    print('=' * 60)
    print('T4 FlowMamba-O Smoke Test')
    print('=' * 60)
    print(f'Plan: 物理 batch={base.batch_size}, accum_steps=4, 等效 batch=32')
    print(f'AMP: FP16 enabled, 期望 < 12GB GPU mem')
    print()
    
    print('=== Step 1: 环境 ===')
    print(f'torch: {torch.__version__}, cuda: {torch.cuda.is_available()}')
    print(f'GPU: {torch.cuda.get_device_name(0)}, mem total: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GB')
    try:
        import mamba_ssm
        print('mamba_ssm: OK (using real CUDA Mamba)')
        mamba_status = 'real_cuda'
    except ImportError:
        print('mamba_ssm: MISSING (CUDA 12.0 vs torch 2.13 cu130 mismatch)')
        print('         → fallback to mamba_pure_pytorch 或 BiLSTM')
        mamba_status = 'fallback'
    
    print()
    print('=== Step 2: 数据 + 配置 ===')
    from data.load_data import MMDataLoader
    from config.config_regression import ConfigRegression
    from models.AMIO import AMIO
    
    cfg = ConfigRegression(base)
    train_args = cfg.get_config()
    # run.py 的 patch: 强制 pooled 模式
    train_args.use_raw_sequence = False
    train_args.batch_size = base.batch_size
    print(f'config: batch_size={train_args.batch_size}, accum_steps={train_args.accum_steps}')
    print(f'config: use_raw_sequence={train_args.use_raw_sequence}, use_grad_checkpoint={getattr(train_args, "use_grad_checkpoint", "N/A")}')
    
    print()
    print('加载数据 ...')
    t0 = time.time()
    dl = MMDataLoader(train_args)
    print(f'  数据加载耗时: {time.time()-t0:.1f}s')
    print(f'  train batches: {len(dl["train"])}, valid batches: {len(dl["valid"])}')
    
    print()
    print('=== Step 3: 模型 ===')
    device = torch.device('cuda:0')
    model = AMIO(train_args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'参数量: {n_params/1e6:.2f}M')
    
    # 看 MambaFusion 状态
    try:
        fusion = model.Model.fusion
        btype = getattr(fusion, 'backbone_type', 'unknown'); print(f'fusion backbone: {btype}')
    except Exception as e:
        print(f'(fusion introspection skipped: {e})')
    
    print()
    print(f'=== Step 4: 训练 smoke ({base.num_batches} batches, AMP FP16) ===')
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=True)
    
    losses = []
    max_mem_gb = 0.0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    
    for i, batch in enumerate(dl['train']):
        if i >= base.num_batches:
            break
        vision = batch['vision'].to(device)
        audio = batch['audio'].to(device)
        text = batch['text'].to(device)
        labels = batch['labels']
        for k in labels:
            labels[k] = labels[k].to(device).view(-1, 1)
        
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            out = model(text, audio, vision)
            label_reg = labels['M'] * 2.0
            label_class = ((label_reg + 2.0).round().clamp(0, 4)).long().view(-1)
            loss = torch.nn.functional.cross_entropy(out['logits'], label_class)
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        losses.append(loss.item())
        
        cur_mem = torch.cuda.max_memory_allocated() / 1024**3
        max_mem_gb = max(max_mem_gb, cur_mem)
        if i % 5 == 0 or i == base.num_batches - 1:
            elapsed = time.time() - t0
            print(f'  batch {i+1:3d}/{base.num_batches}  loss={loss.item():.4f}  GPU={cur_mem:.2f}GB  t/batch={elapsed/(i+1)*1000:.1f}ms')
    
    total_time = time.time() - t0
    avg_loss = sum(losses) / len(losses)
    
    print()
    print('=' * 60)
    print('SMOKE TEST 结果')
    print('=' * 60)
    print(f'  Mamba 状态: {mamba_status}')
    print(f'  batch_size (物理): {base.batch_size}, accum_steps: {train_args.accum_steps}, 等效: {base.batch_size*train_args.accum_steps}')
    print(f'  测试 batches: {len(losses)}')
    print(f'  avg loss: {avg_loss:.4f}, final loss: {losses[-1]:.4f}, loss trend: {losses[0]:.4f} → {losses[-1]:.4f} ({"下降" if losses[-1] < losses[0] else "持平/上升"})')
    print(f'  time/batch: {total_time/len(losses)*1000:.1f}ms')
    print(f'  Max GPU mem: {max_mem_gb:.2f}GB / 15.36GB ({max_mem_gb/15.36*100:.1f}%)')
    print(f'  T4 兼容: {"✓ < 15.36GB" if max_mem_gb < 15.36 else "✗ OOM 风险"}')
    print(f'  Total time: {total_time:.1f}s')
    
    # 推断完整训练时长 (粗估)
    n_train_batches_per_epoch = len(dl['train'])
    est_epoch_time_s = total_time / base.num_batches * n_train_batches_per_epoch
    print(f'  估算 (1 epoch = {n_train_batches_per_epoch} batches): {est_epoch_time_s/60:.1f}min')
    print(f'  估算 (100 epochs): {est_epoch_time_s*100/3600:.1f}h ≈ {est_epoch_time_s*100/3600/24:.1f}d')
    
    # 保存结果
    result = {
        'device': 'Tesla T4',
        'gpu_mem_total_gb': 15.36,
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
        'mamba_ssm_status': mamba_status,
        'mamba_ssm_note': 'CUDA 12.0 vs torch 2.13 cu130 mismatch → compilation failed → fallback to mamba_pure_pytorch/BiLSTM',
        'config': {
            'batch_size_physical': base.batch_size,
            'accum_steps': train_args.accum_steps,
            'effective_batch': base.batch_size * train_args.accum_steps,
            'use_raw_sequence': train_args.use_raw_sequence,
            'use_grad_checkpoint': getattr(train_args, 'use_grad_checkpoint', None),
            'amp_fp16': True,
        },
        'smoke_test': {
            'num_batches': len(losses),
            'avg_loss': round(avg_loss, 4),
            'final_loss': round(losses[-1], 4),
            'first_loss': round(losses[0], 4),
            'loss_trend': 'decreasing' if losses[-1] < losses[0] else 'flat/raising',
            'time_per_batch_ms': round(total_time/len(losses)*1000, 1),
            'max_gpu_mem_gb': round(max_mem_gb, 2),
            'gpu_mem_pct': round(max_mem_gb/15.36*100, 1),
            't4_compatible': max_mem_gb < 15.36,
            'est_epoch_time_min': round(est_epoch_time_s/60, 1),
            'est_100epoch_time_days': round(est_epoch_time_s*100/3600/24, 2),
        },
        'plan_reference': {
            'plan': 'FlowMamba-O T4 优化方案 v2 §1.4/1.5',
            'spec_batch_physical': 8,
            'spec_batch_effective': 32,
            'spec_amp_fp16': True,
        }
    }
    out_path = '/home/ubuntu/mulEMO/ch-sims-v2/results/smoke_test_result.json'
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f'\n结果保存到: {out_path}')
    
    del model, optimizer, scaler
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == '__main__':
    main()
