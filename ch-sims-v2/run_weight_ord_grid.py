#!/usr/bin/env python3
"""weight_ord grid search for FlowMamba-O

修法 A: 每个 seed 单独跑 run.py, 程序自己收集 N 个 seed 的值,
跨 seed 算 mean/std. 不动 run.py 的 csv 写入逻辑.
"""
import subprocess, time, os, shutil, re, csv as csv_mod, statistics, json

CD = "/home/ubuntu/mulEMO/ch-sims-v2"
PY = "/home/ubuntu/mulEMO/.venv/bin/python"
CONFIG = CD + "/config/config_regression.py"
CSV = CD + "/results/flowmamba_o/normals/sims3l.csv"

SEEDS = [42, 123, 777]
WEIGHT_ORD_VALUES = [0.1, 0.3, 0.5, 1.0, 2.0]


def extract_mean(cell):
    """从 '(np.float64(57.93), np.float64(0.0))' 提取首个 float (mean)"""
    m = re.search(r'np\.float\d+\(\s*([-\d.eE+]+)\s*\)', cell)
    return float(m.group(1)) if m else None


def reset_csv_header():
    """把 csv 重置为只有 header"""
    if not os.path.exists(CSV):
        return
    with open(CSV) as f:
        header = f.readline()
    with open(CSV, 'w') as f:
        f.write(header)


def run_single_seed(seed):
    """跑单个 seed 的 run.py, 返回 (acc5, mae) 或 (None, None) on fail"""
    reset_csv_header()
    cmd = [PY, "run.py",
        "--modelName", "flowmamba_o",
        "--datasetName", "sims3l",
        "--train_mode", "regression",
        "--seeds", str(seed),
        "--gpu_ids", "0",
        "--model_save_dir", "results/models/flowmamba_o",
        "--res_save_dir", "results/flowmamba_o"]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=CD, capture_output=True, text=True, timeout=1800)
    dt = time.time() - t0
    if proc.returncode != 0:
        print(f"    ✗ seed={seed} 训练失败 rc={proc.returncode} ({dt:.1f}s)")
        print(f"    stderr 末尾: {proc.stderr[-300:]}")
        return None, None, dt
    # 解析 csv (应该只有 1 行数据)
    if not os.path.exists(CSV):
        print(f"    ✗ seed={seed}: csv 不存在 ({dt:.1f}s)")
        return None, None, dt
    with open(CSV) as f:
        reader = csv_mod.reader(f)
        next(reader, None)
        row = next(reader, None)
    if row is None or len(row) < 7:
        print(f"    ✗ seed={seed}: csv 数据行缺失 ({dt:.1f}s)")
        return None, None, dt
    a5 = extract_mean(row[4])
    mae = extract_mean(row[6])
    if a5 is None or mae is None:
        print(f"    ✗ seed={seed}: acc5/mae 解析失败 ({dt:.1f}s) row[4]={row[4]!r}")
        return None, None, dt
    return a5, mae, dt


def set_weight_ord(lam):
    """修改 config 中 weight_ord 字段, 成功返回 True"""
    with open(CONFIG) as f:
        s = f.read()
    m = re.search(r"'weight_ord':\s*([\d.]+)\s*,", s)
    if not m:
        return False
    old_str = "'weight_ord': " + m.group(1) + ","
    new_str = f"'weight_ord': {lam},"
    if old_str not in s:
        return False
    s = s.replace(old_str, new_str, 1)
    with open(CONFIG, 'w') as f:
        f.write(s)
    return True


# === 备份 config ===
BAK = CONFIG + ".bak_lagrid_v2"
shutil.copy(CONFIG, BAK)
print(f"备份 config: {BAK}")
print("=" * 70)

results = []
for lam in WEIGHT_ORD_VALUES:
    print()
    print("=" * 70)
    print(f"[weight_ord={lam}] START")
    print("=" * 70)

    if not set_weight_ord(lam):
        print(f"  ✗ 改 weight_ord={lam} 失败")
        continue

    acc5_per_seed, mae_per_seed = [], []
    for seed in SEEDS:
        a5, mae, dt = run_single_seed(seed)
        if a5 is None:
            print(f"  seed={seed}: 失败, 跳过 ({dt:.1f}s)")
            continue
        acc5_per_seed.append(a5)
        mae_per_seed.append(mae)
        print(f"  seed={seed}: Acc-5={a5:.2f} MAE={mae:.4f} ({dt:.1f}s)")

    if not acc5_per_seed:
        print(f"  ✗ [weight_ord={lam}] 所有 seed 都失败, 跳过")
        continue

    a5m = statistics.mean(acc5_per_seed)
    a5s = statistics.stdev(acc5_per_seed) if len(acc5_per_seed) > 1 else 0.0
    mam = statistics.mean(mae_per_seed)
    mas = statistics.stdev(mae_per_seed) if len(mae_per_seed) > 1 else 0.0
    print(f"  --> Acc-5: {a5m:.2f} +/- {a5s:.2f}  MAE: {mam:.4f} +/- {mas:.4f}  (n={len(acc5_per_seed)})")
    results.append({
        "weight_ord": lam,
        "acc5_mean": a5m, "acc5_std": a5s,
        "mae_mean": mam, "mae_std": mas,
        "acc5_vals": acc5_per_seed, "mae_vals": mae_per_seed,
    })

# === 还原 config ===
shutil.copy(BAK, CONFIG)
print()
print("=" * 70)
print(f"Config restored from {BAK}")
print("=" * 70)

# === 结果表 ===
print()
print("RESULTS TABLE")
print("=" * 70)
print(f"{'lambda':>8} | {'Acc-5 mean':>12} | {'Acc-5 std':>10} | {'MAE mean':>10} | {'MAE std':>10} | {'n_seeds':>8}")
print("-" * 70)
for r in results:
    print(f"{r['weight_ord']:>8.2f} | {r['acc5_mean']:>12.2f} | {r['acc5_std']:>10.2f} | {r['mae_mean']:>10.4f} | {r['mae_std']:>10.4f} | {len(r['acc5_vals']):>8}")
if results:
    best = max(results, key=lambda r: r["acc5_mean"])
    print(f"\nBEST Acc-5: lambda={best['weight_ord']} -> {best['acc5_mean']:.2f} +/- {best['acc5_std']:.2f}")
    best_mae = min(results, key=lambda r: r["mae_mean"])
    print(f"BEST MAE:   lambda={best_mae['weight_ord']} -> {best_mae['mae_mean']:.4f} +/- {best_mae['mae_std']:.4f}")

with open(CD + "/results/flowmamba_o/weight_ord_grid_v2.json", 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved: {CD}/results/flowmamba_o/weight_ord_grid_v2.json")
