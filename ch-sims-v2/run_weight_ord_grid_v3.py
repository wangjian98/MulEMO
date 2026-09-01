#!/usr/bin/env python3
"""weight_ord grid v3 — Acc-2 采集 + 只跑最优 2 个 λ (0.1, 0.3)
~42 min: 6 runs × ~7 min/run
"""
import subprocess, time, os, shutil, re, csv as csv_mod, statistics, json

CD = "/home/ubuntu/mulEMO/ch-sims-v2"
PY = "/home/ubuntu/mulEMO/.venv/bin/python"
CONFIG = CD + "/config/config_regression.py"
CSV = CD + "/results/flowmamba_o/normals/sims3l.csv"

# === v3 配置 ===
SEEDS = [42, 123, 777]
WEIGHT_ORD_VALUES = [0.1, 0.3]   # v2 best 2 个 λ


def extract_mean(cell):
    m = re.search(r'np\.float\d+\(\s*([-\d.eE+]+)\s*\)', cell)
    return float(m.group(1)) if m else None


def reset_csv_header():
    if not os.path.exists(CSV):
        return
    with open(CSV) as f:
        header = f.readline()
    with open(CSV, 'w') as f:
        f.write(header)


def run_single_seed(seed):
    """返回 (acc5, acc2, mae, dt) 或 (None, None, None, dt) on fail"""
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
        return None, None, None, dt
    if not os.path.exists(CSV):
        print(f"    ✗ seed={seed}: csv 不存在 ({dt:.1f}s)")
        return None, None, None, dt
    with open(CSV) as f:
        reader = csv_mod.reader(f)
        next(reader, None)
        row = next(reader, None)
    if row is None or len(row) < 7:
        print(f"    ✗ seed={seed}: csv 数据行缺失 ({dt:.1f}s)")
        return None, None, None, dt
    # col1=Mult_acc_2, col4=Mult_acc_5, col6=MAE
    a2 = extract_mean(row[1])
    a5 = extract_mean(row[4])
    mae = extract_mean(row[6])
    if a5 is None or a2 is None or mae is None:
        print(f"    ✗ seed={seed}: 解析失败 row[1]={row[1]!r} row[4]={row[4]!r}")
        return None, None, None, dt
    return a5, a2, mae, dt


def set_weight_ord(lam):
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
BAK = CONFIG + ".bak_lagrid_v3"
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

    acc5_per_seed, acc2_per_seed, mae_per_seed = [], [], []
    for seed in SEEDS:
        a5, a2, mae, dt = run_single_seed(seed)
        if a5 is None:
            print(f"  seed={seed}: 失败, 跳过 ({dt:.1f}s)")
            continue
        acc5_per_seed.append(a5)
        acc2_per_seed.append(a2)
        mae_per_seed.append(mae)
        print(f"  seed={seed}: Acc-2={a2:.2f}  Acc-5={a5:.2f}  MAE={mae:.4f}  ({dt:.1f}s)")

    if not acc5_per_seed:
        print(f"  ✗ [weight_ord={lam}] 所有 seed 都失败, 跳过")
        continue

    a5m = statistics.mean(acc5_per_seed)
    a5s = statistics.stdev(acc5_per_seed) if len(acc5_per_seed) > 1 else 0.0
    a2m = statistics.mean(acc2_per_seed)
    a2s = statistics.stdev(acc2_per_seed) if len(acc2_per_seed) > 1 else 0.0
    mam = statistics.mean(mae_per_seed)
    mas = statistics.stdev(mae_per_seed) if len(mae_per_seed) > 1 else 0.0
    print(f"  --> Acc-2: {a2m:.2f} ± {a2s:.2f}   Acc-5: {a5m:.2f} ± {a5s:.2f}   MAE: {mam:.4f} ± {mas:.4f}   (n={len(acc5_per_seed)})")
    results.append({
        "weight_ord": lam,
        "acc2_mean": a2m, "acc2_std": a2s,
        "acc5_mean": a5m, "acc5_std": a5s,
        "mae_mean": mam, "mae_std": mas,
        "acc2_vals": acc2_per_seed,
        "acc5_vals": acc5_per_seed,
        "mae_vals": mae_per_seed,
    })

# === 还原 config ===
shutil.copy(BAK, CONFIG)
print()
print("=" * 70)
print(f"Config restored from {BAK}")
print("=" * 70)

# === SOTA / baseline 对比 ===
SOTA_ACC2 = 82.9   # CaReFlow on CH-SIMS v2
SOTA_ACC5 = None   # 已知 SOTA Acc-5 数字缺失
BASELINE_ACC2 = 82.14
BASELINE_ACC5 = 57.69

# === 结果表 ===
print()
print("RESULTS TABLE")
print("=" * 70)
print(f"{'lambda':>6} | {'Acc-2 mean':>10} | {'Acc-2 std':>9} | {'Acc-5 mean':>10} | {'Acc-5 std':>9} | {'MAE mean':>9} | {'MAE std':>8} | {'n':>3}")
print("-" * 90)
for r in results:
    print(f"{r['weight_ord']:>6.2f} | {r['acc2_mean']:>10.2f} | {r['acc2_std']:>9.2f} | {r['acc5_mean']:>10.2f} | {r['acc5_std']:>9.2f} | {r['mae_mean']:>9.4f} | {r['mae_std']:>8.4f} | {len(r['acc5_vals']):>3}")

print()
print("=" * 70)
print("SOTA / BASELINE 对比")
print("=" * 70)
print(f"  baseline (6-seed): Acc-2 = {BASELINE_ACC2:.2f}   Acc-5 = {BASELINE_ACC5:.2f}")
print(f"  SOTA CaReFlow:     Acc-2 = {SOTA_ACC2}        Acc-5 = {SOTA_ACC5}")

if results:
    best_a2 = max(results, key=lambda r: r["acc2_mean"])
    best_a5 = max(results, key=lambda r: r["acc5_mean"])
    best_mae = min(results, key=lambda r: r["mae_mean"])

    print()
    print(f"  BEST Acc-2: λ={best_a2['weight_ord']} -> {best_a2['acc2_mean']:.2f} ± {best_a2['acc2_std']:.2f}  (vs SOTA {SOTA_ACC2:.1f}, diff={best_a2['acc2_mean']-SOTA_ACC2:+.2f})")
    print(f"  BEST Acc-5: λ={best_a5['weight_ord']} -> {best_a5['acc5_mean']:.2f} ± {best_a5['acc5_std']:.2f}  (vs baseline {BASELINE_ACC5:.2f}, diff={best_a5['acc5_mean']-BASELINE_ACC5:+.2f})")
    print(f"  BEST MAE:   λ={best_mae['weight_ord']} -> {best_mae['mae_mean']:.4f} ± {best_mae['mae_std']:.4f}")

    # SOTA 判定
    print()
    print("  SOTA 判定:")
    print(f"    Acc-2 是否超 SOTA(82.9): {'✅ 是' if best_a2['acc2_mean'] > SOTA_ACC2 else '❌ 否'}  (差 {best_a2['acc2_mean']-SOTA_ACC2:+.2f})")
    if SOTA_ACC5 is not None:
        print(f"    Acc-5 是否超 SOTA({SOTA_ACC5}): {'✅ 是' if best_a5['acc5_mean'] > SOTA_ACC5 else '❌ 否'}")
    else:
        print(f"    Acc-5 SOTA 数字缺失, 仅能比 baseline: best={best_a5['acc5_mean']:.2f}, baseline={BASELINE_ACC5:.2f}, diff={best_a5['acc5_mean']-BASELINE_ACC5:+.2f}")

with open(CD + "/results/flowmamba_o/weight_ord_grid_v3.json", 'w') as f:
    json.dump({
        "results": results,
        "sota_acc2": SOTA_ACC2,
        "sota_acc5": SOTA_ACC5,
        "baseline_acc2": BASELINE_ACC2,
        "baseline_acc5": BASELINE_ACC5,
    }, f, indent=2)
print(f"\nResults saved: {CD}/results/flowmamba_o/weight_ord_grid_v3.json")
