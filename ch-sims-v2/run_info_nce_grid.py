#!/usr/bin/env python3
"""InfoNCE 启用测试: 跑最佳 weight_ord + weight_info_nce"""
import subprocess, time, os, shutil, re, csv as csv_mod, statistics, json

CD = "/home/ubuntu/mulEMO/ch-sims-v2"
PY = "/home/ubuntu/mulEMO/.venv/bin/python"
CONFIG = CD + "/config/config_regression.py"
CSV = CD + "/results/flowmamba_o/normals/sims3l.csv"

# === 从 grid 结果取最佳 weight_ord ===
GRID_JSON = CD + "/results/flowmamba_o/weight_ord_grid.json"
with open(GRID_JSON) as f:
    grid_results = json.load(f)
best = max(grid_results, key=lambda r: r["acc5_mean"])
best_ord = best["weight_ord"]
print(f"Best weight_ord from grid: {best_ord} (Acc-5={best['acc5_mean']:.2f})")

# === 备份 config ===
shutil.copy(CONFIG, CONFIG + ".bak_infoNCE_run")

# === 测试 InfoNCE 多值 ===
INFO_NCE_VALUES = [0.0, 0.1, 0.3, 0.5]  # 0.0 作对照（baseline）
SEEDS = [42, 123, 777]  # 3 seeds

results = []
for w_info_nce in INFO_NCE_VALUES:
    print()
    print("=" * 70)
    print(f"[weight_ord={best_ord}, weight_info_nce={w_info_nce}] START")
    print("=" * 70)
    
    # 修改 config
    with open(CONFIG) as f:
        s = f.read()
    # 修改 weight_ord
    m_ord = re.search(r"'weight_ord':\s*([\d.]+)\s*,", s)
    if m_ord:
        s = s.replace("'weight_ord': " + m_ord.group(1) + ",", f"'weight_ord': {best_ord},", 1)
    # 修改 weight_info_nce
    m_nce = re.search(r"'weight_info_nce':\s*([\d.]+)\s*,", s)
    if m_nce:
        s = s.replace("'weight_info_nce': " + m_nce.group(1) + ",", f"'weight_info_nce': {w_info_nce},", 1)
    with open(CONFIG, 'w') as f:
        f.write(s)
    
    # 重置 csv
    with open(CSV) as f:
        header = f.readline()
    with open(CSV, 'w') as f:
        f.write(header)
    
    # 跑 3 seeds
    cmd = [PY, "run.py",
        "--modelName", "flowmamba_o",
        "--datasetName", "sims3l",
        "--train_mode", "regression",
        "--seeds"] + [str(s) for s in SEEDS] + [
        "--gpu_ids", "0",
        "--model_save_dir", "results/models/flowmamba_o",
        "--res_save_dir", "results/flowmamba_o"]
    
    start_t = time.time()
    proc = subprocess.run(cmd, cwd=CD, capture_output=True, text=True, timeout=1800)
    elapsed = time.time() - start_t
    print(f"  Done in {elapsed:.1f}s, rc={proc.returncode}")
    
    # Parse csv
    acc5_vals, mae_vals = [], []
    with open(CSV) as f:
        reader = csv_mod.reader(f)
        next(reader)
        for row in reader:
            try:
                m5 = re.search(r'np\.float\d+\(([\d.]+)\)', row[4])
                m_m = re.search(r'np\.float\d+\(([\d.]+)\)', row[6])
                if m5:
                    acc5_vals.append(float(m5.group(1)))
                if m_m:
                    mae_vals.append(float(m_m.group(1)))
            except:
                pass
    
    if acc5_vals:
        a5m = statistics.mean(acc5_vals)
        a5s = statistics.stdev(acc5_vals) if len(acc5_vals) > 1 else 0
        mam = statistics.mean(mae_vals)
        mas = statistics.stdev(mae_vals) if len(mae_vals) > 1 else 0
        print(f"  --> Acc-5: {a5m:.2f} +/- {a5s:.2f}  MAE: {mam:.4f} +/- {mas:.4f}")
        results.append({"weight_ord": best_ord, "weight_info_nce": w_info_nce,
                        "acc5_mean": a5m, "acc5_std": a5s,
                        "mae_mean": mam, "mae_std": mas,
                        "acc5_vals": acc5_vals, "mae_vals": mae_vals})

# 还原 config
shutil.copy(CONFIG + ".bak_infoNCE_run", CONFIG)
print()
print("=" * 70)
print("RESULTS TABLE")
print("=" * 70)
print(f"{'info_nce':>10} | {'Acc-5 mean':>12} | {'Acc-5 std':>10} | {'MAE mean':>10} | {'MAE std':>10}")
print("-" * 70)
for r in results:
    print(f"{r['weight_info_nce']:>10.2f} | {r['acc5_mean']:>12.2f} | {r['acc5_std']:>10.2f} | {r['mae_mean']:>10.4f} | {r['mae_std']:>10.4f}")
print()
if results:
    best_r = max(results, key=lambda r: r["acc5_mean"])
    print(f"BEST Acc-5: info_nce={best_r['weight_info_nce']} -> Acc-5={best_r['acc5_mean']:.2f}")

with open(CD + "/results/flowmamba_o/info_nce_grid.json", 'w') as f:
    json.dump(results, f, indent=2)
print("Saved: results/flowmamba_o/info_nce_grid.json")
