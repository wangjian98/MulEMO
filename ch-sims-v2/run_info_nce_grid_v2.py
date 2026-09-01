#!/usr/bin/env python3
"""InfoNCE grid - 修复版 (加 config + script bug 修)
Bug 修复:
  1. config 加 weight_info_nce
  2. script regex 匹配失败时 print 警告
  3. CSV 聚合所有 seed 行（不用末行）
"""
import subprocess, time, os, shutil, re, csv as csv_mod, statistics, json, sys

CD = "/home/ubuntu/mulEMO/ch-sims-v2"
PY = "/home/ubuntu/mulEMO/.venv/bin/python"
CONFIG = CD + "/config/config_regression.py"
CSV = CD + "/results/flowmamba_o/normals/sims3l.csv"
GRID_JSON = CD + "/results/flowmamba_o/weight_ord_grid.json"

if not os.path.exists(GRID_JSON):
    print("ERROR: weight_ord_grid.json 不存在, 用默认 weight_ord=0.3")
    best_ord = 0.3
else:
    with open(GRID_JSON) as f:
        grid_results = json.load(f)
    best = max(grid_results, key=lambda r: r["acc5_mean"])
    best_ord = best["weight_ord"]
    print(f"Best weight_ord from grid: {best_ord} (Acc-5={best['acc5_mean']:.2f})")

shutil.copy(CONFIG, CONFIG + ".bak_infoNCE_run_v2")

INFO_NCE_VALUES = [0.0, 0.1, 0.3, 0.5]
SEEDS = [42, 123, 777]

results = []
for w_info_nce in INFO_NCE_VALUES:
    print()
    print("=" * 70)
    print(f"[weight_ord={best_ord}, weight_info_nce={w_info_nce}] START")
    print("=" * 70)
    
    with open(CONFIG) as f:
        s = f.read()
    
    # 修: 修 weight_ord (用宽松 regex)
    pattern_ord = r"'weight_ord':\s*([\d.eE+-]+)\s*,"
    m_ord = re.search(pattern_ord, s)
    if m_ord:
        s = re.sub(pattern_ord, f"'weight_ord': {best_ord},", s, count=1)
        print(f"  ✓ weight_ord -> {best_ord}")
    else:
        print(f"  ❌ weight_ord pattern NOT FOUND - 严重!")
        continue
    
    # 修: 修 weight_info_nce (宽松匹配 + 失败时报警)
    pattern_nce = r"'weight_info_nce':\s*([\d.eE+-]+)\s*,"
    if 'weight_info_nce' in s:
        m_nce = re.search(pattern_nce, s)
        if m_nce:
            old_val = m_nce.group(1)
            s = re.sub(pattern_nce, f"'weight_info_nce': {w_info_nce},", s, count=1)
            print(f"  ✓ weight_info_nce: {old_val} -> {w_info_nce}")
        else:
            print(f"  ❌ weight_info_nce pattern NOT FOUND (但 key 存在!) - 严重!")
            continue
    else:
        print(f"  ❌ 'weight_info_nce' key 不在 config 里!")
        continue
    
    with open(CONFIG, 'w') as f:
        f.write(s)
    
    # 重置 csv
    with open(CSV) as f:
        header = f.readline()
    with open(CSV, 'w') as f:
        f.write(header)
    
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
    if proc.returncode != 0:
        print(f"  STDERR (last 500 chars): {proc.stderr[-500:]}")
    
    # 修: 聚合所有行 (不再只看末行)
    acc5_vals, mae_vals = [], []
    with open(CSV) as f:
        reader = csv_mod.reader(f)
        header_row = next(reader)
        print(f"  CSV header: {header_row[:4]}")
        all_rows = list(reader)
        print(f"  CSV total rows: {len(all_rows)}")
        for row in all_rows:
            try:
                m5 = re.search(r'np\.float\d+\(([\d.]+)\)', row[4])
                m_m = re.search(r'np\.float\d+\(([\d.]+)\)', row[6])
                if m5:
                    acc5_vals.append(float(m5.group(1)))
                if m_m:
                    mae_vals.append(float(m_m.group(1)))
            except Exception as e:
                print(f"  parse row error: {e}")
    
    print(f"  解析出 acc5_vals: {acc5_vals}")
    print(f"  解析出 mae_vals: {mae_vals}")
    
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
    else:
        print(f"  ⚠️ 没有解析到任何 acc5")

# 还原 config
shutil.copy(CONFIG + ".bak_infoNCE_run_v2", CONFIG)
print()
print("=" * 70)
print("RESULTS TABLE")
print("=" * 70)
print(f"{'info_nce':>10} | {'Acc-5 mean':>12} | {'Acc-5 std':>10} | {'MAE mean':>10} | {'MAE std':>10} | {'n_seeds':>8}")
print("-" * 70)
for r in results:
    print(f"{r['weight_info_nce']:>10.2f} | {r['acc5_mean']:>12.2f} | {r['acc5_std']:>10.2f} | {r['mae_mean']:>10.4f} | {r['mae_std']:>10.4f} | {len(r['acc5_vals']):>8}")
print()
if results:
    best_r = max(results, key=lambda r: r["acc5_mean"])
    print(f"BEST Acc-5: info_nce={best_r['weight_info_nce']} -> Acc-5={best_r['acc5_mean']:.2f} (n={len(best_r['acc5_vals'])})")
    best_mae_r = min(results, key=lambda r: r["mae_mean"])
    print(f"BEST MAE: info_nce={best_mae_r['weight_info_nce']} -> MAE={best_mae_r['mae_mean']:.4f}")

with open(CD + "/results/flowmamba_o/info_nce_grid.json", 'w') as f:
    json.dump(results, f, indent=2)
print("Saved: results/flowmamba_o/info_nce_grid.json")
