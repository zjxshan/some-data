#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
======================================================================
STEP 3 - Pocket-Only Model
基于 12 个结构口袋残基的建模与稳定性分析
======================================================================

输入：
  results/gst_aligned.fasta            (35 条序列，不含参考)
  input/binding_energy.csv

输出：
  results/step3_pocket/
    loocv_performance.csv
    elastic_net_coefficients.csv
    stability_selection.csv
    pocket_model_summary.txt
    pocket_residue_heatmap.csv         (用于 PyMOL 可视化)
"""

import sys
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

# ======================================================================
# 配置
# ======================================================================

BASE_DIR = Path(__file__).resolve().parents[1]   # code/
RESULTS_DIR = BASE_DIR / "results"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = RESULTS_DIR / "step3_pocket"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MSA_FILE = RESULTS_DIR / "gst_aligned.fasta"
ENERGY_FILE = INPUT_DIR / "binding_energy.csv"

# 12 个口袋残基的 MSA 列号（1-based）
POCKET_POSITIONS = [36, 37, 38, 62, 143, 146, 147, 150, 151, 155, 215, 218]

# 对应 PDB 编号（仅用于输出标注）
PDB_LABELS = {
    36: "A11",
    37: "V12",
    38: "C13",
    62: "L35",
    143: "N108",
    146: "V111",
    147: "F112",
    150: "V115",
    151: "F116",
    155: "I120",
    215: "A172",
    218: "Y175"
}

# 超参数网格
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1.0]
L1_RATIOS = [0.3, 0.5, 0.7, 0.9, 0.99]
RANDOM_STATE = 42
N_BOOTSTRAP = 100

# ======================================================================
# 氨基酸属性字典（同前）
# ======================================================================

AA_PROPERTIES = {
    'A': {'hydrophobicity': 1.8, 'volume': 88.6, 'charge': 0},
    'C': {'hydrophobicity': 2.5, 'volume': 108.5, 'charge': 0},
    'D': {'hydrophobicity': -3.5, 'volume': 111.1, 'charge': -1},
    'E': {'hydrophobicity': -3.5, 'volume': 138.4, 'charge': -1},
    'F': {'hydrophobicity': 2.8, 'volume': 189.9, 'charge': 0},
    'G': {'hydrophobicity': -0.4, 'volume': 60.1, 'charge': 0},
    'H': {'hydrophobicity': -3.2, 'volume': 153.2, 'charge': 0},
    'I': {'hydrophobicity': 4.5, 'volume': 166.7, 'charge': 0},
    'K': {'hydrophobicity': -3.9, 'volume': 168.6, 'charge': 1},
    'L': {'hydrophobicity': 3.8, 'volume': 166.7, 'charge': 0},
    'M': {'hydrophobicity': 1.9, 'volume': 162.9, 'charge': 0},
    'N': {'hydrophobicity': -3.5, 'volume': 114.1, 'charge': 0},
    'P': {'hydrophobicity': -1.6, 'volume': 112.7, 'charge': 0},
    'Q': {'hydrophobicity': -3.5, 'volume': 143.8, 'charge': 0},
    'R': {'hydrophobicity': -4.5, 'volume': 173.4, 'charge': 1},
    'S': {'hydrophobicity': -0.8, 'volume': 89.0, 'charge': 0},
    'T': {'hydrophobicity': -0.7, 'volume': 116.1, 'charge': 0},
    'V': {'hydrophobicity': 4.2, 'volume': 140.0, 'charge': 0},
    'W': {'hydrophobicity': -0.9, 'volume': 227.8, 'charge': 0},
    'Y': {'hydrophobicity': -1.3, 'volume': 193.6, 'charge': 0},
    '-': {'hydrophobicity': np.nan, 'volume': np.nan, 'charge': np.nan},
}
PROP_NAMES = ['hydrophobicity', 'volume', 'charge']

# ======================================================================
# 辅助函数
# ======================================================================

def read_fasta(fasta_file):
    ids, seqs = [], []
    with open(fasta_file, 'r') as f:
        cur_id, cur_seq = None, []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if cur_id is not None:
                    ids.append(cur_id)
                    seqs.append(''.join(cur_seq).upper())
                cur_id = line[1:].split()[0]
                cur_seq = []
            else:
                cur_seq.append(line.upper())
        if cur_id is not None:
            ids.append(cur_id)
            seqs.append(''.join(cur_seq))
    return ids, seqs

def load_energy(ids, energy_file):
    df = pd.read_csv(energy_file)
    df['GST_ID'] = df['GST_ID'].astype(str).str.strip()
    df['Binding_Energy'] = pd.to_numeric(df['Binding_Energy'], errors='coerce')
    df = df.dropna(subset=['GST_ID', 'Binding_Energy'])
    if df['GST_ID'].duplicated().any():
        raise ValueError("Duplicated GST_ID")
    missing = set(ids) - set(df['GST_ID'])
    if missing:
        raise ValueError(f"Missing energy for: {sorted(missing)}")
    df = df.set_index('GST_ID').loc[ids].reset_index()
    return df['Binding_Energy'].values.astype(float)

def encode_pocket(seqs, positions):
    """提取指定列，编码为 (n_samples, n_positions * 3)"""
    n = len(seqs)
    X = np.full((n, len(positions) * 3), np.nan, dtype=float)
    for i, seq in enumerate(seqs):
        for j, pos in enumerate(positions):
            aa = seq[pos-1] if pos <= len(seq) else '-'
            props = AA_PROPERTIES.get(aa, {'hydrophobicity': np.nan, 'volume': np.nan, 'charge': np.nan})
            X[i, j*3] = props['hydrophobicity']
            X[i, j*3+1] = props['volume']
            X[i, j*3+2] = props['charge']
    # 填充缺失值（gap）为列中位数
    for col in range(X.shape[1]):
        col_data = X[:, col]
        mask = np.isnan(col_data)
        if mask.any():
            median = np.nanmedian(col_data[~mask])
            X[mask, col] = median
    return X

# ======================================================================
# LOOCV 评估
# ======================================================================

def evaluate_loocv(X, y):
    loo = LeaveOneOut()
    y_pred = []
    y_true = []
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        en = ElasticNetCV(l1_ratio=L1_RATIOS, alphas=ALPHAS, cv=3, max_iter=10000, random_state=RANDOM_STATE)
        en.fit(X_train_scaled, y_train)
        y_pred.append(en.predict(X_test_scaled)[0])
        y_true.append(y_test[0])
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return r2, rmse, y_true, y_pred

# ======================================================================
# 稳定性选择（Bootstrap）
# ======================================================================

def stability_selection(X, y, n_bootstrap=N_BOOTSTRAP):
    rng = np.random.default_rng(RANDOM_STATE)
    n_samples, n_features = X.shape
    n_positions = n_features // 3

    freq = np.zeros(n_positions)          # 选中频率（任一属性非零）
    coef_sum = np.zeros(n_positions)      # 系数绝对值之和（用于平均）
    sign_stability = np.zeros(n_positions)

    for b in range(n_bootstrap):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        X_boot = X[idx, :]
        y_boot = y[idx]
        scaler = StandardScaler()
        X_boot_scaled = scaler.fit_transform(X_boot)
        en = ElasticNetCV(l1_ratio=L1_RATIOS, alphas=ALPHAS, cv=3, max_iter=10000, random_state=RANDOM_STATE)
        en.fit(X_boot_scaled, y_boot)
        coef = en.coef_   # shape (n_features,)
        # 按残基聚合（取三个属性的平均绝对值，并记录符号）
        for p in range(n_positions):
            idx_start = p * 3
            props = coef[idx_start:idx_start+3]
            avg_abs = np.mean(np.abs(props))
            if avg_abs > 1e-6:
                freq[p] += 1
                coef_sum[p] += avg_abs
                # 符号稳定性：统计正负号
                sign = np.sign(np.mean(props))
                if sign > 0:
                    sign_stability[p] += 1
                elif sign < 0:
                    sign_stability[p] -= 1
    # 归一化
    freq /= n_bootstrap
    coef_avg = coef_sum / n_bootstrap
    # 平均系数（仅计算非零时的平均）
    coef_nonzero = np.divide(coef_sum, freq, out=np.zeros_like(coef_sum), where=freq>0)
    sign_frac = np.divide(sign_stability, n_bootstrap, out=np.zeros_like(sign_stability), where=freq>0)

    return freq, coef_nonzero, sign_frac

# ======================================================================
# 主程序
# ======================================================================

def main():
    print("="*70)
    print("STEP 3 - Pocket-Only Model")
    print("使用 12 个结构口袋残基建模")
    print("="*70)

    # 1. 加载数据
    ids, seqs = read_fasta(MSA_FILE)
    if len(ids) != 35:
        print(f"⚠️ 警告：期望 35 条序列，实际 {len(ids)}")
    y = load_energy(ids, ENERGY_FILE)
    print(f"✅ 加载 {len(ids)} 条序列，结合能数据 {len(y)} 条")

    # 2. 编码口袋残基
    X = encode_pocket(seqs, POCKET_POSITIONS)
    print(f"✅ 特征矩阵形状：{X.shape}（{len(POCKET_POSITIONS)} 个位点 × 3 属性）")

    # 3. LOOCV 评估
    r2, rmse, y_true, y_pred = evaluate_loocv(X, y)
    print(f"\n📊 LOOCV 性能：R² = {r2:.4f}, RMSE = {rmse:.4f}")

    # 保存 LOOCV 结果
    loocv_df = pd.DataFrame({
        'GST_ID': ids,
        'True_Energy': y_true,
        'Predicted_Energy': y_pred
    })
    loocv_df.to_csv(OUTPUT_DIR / "loocv_predictions.csv", index=False)

    perf_df = pd.DataFrame({
        'Metric': ['R2', 'RMSE'],
        'Value': [r2, rmse]
    })
    perf_df.to_csv(OUTPUT_DIR / "loocv_performance.csv", index=False)

    # 4. 稳定性选择
    print("\n🔄 运行 Bootstrap 稳定性选择（100 次）...")
    freq, coef_avg, sign_frac = stability_selection(X, y)

    # 构建系数表
    coeff_records = []
    for i, pos in enumerate(POCKET_POSITIONS):
        pdb = PDB_LABELS.get(pos, f"Pos{pos}")
        coeff_records.append({
            'MSA_Position': pos,
            'PDB_Residue': pdb,
            'Frequency': freq[i],
            'Avg_Coeff_Abs': coef_avg[i],
            'Sign_Stability': sign_frac[i],
            'Weighted_Score': freq[i] * coef_avg[i]
        })
    coef_df = pd.DataFrame(coeff_records)
    coef_df.sort_values('Weighted_Score', ascending=False, inplace=True)
    coef_df.to_csv(OUTPUT_DIR / "elastic_net_coefficients.csv", index=False)

    # 5. 生成热力图数据（用于 PyMOL）
    heatmap_df = coef_df[['PDB_Residue', 'Weighted_Score']].copy()
    heatmap_df.columns = ['Residue', 'Score']
    heatmap_df.to_csv(OUTPUT_DIR / "pocket_residue_heatmap.csv", index=False)

    # 6. 摘要报告
    summary_lines = []
    summary_lines.append("="*70)
    summary_lines.append("STEP 3 - Pocket-Only Model Summary")
    summary_lines.append("="*70)
    summary_lines.append(f"Number of sequences: {len(ids)}")
    summary_lines.append(f"Pocket positions (MSA): {POCKET_POSITIONS}")
    summary_lines.append(f"Corresponding PDB residues: {[PDB_LABELS.get(p, '?') for p in POCKET_POSITIONS]}")
    summary_lines.append("")
    summary_lines.append(f"LOOCV R² = {r2:.4f}")
    summary_lines.append(f"LOOCV RMSE = {rmse:.4f}")
    summary_lines.append("")
    summary_lines.append("Top 5 most stable coefficients (Frequency × Avg_Coeff):")
    for _, row in coef_df.head(5).iterrows():
        summary_lines.append(f"  {row['PDB_Residue']} (MSA {row['MSA_Position']}): freq={row['Frequency']:.2f}, score={row['Weighted_Score']:.4f}")
    summary_lines.append("")
    summary_lines.append("Interpretation:")
    if r2 > 0.15:
        summary_lines.append("✅ The model captures significant signal in the pocket region.")
    else:
        summary_lines.append("⚠️ The pocket-only model shows weak predictive power, suggesting that either the binding energy is not strongly determined by these 12 residues alone, or sequence diversity in the pocket is limited.")
    summary_lines.append("")
    summary_lines.append("Output files:")
    summary_lines.append("  - loocv_predictions.csv")
    summary_lines.append("  - loocv_performance.csv")
    summary_lines.append("  - elastic_net_coefficients.csv")
    summary_lines.append("  - pocket_residue_heatmap.csv")

    with open(OUTPUT_DIR / "pocket_model_summary.txt", "w") as f:
        f.write("\n".join(summary_lines))

    print("\n" + "\n".join(summary_lines[-15:]))

    print("\n✅ 分析完成！结果保存在：")
    print(f"   {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
