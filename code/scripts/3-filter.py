#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
======================================================================
STEP 3 - Filtered MSA Columns (196 positions)
基于三级过滤后的 196 个 MSA 列进行建模
======================================================================

过滤流程：
  1. 丢弃 gap > 20% 的列
  2. 丢弃完全保守列（unique_aa ≤ 1）
  3. 丢弃极低变异列（major_freq > 95%）
  4. 强制保留 12 个口袋残基

输入：
  results/gst_aligned.fasta
  results/filtered_positions.txt
  input/binding_energy.csv

输出：
  results/step3_filtered/
    loocv_performance.csv
    loocv_predictions.csv
    elastic_net_coefficients.csv
    shap_importance.csv
    stability_selection.csv
    model_comparison.csv
    step3_filtered_summary.txt
"""

import sys
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import xgboost as xgb
import shap

# ======================================================================
# 配置
# ======================================================================

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = RESULTS_DIR / "step3_filtered"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MSA_FILE = RESULTS_DIR / "gst_aligned.fasta"
FILTERED_FILE = RESULTS_DIR / "filtered_positions.txt"
ENERGY_FILE = INPUT_DIR / "binding_energy.csv"

# 12 个口袋残基（用于标注）
POCKET_POSITIONS = [36, 37, 38, 62, 143, 146, 147, 150, 151, 155, 215, 218]
PDB_LABELS = {
    36: "A11", 37: "V12", 38: "C13", 62: "L35",
    143: "N108", 146: "V111", 147: "F112",
    150: "V115", 151: "F116", 155: "I120",
    215: "A172", 218: "Y175"
}

# Elastic Net 超参数
EN_ALPHAS = [0.001, 0.01, 0.1, 0.5, 1.0]
EN_L1_RATIOS = [0.3, 0.5, 0.7, 0.9, 0.99]

# XGBoost 参数
XGB_PARAMS = {
    'n_estimators': 300,
    'learning_rate': 0.01,
    'max_depth': 2,
    'subsample': 0.7,
    'colsample_bytree': 0.4,
    'reg_alpha': 0.5,
    'reg_lambda': 1.0,
    'random_state': 42,
    'verbosity': 0,
    'n_jobs': -1,
}

RANDOM_STATE = 42
N_BOOTSTRAP = 100

# ======================================================================
# 氨基酸属性字典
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
    from Bio import AlignIO
    alignment = AlignIO.read(fasta_file, "fasta")
    ids = [rec.id for rec in alignment]
    seqs = [str(rec.seq).upper() for rec in alignment]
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

def encode_positions(seqs, positions):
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
    # 填充缺失值
    for col in range(X.shape[1]):
        col_data = X[:, col]
        mask = np.isnan(col_data)
        if mask.any():
            median = np.nanmedian(col_data[~mask])
            X[mask, col] = median
    return X

# ======================================================================
# 加载过滤后的位点
# ======================================================================

def load_filtered_positions():
    with open(FILTERED_FILE, 'r') as f:
        positions = [int(line.strip()) for line in f if line.strip()]
    return sorted(positions)

# ======================================================================
# Elastic Net LOOCV
# ======================================================================

def evaluate_en_loocv(X, y):
    loo = LeaveOneOut()
    y_pred = []
    y_true = []
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        en = ElasticNetCV(l1_ratio=EN_L1_RATIOS, alphas=EN_ALPHAS, cv=3, max_iter=10000, random_state=RANDOM_STATE)
        en.fit(X_train_scaled, y_train)
        y_pred.append(en.predict(X_test_scaled)[0])
        y_true.append(y_test[0])
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return r2_score(y_true, y_pred), np.sqrt(mean_squared_error(y_true, y_pred)), y_true, y_pred

# ======================================================================
# XGBoost LOOCV
# ======================================================================

def evaluate_xgb_loocv(X, y):
    loo = LeaveOneOut()
    y_pred = []
    y_true = []
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X_train_scaled, y_train)
        y_pred.append(model.predict(X_test_scaled)[0])
        y_true.append(y_test[0])
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return r2_score(y_true, y_pred), np.sqrt(mean_squared_error(y_true, y_pred)), y_true, y_pred

# ======================================================================
# Elastic Net Stability
# ======================================================================

def en_stability(X, y, n_bootstrap=N_BOOTSTRAP):
    rng = np.random.default_rng(RANDOM_STATE)
    n_samples, n_features = X.shape
    n_positions = n_features // 3
    freq = np.zeros(n_positions)
    coef_sum = np.zeros(n_positions)
    for b in range(n_bootstrap):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        X_boot = X[idx, :]
        y_boot = y[idx]
        scaler = StandardScaler()
        X_boot_scaled = scaler.fit_transform(X_boot)
        en = ElasticNetCV(l1_ratio=EN_L1_RATIOS, alphas=EN_ALPHAS, cv=3, max_iter=10000, random_state=RANDOM_STATE)
        en.fit(X_boot_scaled, y_boot)
        coef = en.coef_
        for p in range(n_positions):
            avg_abs = np.mean(np.abs(coef[p*3:(p+1)*3]))
            if avg_abs > 1e-6:
                freq[p] += 1
                coef_sum[p] += avg_abs
    freq /= n_bootstrap
    coef_avg = coef_sum / n_bootstrap
    coef_nonzero = np.divide(coef_sum, freq, out=np.zeros_like(coef_sum), where=freq>0)
    score = freq * coef_nonzero
    return freq, coef_nonzero, score

# ======================================================================
# XGBoost Stability (SHAP-based)
# ======================================================================

def xgb_stability(X, y, n_bootstrap=N_BOOTSTRAP):
    rng = np.random.default_rng(RANDOM_STATE)
    n_samples, n_features = X.shape
    n_positions = n_features // 3
    top5_count = np.zeros(n_positions)
    shap_sum = np.zeros(n_positions)
    
    for b in range(n_bootstrap):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        X_boot = X[idx, :]
        y_boot = y[idx]
        scaler = StandardScaler()
        X_boot_scaled = scaler.fit_transform(X_boot)
        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X_boot_scaled, y_boot)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_boot_scaled)
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        residue_shap = np.array([np.mean(mean_abs_shap[i*3:(i+1)*3]) for i in range(n_positions)])
        shap_sum += residue_shap
        top5_indices = np.argsort(-residue_shap)[:5]
        for idx_p in top5_indices:
            top5_count[idx_p] += 1
        if (b+1) % 20 == 0:
            print(f"  XGB Bootstrap {b+1}/{n_bootstrap} done")
    top5_freq = top5_count / n_bootstrap
    mean_shap = shap_sum / n_bootstrap
    return top5_freq, mean_shap

# ======================================================================
# 主程序
# ======================================================================

def main():
    print("="*70)
    print("STEP 3 - Filtered MSA Columns (196 positions)")
    print("="*70)
    
    # 1. 加载数据
    ids, seqs = read_fasta(MSA_FILE)
    print(f"✅ 加载 {len(ids)} 条序列")
    
    # 2. 加载过滤后的位点
    positions = load_filtered_positions()
    print(f"✅ 加载 {len(positions)} 个过滤后的 MSA 列")
    
    # 3. 检查口袋残基是否在列表中
    pocket_in_list = [p for p in POCKET_POSITIONS if p in positions]
    print(f"✅ 强制保留的口袋残基：{len(pocket_in_list)}/12 在列表中")
    
    # 4. 编码特征
    X = encode_positions(seqs, positions)
    y = load_energy(ids, ENERGY_FILE)
    print(f"✅ 特征矩阵：{X.shape}（{len(positions)} 个位点 × 3 属性）")
    
    # 5. Elastic Net LOOCV
    print("\n📊 Elastic Net LOOCV...")
    en_r2, en_rmse, y_true, y_pred_en = evaluate_en_loocv(X, y)
    print(f"   R² = {en_r2:.4f}, RMSE = {en_rmse:.4f}")
    
    # 6. XGBoost LOOCV
    print("\n📊 XGBoost LOOCV...")
    xgb_r2, xgb_rmse, _, y_pred_xgb = evaluate_xgb_loocv(X, y)
    print(f"   R² = {xgb_r2:.4f}, RMSE = {xgb_rmse:.4f}")
    
    # 保存 LOOCV
    loocv_df = pd.DataFrame({
        'GST_ID': ids,
        'True_Energy': y_true,
        'EN_Predicted': y_pred_en,
        'XGB_Predicted': y_pred_xgb
    })
    loocv_df.to_csv(OUTPUT_DIR / "loocv_predictions.csv", index=False)
    
    perf_df = pd.DataFrame({
        'Model': ['ElasticNet', 'XGBoost'],
        'R2': [en_r2, xgb_r2],
        'RMSE': [en_rmse, xgb_rmse]
    })
    perf_df.to_csv(OUTPUT_DIR / "loocv_performance.csv", index=False)
    
    # 7. Elastic Net 稳定性
    print("\n🔄 Elastic Net 稳定性选择（100次）...")
    en_freq, en_coef, en_score = en_stability(X, y)
    
    en_records = []
    for i, pos in enumerate(positions):
        is_pocket = pos in POCKET_POSITIONS
        pdb = PDB_LABELS.get(pos, f"Pos{pos}") if is_pocket else ""
        en_records.append({
            'MSA_Position': pos,
            'Is_Pocket': is_pocket,
            'PDB_Label': pdb,
            'Frequency': en_freq[i],
            'Avg_Coeff': en_coef[i],
            'Weighted_Score': en_score[i]
        })
    en_df = pd.DataFrame(en_records)
    en_df.sort_values('Weighted_Score', ascending=False, inplace=True)
    en_df.reset_index(drop=True, inplace=True)
    en_df.to_csv(OUTPUT_DIR / "elastic_net_coefficients.csv", index=False)
    
    # 8. XGBoost 稳定性
    print("\n🔄 XGBoost SHAP 稳定性选择（100次）...")
    xgb_freq, xgb_shap = xgb_stability(X, y)
    
    xgb_records = []
    for i, pos in enumerate(positions):
        is_pocket = pos in POCKET_POSITIONS
        pdb = PDB_LABELS.get(pos, f"Pos{pos}") if is_pocket else ""
        xgb_records.append({
            'MSA_Position': pos,
            'Is_Pocket': is_pocket,
            'PDB_Label': pdb,
            'Top5_Frequency': xgb_freq[i],
            'Mean_SHAP': xgb_shap[i],
            'Stability_Score': xgb_freq[i] * xgb_shap[i]
        })
    xgb_df = pd.DataFrame(xgb_records)
    xgb_df.sort_values('Stability_Score', ascending=False, inplace=True)
    xgb_df.reset_index(drop=True, inplace=True)
    xgb_df.to_csv(OUTPUT_DIR / "xgboost_stability.csv", index=False)
    
    # 9. 共识排名（Top 20）
    merged = pd.merge(
        en_df[['MSA_Position', 'Is_Pocket', 'PDB_Label', 'Weighted_Score']],
        xgb_df[['MSA_Position', 'Top5_Frequency', 'Stability_Score']],
        on='MSA_Position'
    )
    merged['EN_Rank'] = merged['Weighted_Score'].rank(ascending=False, method='min')
    merged['XGB_Rank'] = merged['Stability_Score'].rank(ascending=False, method='min')
    merged['Consensus_Rank'] = (merged['EN_Rank'] + merged['XGB_Rank']) / 2
    merged.sort_values('Consensus_Rank', inplace=True)
    merged.reset_index(drop=True, inplace=True)
    merged.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    
    # 10. 输出 Top 20
    print("\n🏆 共识排名 Top 20：")
    print(merged[['MSA_Position', 'PDB_Label', 'Is_Pocket', 'EN_Rank', 'XGB_Rank', 'Consensus_Rank']].head(20).to_string(index=False))
    
    # 11. 摘要
    summary_lines = []
    summary_lines.append("="*70)
    summary_lines.append("STEP 3 - Filtered MSA Columns Summary")
    summary_lines.append("="*70)
    summary_lines.append(f"Sequences: {len(ids)}")
    summary_lines.append(f"Original MSA columns: 286")
    summary_lines.append(f"Filtered columns: {len(positions)}")
    summary_lines.append(f"Pocket residues forced: 12")
    summary_lines.append(f"Features: {X.shape[1]} (3 properties per position)")
    summary_lines.append("")
    summary_lines.append(f"Elastic Net LOOCV R² = {en_r2:.4f}")
    summary_lines.append(f"XGBoost LOOCV R² = {xgb_r2:.4f}")
    summary_lines.append("")
    summary_lines.append("Top 10 Consensus Candidates:")
    for _, row in merged.head(10).iterrows():
        pocket_tag = "🔵" if row['Is_Pocket'] else ""
        summary_lines.append(f"  {row['MSA_Position']:3d} {row['PDB_Label']:6s} {pocket_tag} EN_rank={int(row['EN_Rank'])} XGB_rank={int(row['XGB_Rank'])} Consensus={row['Consensus_Rank']:.1f}")
    summary_lines.append("")
    summary_lines.append("Output files:")
    for f in OUTPUT_DIR.iterdir():
        summary_lines.append(f"  {f.name}")

    with open(OUTPUT_DIR / "step3_filtered_summary.txt", "w") as f:
        f.write("\n".join(summary_lines))
    
    print("\n" + "\n".join(summary_lines[-15:]))
    print(f"\n✅ 完成！结果保存在：{OUTPUT_DIR}")

if __name__ == "__main__":
    main()
